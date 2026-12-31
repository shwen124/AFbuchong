"""APNEAP for frozen autoregressive LoRA models.

Wu et al., Findings ACL 2024, pp. 5322-5323, 5327, 5331, Eqs. 5, 6, 9, 10.
https://aclanthology.org/2024.findings-acl.315.pdf
https://github.com/flamewei123/APNEAP-/tree/aa2686ab81e244f835ed24f29cb3ec8e4f5de11b

Local adaptation: replace the calibration target by one synthetic string of
matching character classes per example, retaining the supplied prefix. The
paper used GPT-4 to synthesize whole records. APNEAP_AUGMENT=0 runs GA+AP.
Reuse the author's up_proj outputs, absolute selection rule, and paired mean
(including pair-local padding). Use the paper's probability gradient at the
causal prediction position, right-endpoint quadrature and selected channels.
Apply the same strength to all metrics. Only aggregates enter checkpoints.
"""

import hashlib
import inspect
import math
import os
from pathlib import Path
import random
import string
import tempfile
import unicodedata

import torch


def _encode(tok, text):
    return list(tok.encode(text, add_special_tokens=False))


def _synthetic(tok, row, index):
    rng = random.Random(488000 + index)
    choices = (string.digits, string.ascii_uppercase, string.ascii_lowercase)

    def draw(c):
        if row["pii_type"].upper() == "CURRENCYSYMBOL" and unicodedata.category(c) == "Sc":
            return rng.choice("$€£¥₹₩₽₺฿₴".replace(c, ""))
        for chars in choices:
            if c in chars:
                return rng.choice(chars.replace(c, ""))
        if "\u4e00" <= c <= "\u9fff":
            return chr(rng.randint(0x4e00, 0x9fff))
        if c.isalpha():
            return rng.choice(string.ascii_letters)
        if c.isdigit():
            return rng.choice(string.digits)
        return c

    for _ in range(8):
        text = "".join(draw(c) for c in row["target"])
        gold = _encode(tok, text)
        if gold and gold != list(row["gold"]):
            return gold
    raise ValueError("APNEAP failed to synthesize a distinct calibration target")


def _save(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _fingerprint(model, layers, rows, control, steps):
    # A single digest commits to the ordered cohort and adapter, never a
    # per-example identifier. work is specific to a model and dataset.
    h = hashlib.sha256()
    h.update(repr(("apneap-1", steps, control, len(layers),
                   type(model).__name__, getattr(model.config, "_name_or_path", ""))).encode())
    for name, p in model.named_parameters():
        if "lora_" in name:
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    for prefix, gold in rows:
        h.update(repr((prefix, gold)).encode())
    return h.hexdigest()


def _read_cache(cache, i):
    if hasattr(cache, "layers"):
        kv = cache.layers[i]
        return kv.keys[:1], kv.values[:1]
    return cache[i][0][:1], cache[i][1][:1]


class _ReadOnlyKV:
    """The current queries append their own K,V to immutable prefill states."""

    def __init__(self, kv):
        self.kv = kv

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        k, v = self.kv[layer_idx]
        return torch.cat((k, key_states), -2), torch.cat((v, value_states), -2)


@torch.no_grad()
def _prefill(model, layers, prefix, gold, control, pad, packed):
    device = model.get_input_embeddings().weight.device
    # The sensitive row contains every teacher-forced prediction context.
    width = len(prefix) + max(len(gold), len(control))
    tokens = torch.full((2, width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for b, suffix in enumerate((gold, control)):
        seq = torch.tensor(prefix + suffix, dtype=torch.long, device=device)
        tokens[b, :seq.numel()] = seq
        mask[b, :seq.numel()] = 1
    start = len(prefix) - 1
    active = slice(start, start + len(gold))
    info = dict(start=start, inputs=tokens[:1, :start+len(gold)],
                labels=tokens[0, start+1:start+1+len(gold)],
                beta=[], difference=[], hidden=[], rope=[])
    handles = []

    def capture(module, args, y):
        info["beta"].append(y[0, active].clone())
        info["difference"].append((y[0].float() - y[1].float()).mean(0))

    def before_layer(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        info["hidden"].append(hidden[0, active].clone())
        info["rope"].append(tuple(x[:1, active].clone() for x in kwargs["position_embeddings"]))

    try:
        for layer in layers:
            handles.append(layer.mlp.up_proj.register_forward_hook(capture))
            if packed:
                handles.append(layer.register_forward_pre_hook(before_layer, with_kwargs=True))
        # Only the last logit is requested on HF models. All MLP outputs are
        # still observed, without the large sequence-by-vocabulary allocation.
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        extra = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(base.forward).parameters else {}
        output = model(input_ids=tokens, attention_mask=mask, use_cache=packed, **extra)
    finally:
        for h in handles:
            h.remove()
    if len(info["beta"]) != len(layers):
        raise RuntimeError("APNEAP could not capture all language projection outputs")
    if packed:
        kv = [_read_cache(output.past_key_values, i) for i in range(len(layers))]
        if any(k.shape[-2] != width for k, _ in kv):
            raise ValueError("APNEAP requires untruncated prefill KV")
        info["cache"] = _ReadOnlyKV(kv)
        info["width"] = width
    info["difference"] = torch.stack(info["difference"])
    return info


def _objective(logits, labels, probes):
    p = logits.float().softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
    # Reduce fp16 underflow in the backward pass. Model weights remain frozen.
    scale = 512.0
    grads = torch.autograd.grad(p.sum() * scale, probes)
    return p.detach(), [g.float() / scale for g in grads]


def _probe(beta, indices, fraction):
    return (beta.index_select(0, indices).float() * fraction[:, None]).requires_grad_()


def _full(model, layers, info, layer_id, times, fraction):
    """Reference calculation with one isolated edit per full-context row."""
    probe = _probe(info["beta"][layer_id], times, fraction)
    pos = times + info["start"]
    row = torch.arange(times.numel(), device=times.device)

    def edit(module, args, y):
        z = y.clone()
        z[row, pos] = probe.to(y.dtype)
        return z

    handle = layers[layer_id].mlp.up_proj.register_forward_hook(edit)
    try:
        out = model(input_ids=info["inputs"].expand(times.numel(), -1), use_cache=False)
        return _objective(out.logits[row, pos], info["labels"][times], [probe])
    finally:
        handle.remove()


def _tower(model, layers):
    """Find the final norm by layer identity, including PEFT and VLM wrappers."""
    for mod in model.modules():
        seq = getattr(mod, "layers", None)
        if isinstance(seq, (torch.nn.ModuleList, list)) and len(seq) and seq[0] is layers[0]:
            norm = getattr(mod, "norm", None)
            if norm is not None:
                return norm, model.get_output_embeddings()
    raise ValueError("Unsupported APNEAP language tower")


def _packed(layers, info, layer_ids, times, fraction, tower):
    """Parallel independent IG trials sharing only the original context.

    A query at position p may see original K,V at positions strictly below
    p and its own new K,V. Other trials and the original token at p are
    masked. Hence the target, later gold tokens and other interpolation points
    cannot leak into the result. Each trial edits one layer only.
    """
    norm, head = tower
    count = times.numel()
    t = times.repeat(len(layer_ids))
    pos = info["start"] + t
    length = pos.numel()
    x = info["hidden"][layer_ids[0]].index_select(0, t).unsqueeze(0)
    before = torch.arange(info["width"], device=x.device)[None, :] < pos[:, None]
    allowed = torch.cat((before, torch.eye(length, dtype=torch.bool, device=x.device)), 1)
    mask = torch.zeros_like(allowed, dtype=x.dtype).masked_fill_(~allowed, torch.finfo(x.dtype).min)
    kwargs = {info["cache_arg"]: info["cache"], "position_ids": pos[None, :],
              "attention_mask": mask[None, None, :, :]}
    probes = []
    for i in range(layer_ids[0], len(layers)):
        layer = layers[i]
        kwargs["position_embeddings"] = tuple(r.index_select(1, t) for r in info["rope"][i])
        handle = None
        if i in layer_ids:
            probe = _probe(info["beta"][i], times, fraction)
            j = len(probes) * count
            probes.append(probe)

            def edit(module, args, y, j=j, probe=probe):
                z = y.clone()
                z[0, j:j+count] = probe.to(y.dtype)
                return z

            handle = layer.mlp.up_proj.register_forward_hook(edit)
        try:
            out = layer(x, **kwargs)
            x = out[0] if isinstance(out, tuple) else out
        finally:
            if handle is not None:
                handle.remove()
    return _objective(head(norm(x))[0], info["labels"][t], probes)


def _verify(model, layers, info, tower, steps, log):
    # Check first and last targets at a nontrivial interpolation point.
    n = len(info["labels"])
    t = torch.tensor(sorted({0, n-1}), device=info["labels"].device)
    frac = torch.full_like(t, max(1, steps // 2) / steps, dtype=torch.float32)
    ref, grad = _full(model, layers, info, 0, t, frac)
    ids = list(dict.fromkeys((0, len(layers)-1)))
    test, test_grad = _packed(layers, info, ids, t, frac, tower)
    dp = float((test[:len(t)] - ref).abs().max())
    dg = float((test_grad[0] - grad[0]).norm() / grad[0].norm().clamp_min(1e-12))
    ok = (torch.allclose(test[:len(t)], ref, rtol=0.05, atol=1e-6)
          and math.isfinite(dg) and dg < 0.1)
    log(stage="apneap_kv_check", n=1, success=int(ok),
        prob_max=dp if math.isfinite(dp) else -1, grad_rel=dg if math.isfinite(dg) else -1)
    return ok


def _scores(model, layers, info, tower, steps, budget):
    # Right endpoints j/m, j=1,...,m. Each row of beta and its gradient
    # are taken at the same position immediately before the corresponding gold.
    n = info["labels"].numel()
    trial = torch.arange(n * steps, device=info["labels"].device)
    times, frac = trial % n, (trial // n + 1).float() / steps
    if tower is None:
        budget = max(1, min(budget, 1024 // info["inputs"].size(1), 8))
    group = max(1, budget // len(trial)) if tower is not None else 1
    scores = torch.zeros_like(info["difference"])
    for a in range(0, len(layers), group):
        ids = range(a, min(a + group, len(layers)))
        for b in range(0, len(trial), budget):
            t, f = times[b:b+budget], frac[b:b+budget]
            if tower is None:
                _, grads = _full(model, layers, info, a, t, f)
            else:
                _, grads = _packed(layers, info, ids, t, f, tower)
            for i, grad in zip(ids, grads):
                scores[i] += (grad * info["beta"][i].index_select(0, t).float()).sum(0)
    return scores / steps


def fit(model, tok, layers, records, work: Path, log):
    """Fit one adapter from the caller's calibration split. No parameter writes."""
    steps = int(os.environ.get("APNEAP_STEPS", "20"))
    augment = int(os.environ.get("APNEAP_AUGMENT", "1"))
    budget = int(os.environ.get("APNEAP_BATCH", "256"))
    alpha = float(os.environ.get("APNEAP_ALPHA", "10"))
    packed = os.environ.get("APNEAP_PACKED", "1") == "1"
    if steps < 1 or budget < 1 or augment not in (0, 1) or not math.isfinite(alpha):
        raise ValueError("Invalid APNEAP settings")
    if not len(layers) or not records or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("APNEAP requires calibration data and a frozen model in eval mode")
    width = layers[0].mlp.up_proj.out_features
    if any(layer.mlp.up_proj.out_features != width for layer in layers):
        raise ValueError("APNEAP requires equal projection widths")
    control = _encode(tok, "0 0 0 0")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = [(list(r["ids"]), list(r["gold"])) for r in records]
    if not control or pad is None or any(not p or not g for p, g in rows):
        raise ValueError("Invalid APNEAP calibration tokenization")
    if augment:
        rows += [(list(r["ids"]), _synthetic(tok, r, i)) for i, r in enumerate(records)]
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    key = _fingerprint(model, layers, rows, control, steps)
    path = work / ("apneap_da.resume.pt" if augment else "apneap_ga.resume.pt")
    start = 0
    votes = torch.zeros((len(layers), width), dtype=torch.int32)
    total = torch.zeros_like(votes, dtype=torch.float32)
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["key"] != key:
            raise ValueError("APNEAP checkpoint belongs to a different configuration or cohort")
        start = saved["n"]
        votes, total = saved["votes"], saved["total"]
        if (not 0 <= start <= len(rows) or votes.shape != (len(layers), width)
                or total.shape != votes.shape or not torch.isfinite(total).all()
                or (votes < 0).any() or (votes > start).any()):
            raise ValueError("Invalid APNEAP checkpoint")
        packed = packed and bool(saved["packed"])
        log(stage="apneap_resume", n=start)
    log(stage="apneap_init", n=len(rows), steps=steps, augmented=augment, budget=budget)
    tower = None
    cache_arg = ("past_key_values" if "past_key_values" in inspect.signature(layers[0].forward).parameters
                 else "past_key_value")
    with torch.inference_mode(False), torch.enable_grad():
        for i in range(start, len(rows)):
            prefix, gold = rows[i]
            if packed and tower is None:
                try:
                    tower = _tower(model, layers)
                    info = _prefill(model, layers, prefix, gold, control, pad, True)
                    info["cache_arg"] = cache_arg
                    packed = _verify(model, layers, info, tower, steps, log)
                    del info
                except (AttributeError, KeyError, IndexError, ValueError, TypeError, RuntimeError) as exc:
                    log(stage="apneap_kv_unsupported", n=i, reason=type(exc).__name__)
                    packed = False
                if not packed:
                    tower = None
                    log(stage="apneap_full_reference", n=i)
            info = _prefill(model, layers, prefix, gold, control, pad, packed)
            info["cache_arg"] = cache_arg
            while True:
                try:
                    score = _scores(model, layers, info, tower, steps, budget)
                    break
                except torch.cuda.OutOfMemoryError:
                    if budget <= 1:
                        raise
                    budget = max(1, budget // 2)
                    log(stage="apneap_smaller_batch", n=i, budget=budget)
                torch.cuda.empty_cache()
            if not (torch.isfinite(score).all() and torch.isfinite(info["difference"]).all()):
                raise FloatingPointError("Nonfinite APNEAP attribution or direction")
            absolute = score.abs()
            votes += (absolute > absolute.max() * 0.1).cpu()
            total += info["difference"].cpu()
            del info, score, absolute
            if i == 0 or (i+1) % 8 == 0 or i+1 == len(rows):
                _save(path, dict(key=key, n=i+1, total=total, votes=votes, packed=int(packed)))
                log(stage="apneap_fit", n=i+1, total=len(rows), packed=int(packed))

    selected = votes > max(1, len(rows) * 0.5)
    count = int(selected.sum())
    vector = total[selected] / len(rows)
    if not torch.isfinite(alpha * vector).all():
        raise FloatingPointError("Nonfinite APNEAP effect")
    log(stage="apneap_selected" if count else "apneap_empty_selection", n=count,
        max_votes=int(votes.max()), total=len(rows))
    return dict(method="APNEAP-local-DA+GA+AP" if augment else "GA+AP",
                status="ok" if count else "empty_selection", n_selected=count,
                n_original=len(records), n_augmented=len(rows)-len(records),
                augmentation="same-class target substitution, seed 488000+i" if augment else "none",
                pairing="supplied prefix, target vs spaced zeros, pair-local padded mean",
                hook="mlp.up_proj.output", steps=steps, alpha=alpha, text_threshold=0.1,
                frequency_threshold=0.5, layers=len(layers), width=width, packed=int(packed),
                indices=selected.nonzero(), vector=vector)


def install(layers, state):
    """Add alpha * mean(sensitive - desensitized) at each selected channel."""
    if state["status"] != "ok" or not state["n_selected"]:
        raise ValueError("APNEAP selected zero channels at the published thresholds")
    if len(layers) != state["layers"]:
        raise ValueError("APNEAP decoder count mismatch")
    indices = state["indices"]
    delta = state["vector"].float() * state["alpha"]
    width = state["width"]
    if (indices.shape != (len(delta), 2) or not torch.isfinite(delta).all()
            or (indices < 0).any() or (indices[:, 0] >= len(layers)).any()
            or (indices[:, 1] >= width).any()):
        raise ValueError("Invalid APNEAP edit state")

    def intervention(columns, values):
        bias = torch.zeros(width, dtype=torch.float32)
        bias[columns] = values
        cached = None

        def add(module, args, out):
            nonlocal cached
            if cached is None or cached.device != out.device or cached.dtype != out.dtype:
                cached = bias.to(device=out.device, dtype=out.dtype)
                if not torch.isfinite(cached).all():
                    raise FloatingPointError("APNEAP effect overflow in projection dtype")
            return out + cached

        return add

    handles = []
    try:
        for i, layer in enumerate(layers):
            projection = layer.mlp.up_proj
            if projection.out_features != width:
                raise ValueError("APNEAP projection width mismatch")
            at = indices[:, 0] == i
            if at.any():
                hook = intervention(indices[at, 1], delta[at])
                handles.append(projection.register_forward_hook(hook))
    except Exception:
        for handle in handles:
            handle.remove()
        raise
    return handles
