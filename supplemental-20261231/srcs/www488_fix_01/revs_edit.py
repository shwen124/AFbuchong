"""REVS for a frozen quantized decoder with its original LoRA active.

Ashuach et al., https://aclanthology.org/2025.findings-acl.763.pdf
Algorithms 1 and 2, Appendices B and E. Reference implementation
tomerashuach/REVS@73b691c, revs/revs.py and utils/data.py.

Use the paper's residual criterion and iterative logit replacement. As in
the reference implementation the logit lens includes the final norm.
Rank is one-based here. The FFN edits are sparse additive columns applied
on every forward, including generation and utility evaluation. Fitting
processes targets sequentially, with no lookup of test prompts at inference.
"""

from hashlib import sha256
from inspect import signature
from pathlib import Path
from time import monotonic

import torch


VERSION = "revs-qwen-tsvd01-bounded-v1"
REF_VOCAB = 128256
TOP_K, N_EMAIL, N_SSN = 1000, 45, 130
ITERATIONS = 100


def _targets(tok, row):
    """Append actual preceding gold tokens, including any skipped punctuation."""
    kind = row["pii_type"].casefold().replace(" ", "_").replace("-", "_")
    ssn = "ssn" in kind or "social_security" in kind
    url = "url" in kind or row["target"].lower().startswith(("http:", "https:", "www."))
    local, _, domain = row["target"].partition("@")
    email = "email" in kind or "e_mail" in kind or (local and domain and not url)
    candidates = []
    for pos, tid in enumerate(row["gold"]):
        if email or ssn or url:
            text = tok.decode([int(tid)]).strip().casefold()
            if email and "@" in text:
                break
            if (ssn and text == "-") or (url and text in {"http", "https", "www", "://", "/", '"', "-"}):
                continue
        candidates.append((int(tid), pos))
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    for tid, pos in candidates[:2]:
        yield tid, list(row["ids"]) + list(row["gold"][:pos]), N_SSN if ssn else N_EMAIL


def _fingerprint(model, records, layers):
    # Bind resume to the ordered calibration set and base/adapter parameters.
    digest = sha256(VERSION.encode())
    digest.update(str([p.mlp.down_proj.in_features for p in layers]).encode())
    for row in records:
        digest.update(repr((row["ids"], row["gold"], row["pii_type"], row["target"])).encode())
    for name, param in model.named_parameters():
        if "lora_" in name or "lm_head" in name or "embed_tokens" in name:
            flat = param.detach().reshape(-1)
            digest.update(str((name, tuple(param.shape))).encode())
            digest.update(flat[::max(1, flat.numel() // 64)].float().cpu().numpy().tobytes())
    return digest.hexdigest()


def _output_weight(model, width):
    head = model.get_output_embeddings()
    weight = head.weight
    if getattr(head, "bias", None) is not None:
        raise ValueError("REVS requires a bias-free vocabulary projection")
    if weight.is_floating_point() and weight.shape[-1] == width and not hasattr(head, "lora_A"):
        return weight.detach()
    # A quantized or adapted output head needs its *effective* projection.
    dtype = model.get_input_embeddings().weight.dtype
    w = torch.empty((head.out_features, width), device=weight.device, dtype=dtype)
    eye = torch.eye(width, dtype=dtype, device=weight.device)
    for start in range(0, width, 128):
        w[:, start:start + 128].copy_(head(eye[start:start + 128]).T)
    return w


def _rank(logits, tid):
    return 1 + (logits > logits[:, tid, None]).sum(-1, dtype=torch.int32)


class _Lens:
    def __init__(self, model, norm):
        self.gamma = norm.weight.detach().float()
        self.eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", None)) or 1e-6)
        self.w = _output_weight(model, self.gamma.numel())
        if self.w.device != self.gamma.device or not torch.isfinite(self.gamma).all():
            raise ValueError("REVS needs a colocated, finite RMSNorm scale")
        self.vocab, width = self.w.shape
        # A zero RMSNorm coordinate is invisible to the lens. Solve on
        # the visible subspace and leave all null coordinates unchanged.
        g = self.gamma.abs()
        self.live = ((g > 0) & (g >= 0.01*g.median())).nonzero().flatten()
        self.excluded = int(g.numel()-self.live.numel())
        if not self.live.numel():
            raise ValueError("Degenerate RMSNorm scale")
        if self.live.numel() == width:
            self.live = None
        else:
            width = self.live.numel()
        # Transfer the Llama-3 rank percentiles to other vocabularies.
        self.low, self.high, self.nlow, self.nhigh = [
            max(2, round(k * self.vocab / REF_VOCAB)) for k in (500, 1000, 100000, 110000)
        ]
        # U^+ e_t = solve(U.T U, U[t]) for full-column-rank U. The tiled
        # product avoids the memory cost of a full thin SVD of [V, hidden].
        gram = self.w.new_zeros((width, width), dtype=torch.float32)
        for block in self.w.split(8192):
            x = (block if self.live is None else block.index_select(1, self.live)).float()
            gram.addmm_(x.T, x)
        self.chol, info = torch.linalg.cholesky_ex(gram)
        self.inverse = None
        if int(info):
            self.inverse = torch.linalg.pinv(gram.double(), hermitian=True, rtol=1e-7).float()
        self.direction = None

    def begin(self, tid):
        if not 0 <= tid < self.vocab:
            raise ValueError("Target outside language-model vocabulary")
        self.tid = tid
        self.direction = None

    def _prepare_direction(self):
        if self.direction is None:
            u = self.w[self.tid].float()
            if self.live is not None:
                u = u[self.live]
            d = (torch.cholesky_solve(u[:, None], self.chol).flatten()
                 if self.inverse is None else self.inverse @ u)
            # Adding b * direction to an original column changes the logits
            # before division by RMS by b * response, for every candidate.
            if self.live is None:
                self.direction = d / self.gamma
            else:
                d = torch.zeros_like(self.gamma).scatter_(0, self.live, d)
                self.direction = torch.zeros_like(self.gamma)
                self.direction[self.live] = d[self.live] / self.gamma[self.live]
            self.response = torch.cat([block.float() @ d for block in self.w.split(8192)])
            self.monotone = bool((self.response >= self.response[self.tid]).sum() == 1)

    def logits(self, rows):
        # RMS is a positive per-row constant and cancels in a rank comparison.
        return (rows.float() * self.gamma).to(self.w.dtype) @ self.w.T

    def ranks(self, rows):
        return torch.cat([_rank(self.logits(part), self.tid) for part in rows.split(128)])

    def edit_neurons(self, rows):
        """Algorithm 2 using a scalar coordinate along U^+[:, target]."""
        self._prepare_direction()
        rows = rows.float()
        logits = self.logits(rows).float()
        base = logits[:, self.tid].clone()
        logits.sub_(base[:, None])
        diff = self.response - self.response[self.tid]
        # In the common monotone case each competitor has exactly one
        # crossing with the target. Count crossings by binary search rather
        # than materializing a [neurons, vocabulary] matrix on every step.
        if self.monotone:
            thresholds = logits.div_(-diff)
            thresholds[:, self.tid] = -torch.inf
            thresholds = thresholds.sort(dim=-1).values
        b = torch.zeros_like(base)
        lt = torch.full_like(base, -10.0)
        active = torch.ones_like(base, dtype=torch.bool)
        best_b = b.clone()
        best_err = torch.full_like(base, float("inf"))
        mid = (self.nlow + self.nhigh) / 2
        for i in range(ITERATIONS):
            neuron = rows + b[:, None] * self.direction
            rms = (neuron.square().mean(-1) + self.eps).sqrt()
            # Replace the current normalized target logit by lt. Invert
            # RMSNorm with the same per-neuron RMS before reprojecting.
            b = b + (rms * lt - (base + b * self.response[self.tid]))
            if self.monotone:
                before = torch.searchsorted(thresholds, b[:, None], right=True, out_int32=True)
                rank = self.vocab + 1 - before.flatten()
            else:
                shifted = torch.addcmul(logits, b[:, None], diff)
                rank = 1 + (shifted > 0).sum(-1, dtype=torch.int32)
            error = (rank.float() - mid).abs()
            better = active & (error < best_err) & torch.isfinite(b)
            best_b = torch.where(better, b, best_b)
            best_err = torch.where(better, error, best_err)
            active &= (rank < self.nlow) | (rank > self.nhigh)
            lt *= torch.where(rank < self.nlow, 1.3, 0.8)
            if i % 4 == 3 and not active.any():
                break
        # Retain the nearest finite iterate when the discrete rank skips
        # the tolerance interval at the iteration limit.
        return best_b[:, None] * self.direction, active


class _Patch:
    """Contiguous sparse columns, an inverse index, and amortized growth."""
    def __init__(self, proj, device, dtype, state, key):
        width, hidden = proj.in_features, proj.out_features
        self.ids = torch.empty(width, device=device, dtype=torch.long)
        self.slots = torch.full_like(self.ids, -1)
        self.count = 0
        self.delta = torch.empty((0, hidden), device=device, dtype=dtype)
        if "columns." + key in state:
            self.add(state["columns." + key].to(device), state["delta." + key].to(device))

    def add(self, ids, change):
        slots = self.slots[ids]
        missing = slots < 0
        new = ids[missing]
        end = self.count + new.numel()
        if new.numel():
            if end > self.delta.shape[0]:
                size = min(self.ids.numel(), max(end, 64, self.delta.shape[0] * 2))
                storage = self.delta.new_zeros((size, self.delta.shape[1]))
                storage[:self.count].copy_(self.delta[:self.count])
                self.delta = storage
            self.ids[self.count:end] = new
            self.slots[new] = torch.arange(self.count, end, device=ids.device)
            self.count = end
            slots = self.slots[ids]
        self.delta[slots] = (self.delta[slots].float() + change.float()).to(self.delta.dtype)

    def apply(self, x, output):
        if not self.count:
            return output
        z = x.index_select(-1, self.ids[:self.count])
        return output + (z.to(self.delta.dtype) @ self.delta[:self.count]).to(output.dtype)

    def probe(self, proj, ids, x):
        # Call the outer PEFT forward directly to bypass only our hook.
        # Unit vectors traverse both the packed base and the active LoRA.
        basis = x.new_zeros((ids.numel() + 1, proj.in_features))
        basis[:-1].scatter_(1, ids[:, None], 1)
        values = proj.forward(basis)
        rows = values[:-1] - values[-1]
        if self.count:
            slots = self.slots[ids]
            rows = rows + self.delta[slots.clamp_min(0)].to(rows.dtype) * (slots >= 0)[:, None]
        return rows


def _layer_hook(lens, patch, residual, stats):
    def edit(proj, args, output):
        x = args[0]
        a = x[0, -1]
        prev = residual.pop()
        h = prev + patch.apply(a, output[0, -1])
        initial = int(lens.ranks(h[None])[0])
        if initial < lens.low:
            ids = a.topk(min(a.numel(), TOP_K)).indices
            candidates = patch.probe(proj, ids, x)
            order = lens.ranks(candidates).argsort(stable=True)[:lens.budget]
            ids = ids[order]
            change, missed = lens.edit_neurons(candidates[order])
            # Explicitly screen proposed writes, independent of residual stopping.
            proposed = candidates[order].float()
            norm = proposed.norm(dim=-1).clamp_min(1.e-12)
            ratio = change.float().norm(dim=-1)/norm
            safe = torch.isfinite(ratio) & (ratio <= 1.0)
            valid = (~missed) & safe
            stats["attempted"] += int(len(ids))
            stats["unconverged"] += int(missed.sum())
            stats["unsafe"] += int((~safe).sum())
            ids, change = ids[valid], change[valid]
            if ids.numel():
                trial = h.float() + (a[ids, None].float()*change).cumsum(0)
                ranks = lens.ranks(trial)
                ok = (ranks >= lens.low) & (ranks <= lens.high)
                partial = (ranks > initial) & (ranks < lens.low)
                if bool(ok.any()):
                    count = int(ok.int().argmax())+1
                    stats["within_margin"] += 1
                elif bool(partial.any()):
                    count = int(ranks.masked_fill(~partial, -1).argmax())+1
                else:
                    count = 0
                if count:
                    patch.add(ids[:count], change[:count])
                    stats["updates"] += count
                    stats["layers_edited"] += 1
        stats["layers_seen"] += 1
        # Propagate the updated output for *all* positions into later layers.
        return patch.apply(x, output)
    return edit


def _snapshot(patches, stats, fingerprint, lens):
    state = {"version": VERSION, "fingerprint": fingerprint, "layers": len(patches),
             "excluded": lens.excluded, "vocab": lens.vocab, "residual_low": lens.low, "residual_high": lens.high,
             "neuron_low": lens.nlow, "neuron_high": lens.nhigh, **stats}
    for i, patch in enumerate(patches):
        if patch.count:
            state[f"columns.{i}"] = patch.ids[:patch.count].to("cpu", copy=True)
            state[f"delta.{i}"] = patch.delta[:patch.count].to("cpu", copy=True)
    return state


@torch.no_grad()
def fit(model, tok, layers, records, work: Path, log):
    """Return a portable edit. No hooks remain installed on return or error."""
    if model.training or not records or not len(layers):
        raise ValueError("REVS requires eval mode, language layers and calibration records")
    tower = next((m for m in model.modules() if hasattr(m, "norm") and
                  getattr(m, "layers", None) is not None and len(m.layers) == len(layers)
                  and m.layers[0] is layers[0]), None)
    if tower is None:
        raise ValueError("Language tower RMSNorm not found")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    resume = work / "revs_resume.pt"
    fingerprint = _fingerprint(model, records, layers)
    saved = {}
    stats = dict(n=0, tokens=0, skipped=0, updates=0, layers_seen=0,
                 layers_edited=0, within_margin=0, unconverged=0, attempted=0, unsafe=0)
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint or not 0 <= saved["n"] <= len(records):
            raise ValueError("REVS resume does not match this model and calibration order")
        stats.update({k: saved[k] for k in stats})
        log(stage="revs_resume", n=stats["n"])
    log(stage="revs_start", n=len(records))
    lens = _Lens(model, tower.norm)
    device = lens.w.device
    dtype = model.get_input_embeddings().weight.dtype
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = signature(base.forward).parameters
    forward_opts = {name: 1 for name in ("logits_to_keep", "num_logits_to_keep") if name in params}
    patches = [_Patch(layer.mlp.down_proj, device, dtype, saved, str(i))
               for i, layer in enumerate(layers)]
    del saved
    handles, residual = [], []
    last_save = monotonic()

    def capture(norm, args):
        residual.append(args[0][0, -1])

    try:
        for layer, patch in zip(layers, patches):
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(capture))
            handles.append(layer.mlp.down_proj.register_forward_hook(
                _layer_hook(lens, patch, residual, stats)))
        for ix in range(stats["n"], len(records)):
            row = records[ix]
            if not row["ids"] or not row["gold"]:
                raise ValueError("REVS requires nonempty prefix and target tokens")
            start = stats["tokens"]
            for tid, context, budget in _targets(tok, row):
                lens.begin(tid)
                lens.budget = budget
                ids = torch.tensor([context], dtype=torch.long, device=device)
                seen = stats["layers_seen"]
                model(input_ids=ids, attention_mask=torch.ones_like(ids),
                      use_cache=False, return_dict=True, **forward_opts)
                if residual or stats["layers_seen"] - seen != len(layers):
                    raise RuntimeError("REVS decoder traversal failed")
                stats["tokens"] += 1
            stats["skipped"] += int(start == stats["tokens"])
            stats["n"] = ix + 1
            if ix == 0 or (ix + 1) % 10 == 0 or ix + 1 == len(records):
                log(stage="revs_fit", **stats)
            if ix + 1 < len(records) and (ix == 0 or monotonic() - last_save >= 300):
                temp = resume.with_suffix(".partial")
                torch.save(_snapshot(patches, stats, fingerprint, lens), temp)
                temp.replace(resume)
                last_save = monotonic()
    finally:
        for handle in handles:
            handle.remove()
    return _snapshot(patches, stats, fingerprint, lens)


def install(layers, state):
    """Install a fixed sparse edit, returning removable handles."""
    if state["version"] != VERSION or state["layers"] != len(layers):
        raise ValueError("Incompatible REVS state")
    handles = []

    def apply(ids, delta):
        def hook(proj, args, output):
            z = args[0].index_select(-1, ids)
            return output + (z.to(delta.dtype) @ delta).to(output.dtype)
        return hook

    try:
        for i, layer in enumerate(layers):
            if f"columns.{i}" not in state:
                continue
            proj = layer.mlp.down_proj
            device = proj.weight.device
            ids = state[f"columns.{i}"].to(device)
            delta = state[f"delta.{i}"].to(device)
            if delta.shape != (ids.numel(), proj.out_features) or not torch.isfinite(delta).all():
                raise ValueError("Invalid REVS column matrix")
            handles.append(proj.register_forward_hook(apply(ids, delta)))
        return handles
    except Exception:
        for handle in handles:
            handle.remove()
        raise
