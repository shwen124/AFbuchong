"""LDEDE adaptation for frozen gated, quantized LoRA causal models.

Paper: https://aclanthology.org/2026.findings-acl.1666.pdf, sec. 3.2/3.3.
Signed means: YS-SM/LDEDE @ 1f0d9de, main/Seesaw/neurons_process/avg.

The FFN projection uses Eq. 1. The paper leaves the relevance seed and
propagation through non-FFN modules unspecified. We seed the teacher-forced
mean ground-truth logit and use native derivatives elsewhere. Static editing
attenuates the union of coupled channels for every input. Supplying pii_type
instead selects Eq. 3's type-informed control, to be reported separately.
No in-place model parameter changes, fine-tuning or sample-level exports.
"""

from hashlib import sha256

import torch


EPS = 1.0e-8
SIGN_EPS = 1.0e-6
BETA = 0.5


def _key(category):
    # Keep even the calibration category strings out of checkpoints and logs.
    return sha256(category.encode("utf-8")).hexdigest()


def _layout(layers):
    projections = [layer.mlp.down_proj for layer in layers]
    if not projections:
        raise ValueError("LDEDE requires the language decoder layers")
    return projections, [int(p.in_features) for p in projections]


def _record_scores(model, projections, record, device):
    """One forward and one backward pass, storing only channel sums.

    For u = W h and incoming relevance R_u = u * g, Eq. 1 gives
    R_h = h * W.T @ (g * u / (u + eps)), with elementwise products.
    Autograd applies the effective transpose of both NF4 and LoRA branches.
    The output hook supplies the ratio and the input hook forms R_h.
    """
    prefix, target = list(record["ids"]), list(record["gold"])
    if not prefix or not target:
        raise ValueError("LDEDE requires nonempty prefix and target token lists")
    inputs = torch.tensor([prefix + target[:-1]], dtype=torch.long, device=device)
    sums = [None] * len(projections)
    source = []
    handles = []

    def capture(i):
        def pre_hook(module, args):
            h = args[0]
            if i == 0:
                h = h.detach().requires_grad_(True)
                source.append(h)
            if not h.requires_grad:
                raise RuntimeError("Disconnected LDEDE projection input")
            activated = h.detach()

            def collect(grad):
                r = activated.float() * grad.float()
                sums[i] = r.reshape(-1, r.shape[-1]).sum(dim=0)

            h.register_hook(collect)
            return (h, *args[1:])
        return pre_hook

    def redistribute(module, args, y):
        value = y.detach()
        bias = getattr(module, "bias", None)

        def rescale(grad):
            u = value.float()
            if bias is not None:
                u = u - bias.detach().float()
            return (grad.float() * (u / (u + EPS))).to(grad.dtype)

        y.register_hook(rescale)

    try:
        for i, proj in enumerate(projections):
            handles.append(proj.register_forward_pre_hook(capture(i)))
            handles.append(proj.register_forward_hook(redistribute))
        logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                       use_cache=False, return_dict=True).logits
        if len(source) != 1 or logits.shape[1] < len(target):
            raise RuntimeError("Unexpected LDEDE decoder or logits layout")
        ids = torch.tensor(target, device=logits.device, dtype=torch.long)
        rows = logits[0, -len(target):]
        score = rows.gather(1, ids[:, None]).float().mean()
        if not torch.isfinite(score).item():
            raise FloatingPointError("Nonfinite LDEDE objective")
        torch.autograd.grad(score, source[0])
        if any(v is None for v in sums):
            raise RuntimeError("Incomplete LDEDE attribution across decoder layers")
        scores = torch.cat([v.to(device) for v in sums])
        if not torch.isfinite(scores).all().item():
            raise FloatingPointError("Nonfinite LDEDE relevance")
        return scores
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode(False)
@torch.enable_grad()
def fit(model, tok, layers, records, work, log):
    """Use calibration labels only. Report a no-op if no channel qualifies."""
    if model.training or not records:
        raise ValueError("LDEDE requires eval mode and nonempty calibration data")
    projections, widths = _layout(layers)
    device = model.get_input_embeddings().weight.device
    keys = sorted({_key(row["pii_type"]) for row in records})
    shape = (len(keys), sum(widths))
    votes = torch.zeros(shape, device=device, dtype=torch.int32)
    signed_total = torch.zeros(shape, device=device, dtype=torch.float32)
    signed_count = torch.zeros_like(votes)
    counts = [0] * len(keys)
    log(stage="ldede_start", n=len(records), types=len(keys))
    for step, row in enumerate(records, 1):
        c = keys.index(_key(row["pii_type"]))
        r = _record_scores(model, projections, row, device)
        if r.numel() != shape[1]:
            raise RuntimeError("LDEDE relevance width mismatch")
        counts[c] += 1
        valid = r.abs() > SIGN_EPS
        signed_total[c].add_(torch.where(valid, r, 0.0))
        signed_count[c].add_(valid)
        # Single-sample global top decile among positive channels. Stable
        # sorting breaks equal-score ties by layer, then by channel index.
        npos = int((r > EPS).sum().item())
        if npos:
            selected = r.argsort(descending=True, stable=True)[:max(1, npos // 10)]
            votes[c, selected] += 1
        if step == 1 or step % 10 == 0 or step == len(records):
            log(stage="ldede_calibration", n=step)

    totals = torch.tensor(counts, dtype=torch.int32, device=device)
    qualified = votes * 2 >= totals[:, None]
    # Eq. 2 averages only positive votes. Negative polarity is obtained
    # separately from all non-negligible signed records, as in Seesaw.
    signed_mean = signed_total / signed_count.clamp_min(1)
    if not torch.isfinite(signed_mean).all().item():
        raise FloatingPointError("Nonfinite LDEDE polarity")
    negative = signed_mean < 0
    # Require two distinct categories even if voting and signed mean for
    # one category differ. A channel can qualify for multiple categories.
    promote = qualified & (negative.sum(dim=0, keepdim=True) > negative.int())
    union = qualified.any(dim=0)
    coupled = promote.any(dim=0)
    n_active = int(union.sum().item())
    n_coupled = int(coupled.sum().item())
    status = "ok" if n_active else "no_qualified_channels"
    log(stage="ldede_" + status, n=n_active, coupled=n_coupled,
        empty_types=int((~qualified.any(dim=1)).sum().item()))
    return {
        "method": "LDEDE-adapted-v1", "status": status,
        "objective": "mean_gold_logit", "non_ffn": "native_derivatives",
        "static": "zero_uncoupled_half_coupled_union",
        "epsilon": EPS, "signed_threshold": SIGN_EPS, "beta": BETA,
        "top_fraction": 0.1, "vote_threshold": 0.5,
        "widths": torch.tensor(widths), "counts": totals.cpu(),
        "type_keys": ",".join(keys), "qualified_counts": qualified.sum(1).cpu(),
        "n_active": n_active, "n_coupled": n_coupled,
        "zero": (union & ~coupled).cpu(), "promote": promote.cpu(),
    }


def install(layers, state, pii_type=None):
    """Default to one fixed mask, including on utility and attack prompts.

    Explicitly provided types not seen in calibration have no known positive
    coupling, so their coupled weights are unchanged per Eq. 3.
    """
    projections, widths = _layout(layers)
    if state["widths"].tolist() != widths:
        raise ValueError("LDEDE state and decoder widths do not match")
    keys = state["type_keys"].split(",")
    promote = state["promote"]
    if pii_type is None:
        attenuate = promote.any(dim=0)
    else:
        key = _key(pii_type)
        attenuate = (promote[keys.index(key)] if key in keys
                     else torch.zeros_like(state["zero"]))
    mask = torch.ones(sum(widths), dtype=torch.float32)
    mask[state["zero"]] = 1.0 - state["strength"]
    mask[attenuate] = 1.0 - state["beta"] * state["strength"]

    def apply_mask(scale):
        cached = {}

        def pre_hook(module, args):
            x = args[0]
            key = (x.device, x.dtype)
            if key not in cached:
                cached[key] = scale.to(device=x.device, dtype=x.dtype)
            return (x * cached[key], *args[1:])
        return pre_hook

    handles = []
    try:
        for proj, scale in zip(projections, mask.split(widths)):
            if (scale != 1).any().item():
                handles.append(proj.register_forward_pre_hook(apply_mask(scale)))
        return handles
    except Exception:
        for handle in handles:
            handle.remove()
        raise

def calibrate(model,tok,layers,work,log,args,signature,core,ev,digest,save):
    import math,json
    from pathlib import Path
    from unittest.mock import patch
    src=Path('checkpoints/www488_baselines/lume_llama/ldede')
    old=json.loads((src/'source.json').read_bytes())
    for k in ('case','adapter_sha256','dataset_sha256','config_sha256','n_loc','revision'):
        assert signature[k]==old[k],k
    checkpoint=src/'edit.pt'
    manifest=json.loads(Path('outputs/www488_baselines/lume_llama/ldede/measurement.json').read_bytes())
    fingerprint=digest(checkpoint)
    assert fingerprint==manifest['state']
    st=torch.load(checkpoint,weights_only=True,map_location='cpu')
    assert int(st['zero'].sum())==2705 and st['n_coupled']==12213 and st['beta']==0.5
    assert args.ppl_max_blocks==128 and args.ppl_block_tokens==512
    blocks=core.load_wikitext_token_blocks(tok,args.utility_dataset,512,192)[160:192]
    assert len(blocks)==32
    base=ev.unwrap_model_for_pasta(model)
    st.update(method='LDEDE-strength-calibrated',static='1-s_uncoupled_and_1-0.5s_coupled',mask_digest=fingerprint)
    candidates=[0.,.0625,.125,.25,.375,.5,.625,.75,.875,1.]
    budget=1.35
    results=[]
    rule=dict(grid=candidates,limit=budget,calibration_blocks_1based=[161,192],formal_blocks_1based=[1,128],
              objective='largest strength with calibration perplexity <= 1.35 times unedited',mask_sha256=fingerprint)
    save(work/'rule.json',rule)
    with patch.object(core,'load_wikitext_token_blocks',return_value=blocks),patch.object(core,'tqdm',lambda it,**kw:it):
        for strength in candidates:
            st['strength']=strength
            handles=install(layers,st) if strength else []
            try:
                p=core.evaluate_ppl(model,base,tok,None,args)
                assert p['block_count']==32 and p['token_count']==4096
                pp=p['retain_ppl']
            finally:
                for h in handles: h.remove()
            if not strength:
                assert pp and math.isfinite(pp)
                raw=pp
            item=dict(strength=strength,ppl=pp,ratio=pp/raw if pp else None,
                      eligible=bool(strength and pp and pp<=budget*raw))
            results.append(item)
            log(stage='strength_test',**item)
            save(work/'calibration.json',dict(**rule,results=results))
    good=[x['strength'] for x in results if x['eligible']]
    if not good: raise ValueError('No nonzero calibration candidate within utility budget')
    st['strength']=max(good)
    st['calibration_ppl_ratio']=next(x['ratio'] for x in results if x['strength']==st['strength'])
    log(stage='strength_chosen',strength=st['strength'],ratio=st['calibration_ppl_ratio'])
    return st
