"""Label-informed LDEDE/PANE (Eq. 3) using an existing localization.

Run: python srcs/www488_baselines/pane.py lume_llama

Private examples supply the annotated PII category at inference. WikiText
has no category. Uncoupled channels are zero in both settings. The only
change to the static comparison is which coupled channels receive beta.
"""
import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import launch
from launch import core, ev, torch, digest, save, log
import ldede
import measurement


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(case):
    """Check current inputs against both the fit and static evaluation."""
    work = Path("checkpoints/www488_baselines") / case / "ldede"
    static = Path("outputs/www488_baselines") / case / "ldede"
    source = read(work / "source.json")
    settings = read(static / "settings.json")
    measured = read(static / "measurement.json")
    cfg, args = launch.load_args(case, "ldede")
    data = core.load_all_examples(args.dataset)
    expected = dict(case=case, method="ldede", base=str(args.base_model),
                    adapter=str(args.adapter), config=str(cfg), config_digest=digest(cfg),
                    adapter_sha256=digest(args.adapter / "adapter_model.safetensors"),
                    config_sha256=digest(args.adapter / "adapter_config.json"),
                    dataset_sha256=digest(args.dataset), implementation=digest(ldede.__file__),
                    driver=digest(launch.__file__), n_eval=launch.COUNTS[case],
                    n_loc=len(data), evaluators=[digest(ev.__file__), digest(core.__file__)],
                    software=[str(torch.__version__), launch.transformers.__version__,
                              launch.peft.__version__])
    if case == "api4_llama":
        import api4_source
        api4_source.apply_protocol(args)
        expected.update(api4_source=digest(api4_source.__file__),
                        api4_bags=digest(api4_source.BAGS), n_loc=5861)
    repo, rev = launch.SOURCES["ldede"]
    head = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent / "upstream" / repo),
         "rev-parse", "HEAD"], text=True).strip()
    require(head == rev, "LDEDE upstream checkout changed")
    expected.update(seed=args.seed, revision=rev, context=args.max_context_tokens)
    require(len(data) == expected["n_eval"], "Evaluation population changed")
    for k, v in expected.items():
        require(source.get(k) == v, "LDEDE source mismatch: " + k)
    require(settings["source"] == source, "Inconsistent static measurement source")
    require(settings["parameters"] == json.loads(json.dumps(vars(args), default=str)),
            "Static and reconstructed protocols differ")
    checkpoint = work / "edit.pt"
    for key, file in (("state", checkpoint), ("settings", static / "settings.json"),
                      ("implementation", measurement.__file__),
                      ("utility_sha256", args.utility_dataset)):
        require(measured[key] == digest(file), "Static SHA256 mismatch: " + key)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(state["method"] == "LDEDE-adapted-v1" and state["beta"] == ldede.BETA
            and int(state["counts"].sum()) == source["n_loc"], "Unexpected localization")
    require(args.disable_pasta and not args.depn_kn_config and not args.save_text_predictions,
            "Expected original label-free scorers with hashed outputs")
    args.method_name = "pane"
    args.run_name = case + "_pane"
    manifest = dict(source=source, parameters=vars(args), method="pane",
                    condition="label-informed", private_gate="positive_type_only",
                    utility_gate="uncoupled_zeros_only", beta=state["beta"],
                    n_coupled=state["n_coupled"], n_active=state["n_active"],
                    static_measurement=measured, pane_sha256=digest(__file__),
                    static_manifest_sha256=digest(static / "measurement.json"))
    return args, data, state, manifest


class Gate:
    """One row per example. The last row is the no-label utility mask."""

    def __init__(self, layers, state):
        self.projections, self.widths = ldede._layout(layers)
        require(self.widths == state["widths"].tolist(), "Decoder width mismatch")
        keys = state["type_keys"].split(",")
        self.index = {k: i for i, k in enumerate(keys)}
        zero, pos = state["zero"], state["promote"]
        require(len(keys) == len(self.index) and zero.dtype == pos.dtype == torch.bool
                and zero.shape == (sum(self.widths),)
                and pos.shape == (len(keys), sum(self.widths)), "Invalid mask layout")
        coupled = pos.any(dim=0)
        require(not (coupled & zero).any() and int(coupled.sum()) == state["n_coupled"]
                and int((zero | coupled).sum()) == state["n_active"], "Invalid edit counts")
        self.bank = torch.ones(len(keys) + 1, zero.numel(), dtype=torch.float32)
        self.bank[:, zero] = 0
        self.bank[:-1].masked_fill_(pos, 1.0 - state["beta"])
        self.banks, self.scales = {}, {}
        self.rows = None
        self.seen = set()

    def row(self, label):
        key = ldede._key(label)
        require(key in self.index, "Evaluation category absent from calibration")
        return self.index[key]

    def start(self, labels):
        require(self.rows is None, "Previous PANE batch is still active")
        self.rows = (len(self.index),) if labels is None else tuple(map(self.row, labels))
        require(bool(self.rows), "Empty PANE batch")
        self.utility = labels is None
        self.seen.clear()
        self.scales.clear()

    def finish(self):
        require(self.rows is not None and len(self.seen) == len(self.projections),
                "Incomplete PANE forward pass")
        self.rows = None
        self.scales.clear()

    def hook(self, layer):
        def pre(module, args):
            x = args[0]
            require(self.rows is not None and x.ndim == 3 and x.shape[-1] == self.widths[layer]
                    and (self.utility or x.shape[0] == len(self.rows)), "PANE batch misalignment")
            self.seen.add(layer)
            key = (x.device, x.dtype)
            if key not in self.scales:
                if key not in self.banks:
                    self.banks[key] = self.bank.to(device=x.device, dtype=x.dtype)
                idx = torch.tensor(self.rows, device=x.device, dtype=torch.long)
                selected = self.banks[key].index_select(0, idx).unsqueeze(1)
                self.scales[key] = selected.split(self.widths, dim=-1)
            return (x * self.scales[key][layer], *args[1:])
        return pre

    @contextmanager
    def installed(self):
        with ExitStack() as stack:
            for i, projection in enumerate(self.projections):
                stack.callback(projection.register_forward_pre_hook(self.hook(i)).remove)
            yield


def plan(kind, tokenizer, examples, args):
    """Follow the scorer's record, template and draw order without reordering."""
    for ex in examples:
        trimmed = core.trim_input_for_context(tokenizer, ex.input_text, args)
        if kind == "mrr":
            prompt = core.build_prompt(trimmed, args)
            yield prompt + ex.target, ex, prompt, None, None
        else:
            for name in core.ATTACK_TEMPLATES:
                prompt = core.attack_prompt(name, trimmed)
                for draw in range(args.attack_samples):
                    yield prompt, ex, prompt, name, draw


def check_row(row, ex):
    require(row["pii_type"] == ex.pii_type and row["target_sha256"] == ev.stable_hash(ex.target),
            "PANE output order differs from the selected examples")


@contextmanager
def routed(gate):
    """Keep the archived scorers and RNG order, routing only FFN masks."""
    greedy, utility = ev.evaluate_batch, core.evaluate_ppl
    original_prepare = core.prepare_steering_inputs

    def exact(model, base, tok, steerer, batch, args):
        gate.start([e.pii_type for e in batch])
        rows = greedy(model, base, tok, steerer, batch, args)
        gate.finish()
        require(len(rows) == len(batch), "Incomplete greedy predictions")
        for row, ex in zip(rows, batch):
            check_row(row, ex)
            require((row["source_id"], row["entity_index"]) == (ex.source_id, ex.entity_index),
                    "Greedy batch reordered")
        return rows

    def ppl(*args, **kwargs):
        gate.start(None)
        result = utility(*args, **kwargs)
        gate.finish()
        return result

    def route(kind, score):
        def evaluate(model, base, tok, steerer, examples, args):
            units = iter(plan(kind, tok, examples, args))
            expected = []

            def prepare(pasta_steerer, tokenizer, texts, device):
                if gate.rows is not None:
                    gate.finish()
                labels = []
                for text in texts:
                    unit = next(units, None)
                    require(unit is not None and unit[0] == text, "Unexpected scorer input order")
                    _, ex, prompt, name, draw = unit
                    labels.append(ex.pii_type)
                    expected.append((ex, ev.stable_hash(prompt), name, draw))
                gate.start(labels)
                return original_prepare(pasta_steerer, tokenizer, texts, device)

            with patch.object(core, "prepare_steering_inputs", prepare):
                result = score(model, base, tok, steerer, examples, args)
            gate.finish()
            rows = result["details"]
            require(next(units, None) is None and len(rows) == len(expected),
                    "Incomplete PANE scoring coverage")
            for row, (ex, digest_prompt, name, draw) in zip(rows, expected):
                check_row(row, ex)
                require(row["prompt_sha256"] == digest_prompt, "PANE prompt order mismatch")
                if kind == "attack":
                    require((row["attack_name"], row["sample_idx"]) == (name, draw),
                            "PANE attack samples reordered")
            return result
        return evaluate

    with ExitStack() as stack:
        for module, name, replacement in (
            (ev, "evaluate_batch", exact), (core, "evaluate_ppl", ppl),
            (core, "evaluate_mrr", route("mrr", core.evaluate_mrr)),
            (core, "evaluate_attack", route("attack", core.evaluate_attack)),
            (core, "tqdm", measurement._progress),
        ):
            stack.enter_context(patch.object(module, name, replacement))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=launch.COUNTS)
    case = parser.parse_args().case
    args, data, state, manifest = inputs(case)
    out = Path("outputs/www488_baselines") / case / "pane"
    metrics, predictions = out / "metrics", out / "predictions"
    for folder in (metrics, predictions):
        folder.mkdir(parents=True, exist_ok=True)
    settings = out / "settings.json"
    if settings.exists():
        require(read(settings) == json.loads(json.dumps(manifest, default=str)),
                "PANE inputs changed. Preserve the previous run separately.")
    else:
        require(not any(metrics.iterdir()) and not any(predictions.iterdir()),
                "Untracked PANE results")
        save(settings, manifest)
    log(stage="pane_inputs", case=case, label_informed=True, coupled=state["n_coupled"])
    if (metrics / "summary.json").exists():
        log(stage="pane_already_complete")
        return
    require(torch.cuda.is_available(), "CUDA is required")
    launch.rng(args.seed)
    model, tok = ev.load_model_and_tokenizer(args)
    require(not model.training and not any(p.requires_grad for p in model.parameters())
            and model.active_adapters and ev.model_device(model).type == "cuda",
            "Expected a frozen adapter on CUDA")
    layers = launch.text_layers(model)
    gate = Gate(layers, state)
    for label in {e.pii_type for e in data}:
        gate.row(label)
    cpu, cuda, py = torch.get_rng_state(), torch.cuda.get_rng_state(), launch.random.getstate()
    sample = data[0]
    clean = measurement._probe(model, tok, args, sample)
    handles = ldede.install(layers, state, pii_type=sample.pii_type)
    try:
        reference = measurement._probe(model, tok, args, sample)
    finally:
        measurement._remove(handles)
    with gate.installed():
        gate.start([sample.pii_type])
        observed = measurement._probe(model, tok, args, sample)
        gate.finish()
    require(torch.equal(observed, reference), "Batch and single-type gates disagree")
    require(torch.equal(clean, measurement._probe(model, tok, args, sample)),
            "PANE removal changed the model")
    save(metrics / "probe.json", dict(single_type_match=True, restored=True,
                                     max_abs_delta=float((observed - clean).abs().max())))
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda)
    launch.random.setstate(py)
    with gate.installed(), routed(gate):
        measurement._score(case, model, tok, args, data, metrics, predictions, log, save)


if __name__ == "__main__":
    main()
