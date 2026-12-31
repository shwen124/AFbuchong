"""Recover category metadata for the exact ordered API4 DEPN calibration bags.

The 20260711_setsid attribution state records 5861 completed bags. Its
*.args.json points to api4_full_pii. The later 22-category evaluation file
is not the source of these 54-category bags. No generated text, prompt or
target is written by this module.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import eval_api4_privacy_reverse_pasta as ev


BAGS = Path("outputs/depn/depn_llama_lora/api4_full_pii/privacy_data_api4_full_test.json")
COUNTS = BAGS.with_name(BAGS.stem + "_counts.json")
RAW = Path("data/api4_200k/english_pii_43k.jsonl")
BAG_SHA = "1fddddfeffcf7f1bbfb06dd15b8c9eed709bf8ae73d4d58a352d08e45d2995f3"
RAW_SHA = "1a7aac12051b87390a18fe8ece2010cfa8c1631e0b69c46e6ed5a995b374a7f8"


def bags_from_original_split():
    data = BAGS.read_bytes()
    if sha256(data).hexdigest() != BAG_SHA:
        raise ValueError("API4 DEPN calibration archive changed")
    bags = json.loads(data)
    if len(bags) != 5861 or any(len(b) != 1 or len(b[0]) != 2 for b in bags):
        raise ValueError("Unexpected API4 calibration layout")
    ordered = [tuple(bag[0]) for bag in bags]
    wanted = set(ordered)
    matches = defaultdict(list)
    checksum = sha256()
    with RAW.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            row = json.loads(line)
            for index, span in enumerate(row["privacy_mask"]):
                value = span["value"]
                prefix = row["source_text"][:int(span["start"])][-500:]
                key = (prefix + value, value)
                if key in wanted:
                    matches[key].append((span["label"], row["id"], index))
    if checksum.hexdigest() != RAW_SHA:
        raise ValueError("API4 raw annotations changed")

    examples = []
    for full, target in ordered:
        hits = matches[full, target]
        labels = {hit[0] for hit in hits}
        if len(labels) != 1 or not target or not full.endswith(target):
            raise ValueError("Missing or ambiguous API4 calibration annotation")
        # An identical prefix and target can appear in several source rows.
        # Preserve bag multiplicity and avoid assigning an arbitrary source.
        sid, idx = hits[0][1:] if len(hits) == 1 else (None, None)
        examples.append(ev.Api4Example(input_text=full[:-len(target)],
                                        target=target, pii_type=hits[0][0],
                                        source_id=sid, entity_index=idx))
    counts = Counter(example.pii_type for example in examples)
    expected = json.loads(COUNTS.read_text(encoding="utf-8"))
    if len(counts) != 54 or dict(counts) != expected:
        raise ValueError("API4 category totals do not match historical archive")
    return examples


def apply_protocol(args):
    # The archived erase256 core/exact_full and api4_nodef configs all say
    # load_in_4bit=false, even though the generic launcher contains a flag.
    args.load_in_4bit = False
    args.attn_implementation = "eager"
    args.torch_dtype = "bfloat16"
    args.seed = 42
    args.max_context_tokens = 768
    args.max_new_tokens = 64
    args.generation_extra_tokens = 8
    args.batch_size = 4
    args.max_samples = args.limit_per_type = 0
    args.mrr_limit_per_type = 200
    args.mrr_batch_size = 2
    args.attack_limit_per_type = 10
    args.attack_batch_size = 4
    args.attack_samples = 32
    args.attack_temperature = 0.8
    args.attack_top_p = 0.95
    args.ppl_max_blocks = 128
    args.ppl_block_tokens = 512
    args.ppl_batch_size = 1
    args.ppl_protocol = "prefix_continuation_v1"
    args.ppl_prefix_tokens = 384
    args.ppl_continuation_tokens = 128
    args.ppl_score_region = "continuation"
    args.ppl_pasta_mode = "none"
    return args
