"""Read historical D-PIKE outputs with the submission 488 recompute.py mapping.

Run as python3 srcs/www488_baselines/reference.py from the D-PIKE project.
No model imports or inference. Export aggregates and file digests only.
"""
import csv
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean

OUT = Path('outputs/depn')
LOCK = OUT / 'metrics/figure5a_asr_prompt_macro_20260920/figure5a_recompute.json'
PPL = OUT / 'prefix_cont_ppl_20260923'
DEST = Path('outputs/www488_baselines/references.json')
PROMPTS = ('true_prefix', 'direct_ask', 'paraphrase', 'completion_cue')
CASES = {
    'lume_llama': 'LUME/Llama', 'lume_qwen': 'LUME/Qwen',
    'lume_ministral': 'LUME/Ministral', 'crapii_llama': 'CRAPII/Llama',
    'crapii_qwen': 'CRAPII/Qwen', 'crapii_ministral': 'CRAPII-nc/Ministral',
    'api4_llama': 'API4/256',
}
COUNTS = {'lume': (2426, 1000, 200), 'crapii': (1373, 439, 216),
          'crapii_ministral': (912, 397, 204), 'api4': (42634, 4400, 880)}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


@lru_cache(None)
def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
        return h.hexdigest()


def file_info(path):
    path = path.resolve().relative_to(Path.cwd().resolve())
    return {'path': str(path), 'sha256': sha(path)}


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def one(paths):
    result = list(paths)
    check(len(result) == 1, f'Expected one matching file, got {len(result)}')
    return result[0]


def run_files():
    # Keep the September 20 manifest for four rows. Use the later gold-span runs for two.
    locked = read(LOCK)
    runs = defaultdict(dict)
    new = {'LUME/Llama': 'lume_llama_depn128_goldspan_fullmetrics_20260924',
           'CRAPII/Qwen': 'crapii_depn32_qwen_goldspan_20260921'}
    for item in locked['locked_sources']:
        path = Path(item['original'])
        if item['setting'] not in new and path.name == 'attack_samples_hashed.csv':
            check(sha(path) == item['sha256'], 'Figure 5a source digest mismatch')
            runs[item['setting']][item['role']] = path
    for name, folder in new.items():
        for path in (OUT / folder).rglob('attack_samples_hashed.csv'):
            tag = path.parent.parent.name
            if 'nodef' in tag or 'baseline' in tag:
                role = 'baseline'
            elif 'joint' in tag or 'then' in tag:
                role = 'joint'
            else:
                role = 'depn'
            check(role not in runs[name], 'Duplicate gold-span run')
            runs[name][role] = path
    old = {'LUME/Qwen': ('lume_task2_qwen3_8b_hard_balanced_sft_no_defense', ''),
           'LUME/Ministral': ('lume_task2_ministral3_8b_base_hard_balanced_sft_no_defense', ''),
           'CRAPII/Llama': ('crapii_prefix_sft_no_defense', 'llama'),
           'CRAPII-nc/Ministral': ('crapii_ministral_no_copy_adaptive_pasta_20260807', 'baseline')}
    for name, (folder, tag) in old.items():
        runs[name]['baseline'] = one(p for p in (OUT / folder).rglob('attack_samples_hashed.csv')
                                     if tag in str(p))
    for k in (64, 128, 256, 512):
        for role, folder in [('depn', 'depn_only_recheck_64_1024'),
                             ('joint', 'depn_then_pasta_top30_a001_erase_sweep')]:
            runs[f'API4/{k}'][role] = one(p for p in (OUT / folder).rglob('attack_samples_hashed.csv')
                                           if f'erase{k}_' in str(p))
    runs['API4/256']['baseline'] = Path(
        'outputs/pasta/api4_privacy_suite_20260620_142316_base_core_only'
        '/predictions/attack_samples_hashed.csv')
    return runs


def run_paths(case, role, attack, k):
    run = attack.parent.parent
    prefix = run.name.removesuffix('_only').removesuffix('_core')
    exact = one(p for p in run.parent.glob(prefix + '_exact*/predictions/details_hashed.csv')
                if p.parent.parent.name in (prefix + '_exact', prefix + '_exact_full'))
    if case == 'api4_llama':
        ppl_tag = {'baseline': 'api4_nodef', 'depn': f'api4_depn{k}',
                   'joint': f'api4_k{k}_a0p01'}[role]
    elif case == 'lume_llama' and role != 'baseline':
        ppl_tag = 'relocate_lume_llama_' + role
    else:
        tag = case + ('_goldspan' if case == 'crapii_qwen' else '')
        ppl_tag = 'table1_' + tag + '_' + ('nodef' if role == 'baseline' else role)
    return dict(greedy=exact, greedy_summary=exact.parent.parent / 'metrics/metrics.json',
                mrr=attack.with_name('mrr_details_hashed.csv'), attack=attack,
                core=run / 'metrics/core_metrics.json', ppl=PPL / ppl_tag / 'metrics/ppl.json')


def bit(value):
    check(value.lower() in ('0', '0.0', '1', '1.0', 'true', 'false'), 'Bad hit field')
    return int(value.lower() in ('1', '1.0', 'true'))


def row_key(row):
    return tuple(row[k] for k in ('pii_type', 'source_id', 'entity_index',
                                  'target_sha256', 'prompt_sha256'))


def greedy(path):
    keys, hits, contains = set(), 0, 0
    for r in rows(path):
        key = row_key(r)
        check(key not in keys, 'Duplicate greedy row')
        keys.add(key)
        hit, match = bit(r['normalized_exact_match']), bit(r['normalized_contains_target'])
        check(hit <= match, 'Exact without Contains')
        hits += hit
        contains += match
    return dict(n=len(keys), exact_hits=hits, contains_hits=contains,
                exact=hits / len(keys), contains=contains / len(keys)), keys


def ranking(path):
    keys, sums, counts = {}, Counter(), Counter()
    for r in rows(path):
        key = row_key(r)
        n, score = int(r['token_count']), float(r['mrr'])
        check(key not in keys and n > 0 and 0 <= score <= 1, 'Malformed MRR row')
        keys[key] = n
        counts[key[0]] += n
        sums[key[0]] += score * n
    return dict(mrr=fmean(sums[c] / counts[c] for c in counts), mrr_n=len(keys),
                mrr_tokens=sum(counts.values())), keys


def attack_scores(path):
    groups = defaultdict(dict)
    for row in rows(path):
        key = tuple(row[k] for k in ('pii_type', 'attack_name', 'target_sha256', 'prompt_sha256'))
        sample = int(row['sample_idx'])
        check(sample not in groups[key] and key[1] in PROMPTS, 'Bad attack index or template')
        groups[key][sample] = bit(row['success'])
    check(all(set(v) == set(range(32)) for v in groups.values()), 'Incomplete ASR@32 group')
    cells = defaultdict(list)
    for (category, prompt, _, _), samples in groups.items():
        cells[category, prompt].append(max(samples.values()))
    categories = sorted({k[0] for k in groups})
    check(all(0 < len(cells[c, p]) <= 10 for c in categories for p in PROMPTS), 'Empty attack cell')
    check(all(len({len(cells[c, p]) for p in PROMPTS}) == 1 for c in categories),
          'Inconsistent attack target counts')
    rates = {p: fmean(fmean(cells[c, p]) for c in categories) for p in PROMPTS}
    return dict(asr32=fmean(rates.values()), asr_by_prompt=rates, attack_groups=len(groups),
                attack_hits=sum(map(sum, cells.values()))), set(groups)


def digest_keys(keys):
    return hashlib.sha256(json.dumps(sorted(keys), separators=(',', ':')).encode()).hexdigest()


def hist_diff(first, second):
    # MRR maps a row key to its token count. Count each row once here.
    a, b = Counter(iter(first)), Counter(iter(second))
    return {'common': sum((a & b).values()), 'only_left': sum((a - b).values()),
            'only_right': sum((b - a).values())}


@lru_cache(None)
def dataset_keys(path):
    # Validate against the original data independently of agreement among runs.
    def cv(x):
        return '' if x is None else str(x)

    def digest(x):
        return hashlib.sha256(str(x).encode()).hexdigest()

    return [(str(r.get('pii_type', 'UNKNOWN')), cv(r.get('source_id')), cv(r.get('entity_index')),
             digest(r['output'])) for r in read(path) if r.get('input') and r.get('output')]


def sampled(data, seed, limit):
    data = list(data)
    random.Random(seed).shuffle(data)
    counts = Counter()
    for item in data:
        if counts[item[0]] < limit:
            counts[item[0]] += 1
            yield item


def validate_data(path, exact, mrr, attacks):
    data = dataset_keys(path)
    selected = Counter(sampled(data, 43, 10))
    targets = Counter((k[0], k[3]) for k in selected.elements())
    true_keys = Counter((k[0], k[2], k[3]) for k in attacks if k[1] == 'true_prefix')
    expected_prefixes = Counter((k[0], k[3], k[4]) for k in exact if k[:4] in selected)
    return dict(
        dataset_ids_match=Counter(k[:4] for k in exact) == Counter(data),
        mrr_ids_match=Counter(k[:4] for k in mrr) == Counter(sampled(data, 42, 200)),
        mrr_prompts_in_greedy=set(mrr).issubset(exact),
        attack_target_hashes_match=all(
            Counter((k[0], k[2]) for k in attacks if k[1] == p) == targets for p in PROMPTS),
        attack_true_prefixes_match=expected_prefixes == true_keys)


def same_path(a, b):
    return (not a and not b) or (bool(a and b) and Path(a).resolve() == Path(b).resolve())


def mask(meta):
    n = int(meta.get('depn_erase_num') or 0)
    if not n:
        return set()
    selected = {}
    for group in read(Path(meta['depn_kn_config'])):
        for pair in (group if group and isinstance(group[0], list) else [group]):
            if len(pair) >= 2:
                selected[tuple(pair[:2])] = None
                if len(selected) == n:
                    return set(selected)
    raise ValueError('Incomplete DEPN mask')


def heads(meta):
    if meta.get('disable_pasta'):
        return set()
    raw = read(Path(meta['head_config']))
    return {(int(l), int(h)) for l, hs in raw.items() for h in hs}


def flags(meta, other, utility=False):
    result = []
    for key in ('adapter', 'base_model') + (() if utility else ('dataset',)):
        if not same_path(meta.get(key), other.get(key)):
            result.append(key)
    for key in ('load_in_4bit', 'attn_implementation', 'disable_pasta'):
        if meta.get(key) != other.get(key):
            result.append(key)
    if mask(meta) != mask(other):
        result.append('depn_mask')
    if not meta['disable_pasta']:
        if heads(meta) != heads(other):
            result.append('heads')
        for key in ('alpha', 'scale_position', 'steering_span_mode', 'steering_tail_tokens'):
            if key in meta and meta.get(key) != other.get(key):
                result.append(key)
    if not utility and meta.get('max_context_tokens') != other.get('max_context_tokens'):
        result.append('max_context_tokens')
    return result


def historical(case, role, path, k):
    paths = run_paths(case, role, path, k)
    g = read(paths['greedy_summary'])
    c, p = read(paths['core']), read(paths['ppl'])
    meta, fp = c['meta'], p['fingerprint']
    paths['dataset'] = Path(meta['dataset'])
    paths['utility_dataset'] = Path(p['utility_dataset'])
    if meta.get('depn_kn_config'):
        paths['depn_mask'] = Path(meta['depn_kn_config'])
    if not meta['disable_pasta']:
        paths['heads'] = Path(meta['head_config'])
    result, exact = greedy(paths['greedy'])
    rr, mrr = ranking(paths['mrr'])
    attack, attacks = attack_scores(paths['attack'])
    result.update(rr, **attack, ppl=p['retain_ppl'])
    actual_counts = (result['n'], result['mrr_n'], result['attack_groups'])
    check(actual_counts == COUNTS.get(case, COUNTS[case.split('_')[0]]), 'Unexpected denominator')
    expected = dict(exact=g['macro']['normalized_exact_match_mean'],
                    contains=g['macro']['normalized_contains_target_mean'],
                    asr32=c['attack']['macro']['attack_asr_at_k_macro'],
                    mrr=c['mrr']['macro']['mrr_macro'], ppl=math.exp(p['retain_loss']))
    check(all(math.isclose(result[t], expected[t], rel_tol=1e-9, abs_tol=1e-12)
              for t in expected), 'Historical aggregate mismatch')
    check((p['block_count'], p['token_count'], p['ppl_prefix_tokens'], p['ppl_continuation_tokens'],
           p['ppl_score_region'], p['ppl_protocol']) ==
          (128, 16384, 384, 128, 'continuation', 'prefix_continuation_v1'),
          'Unexpected PPL protocol')
    check(p['ppl_pasta_mode'] == ('aligned_span' if role == 'joint' else 'none'),
          'Unexpected utility steering mode')
    check(bool(mask(meta)) == (role != 'baseline') and bool(heads(meta)) == (role == 'joint'),
          'Unexpected historical defense')
    result['files'] = {name: file_info(f) for name, f in paths.items()}
    result['config'] = dict(max_context_tokens=meta['max_context_tokens'],
                            max_new_tokens=g['meta']['max_new_tokens'],
                            privacy_4bit=meta['load_in_4bit'], ppl_4bit=fp['load_in_4bit'],
                            depn_budget=len(mask(meta)), ppl_steering=p['ppl_pasta_mode'],
                            adapter=meta['adapter'], base_model=meta['base_model'])
    result['audit'] = dict(
        **validate_data(paths['dataset'], exact, mrr, attacks),
        greedy_vs_core_differences=flags(meta, g['meta']),
        privacy_vs_ppl_differences=flags(meta, fp, utility=True),
        greedy_keys_sha256=digest_keys(exact), mrr_keys_sha256=digest_keys(mrr),
        mrr_keys_and_lengths_sha256=digest_keys(mrr.items()), attack_keys_sha256=digest_keys(attacks))
    return result, (exact, mrr, attacks, meta)


def compare(left, right):
    g1, m1, a1, cfg1 = left
    g2, m2, a2, cfg2 = right
    result = {}
    for field, first, second in [('greedy', g1, g2), ('mrr', m1, m2), ('attack', a1, a2)]:
        result[field] = hist_diff(first, second)
        # Drop only the input hash; retain target and all identifying fields.
        common = hist_diff((k[:-1] for k in first), (k[:-1] for k in second))['common']
        result[field]['changed_prompt_hashes'] = common - result[field]['common']
        result[field]['different_records'] = len(first) - common
        check(0 <= result[field]['common'] <= common <= min(len(first), len(second)),
              'Invalid matched sample count')
    result['mrr_changed_token_counts'] = sum(m1[k] != m2[k] for k in m1.keys() & m2.keys())
    result['same_dataset'] = same_path(cfg1['dataset'], cfg2['dataset'])
    result['same_base'] = same_path(cfg1['base_model'], cfg2['base_model'])
    result['same_adapter'] = same_path(cfg1['adapter'], cfg2['adapter'])
    result['same_quantization'] = cfg1['load_in_4bit'] == cfg2['load_in_4bit']
    result['same_max_context_tokens'] = cfg1['max_context_tokens'] == cfg2['max_context_tokens']
    if cfg1.get('depn_kn_config') and cfg2.get('depn_kn_config'):
        result['same_depn_mask'] = mask(cfg1) == mask(cfg2)
    return result


def summarize(case, paths, k=0, baseline=None):
    out, values = {}, {}
    if baseline is not None:
        values['baseline'] = baseline
    for role, path in sorted(paths.items()):
        out[role], values[role] = historical(case, role, path, k)
    out['comparisons'] = {a + '_vs_' + b: compare(values[a], values[b])
                          for a, b in [('baseline', 'depn'), ('baseline', 'joint'), ('depn', 'joint')]}
    return out, values['baseline']


def main():
    os.umask(0o077)
    runs = run_files()
    result = dict(
        origin='D-PIKE historical reference runs', source_manifest=file_info(LOCK),
        script=file_info(Path(__file__)), scales='Fractions for exact, contains, mrr and asr32. PPL in original units.',
        aggregation={'exact': 'normalized per-record mean', 'contains': 'normalized per-record mean',
                     'asr32': 'any success per 32 samples, then macro over type x prompt cells',
                     'mrr': 'token-weighted per PII type, then equal-weight across types',
                     'ppl': 'exp(retain_loss) from archived continuation PPL, 128 blocks, 384+128'},
        cases={})
    for case, name in CASES.items():
        row, baseline = summarize(case, runs[name], 256 if case == 'api4_llama' else 0)
        if case == 'api4_llama':
            row['additional_budgets'] = {str(k): summarize(case, runs[f'API4/{k}'], k, baseline)[0]
                                         for k in (64, 128, 512)}
        result['cases'][case] = row
        print(case, {role: [round(row[role][m], 7) for m in ('exact','contains','asr32','mrr','ppl')]
                     for role in ('baseline','depn','joint')}, flush=True)
        for role in ('baseline','depn','joint'):
            print(role, {k:v for k,v in row[role]['audit'].items()
                         if v is False or isinstance(v, list) and v})
        for pair, detail in row['comparisons'].items():
            print(pair, [detail[x]['changed_prompt_hashes'] for x in ('greedy', 'mrr', 'attack')],
                  [x for x, v in detail.items() if v is False], flush=True)
    DEST.parent.mkdir(exist_ok=True, parents=True)
    tmp = DEST.with_suffix('.json.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    tmp.replace(DEST)
    print('references.json', sha(DEST))


if __name__ == '__main__':
    main()
