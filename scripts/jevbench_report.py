"""Secondary analysis: JevBench public-item accuracy by arm and tier, and paired differences against B0 and S1.

Inputs are evaluation.json files from scripts/evaluate_jevbench.py. Arms and seeds are read from each run's
loop and training configuration (B0, S1, S1R64, RT4-K<k>, UG4, UP4). Differences pool over seeds: each
item's correctness is averaged over an arm's seeds before subtracting the reference. The 95% interval is a
percentile bootstrap over items, stratified by tier; the two paraphrases of a standard-tier pair are
resampled together. The interval is conditional on these trained checkpoints (seed variation is shown
separately, per seed) and is not a pre-registered test.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from jevprobe.evaluate import atomic_json

TIERS = ('easy', 'standard', 'hard')
SCOPES = TIERS + ('all',)
ORDER = ('B0', 'S1', 'S1R64', 'RT4-K1', 'RT4-K4', 'RT4-K8', 'UG4', 'UP4')
SHARED = ('model', 'revision', 'letter_token_ids', 'tokens_sha256', 'dtype')
ROLE = 'secondary analysis; not one of the pre-registered claims'


def identify(run):
    """(arm label, training seed) from what the run actually evaluated."""
    loop, k = run['loop'], run['applications']
    if run.get('checkpoint_sha256') is None:
        if loop['rank'] != 0 or loop['gated'] or k != 1:
            raise ValueError('a run without a checkpoint must be the untouched one-pass base (B0)')
        return 'B0', None
    training = run['training_config']
    if dict(training['loop']) != dict(loop):
        raise ValueError('run loop differs from its checkpoint')
    settings = training['settings']
    shape = (loop['rank'], loop['alpha'], loop['applications'], loop['gated'], loop['independent'])
    arms = {(16, 32., 1, False, False): 'S1', (64, 128., 1, False, False): 'S1R64',
            (16, 32., 4, True, False): 'RT4', (16, 32., 4, True, True): 'UG4', (4, 8., 4, True, True): 'UP4'}
    arm = arms.get(shape)
    if arm is None or settings.get('sample_applications') is not None or loop['region'] != 'L4':
        raise ValueError(f'unrecognized arm configuration: {loop}')
    if arm == 'RT4':
        return f'RT4-K{k}', settings['seed']
    if k != loop['applications']:
        raise ValueError(f'{arm} is reported only at its trained application count')
    return arm, settings['seed']


def cluster_keys(predictions):
    return [(p['tier'], p['group'] if p.get('group') is not None else p['id']) for p in predictions]


def group_runs(evaluations):
    """{arm: {seed: predictions in a common item order}}, after checking every run scored the same prompts."""
    reference, groups, rates = None, defaultdict(dict), {}
    for e in evaluations:
        run = e['run']
        if run.get('evaluation') != 'jevbench-public':
            raise ValueError('not a JevBench public-item evaluation')
        arm, seed = identify(run)
        preds = {p['id']: p for p in e['predictions']}
        if len(preds) != len(e['predictions']):
            raise ValueError('duplicate item IDs in one evaluation')
        if reference is None:
            reference = (run, [p['id'] for p in e['predictions']], preds)
        else:
            first, order, first_preds = reference
            if run['jevbench'] != first['jevbench']:
                raise ValueError('runs used different JevBench files or commits')
            for key in SHARED:
                if run.get(key) != first.get(key):
                    raise ValueError(f'runs differ in {key} (model, revision, token IDs or dtype)')
            if set(preds) != set(order):
                raise ValueError('runs scored different item sets')
            for uid in order:
                for key in ('prompt_sha256', 'tier', 'expected'):
                    if preds[uid][key] != first_preds[uid][key]:
                        raise ValueError(f'runs differ at item {uid} ({key}); prompt rendering changed')
        if seed in groups[arm]:
            raise ValueError(f'duplicate run for {arm}' + (f' seed {seed}' if seed is not None else ' (B0)'))
        if arm != 'B0':
            rate = run['training_config']['settings']['learning_rate']
            if rates.setdefault(arm, rate) != rate:
                raise ValueError(f'{arm}: seeds were trained at different learning rates')
        groups[arm][seed] = [preds[uid] for uid in reference[1]]
    if reference is None:
        raise ValueError('no evaluations supplied')
    for arm in groups:
        groups[arm] = dict(sorted(groups[arm].items(), key=lambda kv: (kv[0] is not None, kv[0])))
        if arm != 'B0':
            groups[arm]['_learning_rate'] = rates[arm]
    return dict(groups)


def _seeds(by_seed):
    return {s: v for s, v in by_seed.items() if s != '_learning_rate'}


def _accuracy(preds):
    out = {}
    for scope in SCOPES:
        cell = [p['correct'] for p in preds if scope in ('all', p['tier'])]
        out[scope] = float(np.mean(cell)) if cell else None
    return out


def accuracy_table(groups):
    table = {}
    for arm, by_seed in groups.items():
        seeds = _seeds(by_seed)
        per_seed = {str(s): _accuracy(p) for s, p in seeds.items()}
        values = list(per_seed.values())
        table[arm] = {'seeds': list(seeds), 'learning_rate': by_seed.get('_learning_rate'),
                      'per_seed': per_seed,
                      'mean': {s: float(np.mean([v[s] for v in values])) for s in SCOPES},
                      'seed_sd': {s: float(np.std([v[s] for v in values], ddof=1)) if len(values) > 1 else None
                                  for s in SCOPES}}
    return table


def _correct_matrix(by_seed):
    return np.array([[float(p['correct']) for p in preds] for preds in _seeds(by_seed).values()])


def _estimates(diff, tiers):
    return {scope: float(diff[tiers == scope].mean()) if scope != 'all' else float(diff.mean())
            for scope in SCOPES}


def paired(arm, reference, *, bootstrap=10000, seed=20261201):
    """Seed-pooled arm minus reference per tier, with a clustered, tier-stratified item bootstrap."""
    if bootstrap < 1:
        raise ValueError('bootstrap count must be positive')
    left, right = _correct_matrix(arm), _correct_matrix(reference)
    preds = next(iter(_seeds(arm).values()))
    tiers = np.array([p['tier'] for p in preds])
    diff = left.mean(0) - right.mean(0)
    result = {'estimate': _estimates(diff, tiers), 'ci95': {}, 'bootstrap': bootstrap, 'seed': seed,
              'unit': 'item (standard-tier paraphrase pairs kept together), stratified by tier',
              'interval_scope': 'conditional on these trained checkpoints'}
    rng = np.random.default_rng(seed)
    keys = cluster_keys(preds)
    total_sums, total_counts = np.zeros(bootstrap), np.zeros(bootstrap)
    for tier in TIERS:
        members = defaultdict(list)
        for i, key in enumerate(keys):
            if key[0] == tier:
                members[key].append(i)
        if not members:
            continue
        sums = np.array([diff[m].sum() for m in members.values()])
        counts = np.array([len(m) for m in members.values()], dtype=float)
        draws_sum, draws_count = np.zeros(bootstrap), np.zeros(bootstrap)
        for start in range(0, bootstrap, 512):
            size = min(512, bootstrap - start)
            index = rng.integers(0, len(sums), (size, len(sums)))
            draws_sum[start:start + size] = sums[index].sum(1)
            draws_count[start:start + size] = counts[index].sum(1)
        result['ci95'][tier] = [float(v) for v in np.quantile(draws_sum / draws_count, [.025, .975])]
        total_sums += draws_sum
        total_counts += draws_count
    result['ci95']['all'] = [float(v) for v in np.quantile(total_sums / total_counts, [.025, .975])]
    left_seeds, right_seeds = list(_seeds(arm)), list(_seeds(reference))
    same = set(left_seeds) == set(right_seeds) and None not in left_seeds
    result['pairing'] = 'same seed' if same else 'each seed against the reference seed mean'
    result['per_seed'], result['fixed_broken'] = {}, {}
    for row, s in zip(left, left_seeds):
        other = right[right_seeds.index(s)] if same else right.mean(0)
        result['per_seed'][str(s)] = _estimates(row - other, tiers)
        if same or len(right_seeds) == 1:
            result['fixed_broken'][str(s)] = {'fixed': int(((row == 1) & (other == 0)).sum()),
                                              'broken': int(((row == 0) & (other == 1)).sum())}
    return result


def _pct(v):
    return '' if v is None else f'{100 * v:.1f}'


def markdown(table, differences, counts):
    arms = [a for a in ORDER if a in table] + sorted(a for a in table if a not in ORDER)
    sizes = ', '.join(f'{t} {counts[t]}' for t in TIERS)
    lines = ['# JevBench public items: general decision ability after the loop retrofit', '',
             f'Secondary analysis, not one of the pre-registered claims. Accuracy in percent on '
             f'{counts["all"]} public items ({sizes}); arms with several seeds show the seed mean and the '
             'seed standard deviation.', '',
             '| Arm | Seeds | LR | Easy | Standard | Hard | All |', '|---|---:|---:|---:|---:|---:|---:|']
    for arm in arms:
        t = table[arm]
        cells = [_pct(t['mean'][s]) + (f' (SD {100 * t["seed_sd"][s]:.1f})' if t['seed_sd'][s] is not None else '')
                 for s in SCOPES]
        lr = '' if t['learning_rate'] is None else f'{t["learning_rate"]:g}'
        lines.append(f'| {arm} | {len(t["seeds"])} | {lr} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Per seed', '', '| Arm | Seed | Easy | Standard | Hard | All |', '|---|---:|---:|---:|---:|---:|']
    for arm in arms:
        for s, acc in table[arm]['per_seed'].items():
            lines.append(f'| {arm} | {"none" if s == "None" else s} | ' + ' | '.join(_pct(acc[x]) for x in SCOPES) + ' |')
    lines += ['', '## Paired differences (percentage points, seed-pooled)', '',
              'Arm minus reference; 95% percentile bootstrap over items, stratified by tier, standard-tier '
              'paraphrase pairs resampled together. Secondary and descriptive: intervals are conditional on '
              'these checkpoints and are not corrected for multiple comparisons.', '',
              '| Arm | Reference | Scope | Difference | 95% interval | Per seed |', '|---|---|---|---:|---|---|']
    for d in differences:
        for scope in SCOPES:
            low, high = d['ci95'][scope]
            seeds = ', '.join(f'{100 * v[scope]:+.1f}' for v in d['per_seed'].values())
            lines.append(f'| {d["arm"]} | {d["reference"]} | {scope} | {100 * d["estimate"][scope]:+.1f} | '
                         f'[{100 * low:+.1f}, {100 * high:+.1f}] | {seeds} |')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--evaluations', type=Path, nargs='+', required=True, help='evaluation.json files')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    groups = group_runs([json.loads(path.read_text()) for path in args.evaluations])
    if 'B0' not in groups:
        raise ValueError('the untouched base (B0) evaluation is required as the reference')
    table = accuracy_table(groups)
    differences = []
    for arm in [a for a in ORDER if a in groups and a != 'B0'] + sorted(a for a in groups if a not in ORDER):
        for ref in ('B0', 'S1'):
            if ref in groups and ref != arm:
                differences.append(dict(arm=arm, reference=ref,
                                        **paired(groups[arm], groups[ref], bootstrap=args.bootstrap)))
    base = groups['B0'][None]
    counts = {scope: sum(scope in ('all', p['tier']) for p in base) for scope in SCOPES}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'jevbench-report.json',
                {'role': ROLE, 'items': counts, 'accuracy': table, 'differences': differences,
                 'inputs': [str(path) for path in args.evaluations]})
    text = markdown(table, differences, counts)
    (args.out / 'jevbench-report.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
