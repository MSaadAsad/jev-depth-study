"""Seed replication of the RG-L4 K=4 lead: pre-specified comparisons across training seeds (dev only).

For each seed: RG K=4 minus RG K=2, RG K=4 minus S1, RG K=2 minus S1, on depths 4..6 and 1..3.
Each comparison is reported per seed and on seed-averaged per-question correctness with the
paired graph-cluster bootstrap, plus the seed standard deviation of the per-seed estimates.
"""
import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import paired_difference

DEPTHS = {'extrapolation': (4, 5, 6), 'trained': (1, 2, 3)}
COMPARISONS = [('RG K=4 minus RG K=2', 'RG4', 'RG2'), ('RG K=4 minus S1', 'RG4', 'S1'),
               ('RG K=2 minus S1', 'RG2', 'S1')]


def load_seed(spec):
    """spec = 'SEED:S1_AFTER_JSON:RG_K2_EVAL:RG_K4_EVAL'."""
    seed, s1, rg2, rg4 = spec.split(':')
    out = {'seed': int(seed)}
    out['S1'] = json.loads(Path(s1).read_text())['predictions']
    for key, path, k in (('RG2', rg2, 2), ('RG4', rg4, 4)):
        data = json.loads(Path(path).read_text())
        run = data['run']
        settings = run['training_config']['settings']
        if run['applications'] != k or settings['seed'] != int(seed) or run['split'] != 'dev':
            raise ValueError(f'{path}: expected K={k}, seed {seed}, dev split')
        if run['training_config']['loop']['region'] != 'L4' or settings['learning_rate'] != 3e-4:
            raise ValueError(f'{path}: expected L4 at LR 3e-4')
        out[key] = data['predictions']
    if f'seed{seed}' not in s1 or 'S1-L4-lr0.0003' not in s1:
        raise ValueError(f'{s1}: expected the S1-L4 LR 3e-4 run of seed {seed}')
    return out


def averaged(seeds, key):
    rows = deepcopy(seeds[0][key])
    by_seed = [{r['id']: r for r in s[key]} for s in seeds]
    for row in rows:
        row['correct'] = float(np.mean([float(m[row['id']]['correct']) for m in by_seed]))
    return rows


def accuracy(rows, depths):
    return float(np.mean([float(r['correct']) for r in rows if r['d'] in depths]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('seeds', nargs='+', help='SEED:S1_AFTER_JSON:RG_K2_EVAL:RG_K4_EVAL')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    seeds = [load_seed(s) for s in args.seeds]
    if len({s['seed'] for s in seeds}) != len(seeds):
        raise ValueError('duplicate seed')
    result = {'seeds': [s['seed'] for s in seeds], 'comparisons': {}, 'accuracy': {}}
    for name, left, right in COMPARISONS:
        entry = {}
        for region, depths in DEPTHS.items():
            per_seed = [paired_difference(s[left], s[right], depths, bootstrap=1)['estimate'] for s in seeds]
            pooled = paired_difference(averaged(seeds, left), averaged(seeds, right), depths, bootstrap=args.bootstrap)
            pooled.update(per_seed=dict(zip(map(str, result['seeds']), per_seed)),
                          seed_standard_deviation=float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else None)
            entry[region] = pooled
        result['comparisons'][name] = entry
    for key in ('S1', 'RG2', 'RG4'):
        result['accuracy'][key] = {str(s['seed']): {r: accuracy(s[key], d) for r, d in DEPTHS.items()} for s in seeds}
    lead = result['comparisons']['RG K=4 minus RG K=2']['extrapolation']
    result['lead_replicated'] = bool(all(v > 0 for v in lead['per_seed'].values()) and lead['ci95'][0] > 0)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'seed_replication.json', result)

    def pp(v):
        return f'{v * 100:+.1f}'
    lines = ['# RG-L4 seed replication (dev split, LR 3e-4)', '',
             f"Seeds: {', '.join(map(str, result['seeds']))}. Pooled estimates use seed-averaged per-question "
             'correctness; intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints.', '',
             '| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) |', '|---|---|---:|---|---:|']
    for name, entry in result['comparisons'].items():
        for region, label in (('extrapolation', '4..6'), ('trained', '1..3')):
            e = entry[region]
            per = ', '.join(pp(v) for v in e['per_seed'].values())
            sd = f"{e['seed_standard_deviation'] * 100:.1f}" if e['seed_standard_deviation'] is not None else 'n/a'
            lines.append(f"| {name} | {label} | {pp(e['estimate'])} [{pp(e['ci95'][0])}, {pp(e['ci95'][1])}] | {per} | {sd} |")
    lines += ['', '| Arm | Seed | Accuracy depths 1..3 (%) | Accuracy depths 4..6 (%) |', '|---|---|---:|---:|']
    for key, label in (('S1', 'S1'), ('RG2', 'RG K=2'), ('RG4', 'RG K=4')):
        for seed, acc in result['accuracy'][key].items():
            lines.append(f"| {label} | {seed} | {acc['trained'] * 100:.1f} | {acc['extrapolation'] * 100:.1f} |")
    lines += ['', f"Pre-specified rule (K=4 minus K=2 on depths 4..6 positive in every seed and pooled interval above zero): "
              f"{'met' if result['lead_replicated'] else 'not met'}.",
              'Secondary and uncorrected for multiple comparisons. Final test not read.', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
