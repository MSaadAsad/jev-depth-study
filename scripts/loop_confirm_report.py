"""Parameter-matched control (dev) and the pre-specified final-test confirmation of the loop results.

--split dev: UP4 (four rank-4 banks, same adapter parameters as one rank-16 shared adapter) against RT K=4,
UG4 and S1, from training after.json files; secondary, 95% intervals, uncorrected.
--split final: the five claims fixed before the final test was opened, from final-split evaluation.json files;
99% intervals (Bonferroni over five claims) with the same decision table.
--split final2: the seven claims F1 to F7 fixed before the second fresh final test was opened, adding the
capacity-matched one-pass arm S1R64; per-arm learning rates from the manifest ("lr"), any number of seeds,
level 1 - 0.05/7 (Bonferroni over seven claims); every entry must be a final-split evaluation.json of the
final-2 data (--expect-data-sha256).
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import pooled_comparison, verdict
from jevprobe.loop_training import RG_GATE_LEARNING_RATE

try:  # run as a script: the sibling module is on sys.path
    from loop_control_report import accuracy, load_entry, pp
except ImportError:  # imported as scripts.loop_confirm_report
    from scripts.loop_control_report import accuracy, load_entry, pp

DEPTHS = {'4-6': (4, 5, 6), '1-3': (1, 2, 3)}
# arm: (trained applications, independent, gated, rank, alpha, evaluated K)
SPEC = {'S1': (1, False, False, 16, 32, 1), 'RT4': (4, False, True, 16, 32, 4), 'RT8': (4, False, True, 16, 32, 8),
        'UG4': (4, True, True, 16, 32, 4), 'UP4': (4, True, True, 4, 8, 4), 'S1R64': (1, False, False, 64, 128, 1)}
LABELS = {'S1': 'S1', 'RT4': 'RT K=4', 'RT8': 'RT K=8', 'UG4': 'UG4', 'UP4': 'UP4', 'S1R64': 'S1R64'}
ONE_PASS = ('S1', 'S1R64')  # no gate, so no gate learning rate
MODES = {
    'dev': {'arms': ('S1', 'RT4', 'UG4', 'UP4'), 'level': .95,
            'comparisons': [('UP4 minus RT K=4', 'UP4', 'RT4'), ('UG4 minus UP4', 'UG4', 'UP4'),
                            ('UP4 minus S1', 'UP4', 'S1')],
            'note': 'Development split. Secondary comparisons, 95% intervals, uncorrected for multiplicity.'},
    'final': {'arms': ('S1', 'RT4', 'RT8', 'UG4', 'UP4'), 'level': .99,
              'comparisons': [('RT K=4 minus S1', 'RT4', 'S1'), ('UG4 minus S1', 'UG4', 'S1'),
                              ('UG4 minus RT K=4', 'UG4', 'RT4'), ('RT K=8 minus RT K=4', 'RT8', 'RT4'),
                              ('UP4 minus RT K=4', 'UP4', 'RT4')],
              'note': 'Fresh final test, opened once after these five claims were fixed. 99% intervals '
                      '(Bonferroni over five claims); verdicts use the same decision table on depths 4 to 6.'},
    'final2': {'arms': ('S1', 'S1R64', 'RT4', 'RT8', 'UG4', 'UP4'), 'level': 1 - .05 / 7,
               'comparisons': [('RT K=4 minus S1', 'RT4', 'S1'), ('UG4 minus S1', 'UG4', 'S1'),
                               ('UG4 minus RT K=4', 'UG4', 'RT4'), ('RT K=8 minus RT K=4', 'RT8', 'RT4'),
                               ('UP4 minus RT K=4', 'UP4', 'RT4'), ('UG4 minus S1R64', 'UG4', 'S1R64'),
                               ('RT K=8 minus S1R64', 'RT8', 'S1R64')],
               'claims': ('F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7'),
               'note': 'Second fresh final test (held-out vocabulary, new graphs), opened once after claims F1 '
                       'to F7 were fixed. Intervals at level 1 - 0.05/7 (Bonferroni over seven claims); '
                       'verdicts use the same decision table on depths 4 to 6.'}}


def interval(left_by_seed, right_by_seed, depths, *, level, bootstrap, seed=20261019):
    """Seed-averaged paired graph-cluster bootstrap interval at `level`; equals pooled_comparison's ci95 at .95."""
    def averaged(by_seed):
        rows = deepcopy(by_seed[0])
        maps = [{r['id']: r for r in preds} for preds in by_seed]
        for row in rows:
            row['correct'] = float(np.mean([float(m[row['id']]['correct']) for m in maps]))
        return rows
    left, right = averaged(left_by_seed), averaged(right_by_seed)
    b = {r['id']: r for r in right}
    cells = defaultdict(lambda: defaultdict(list))
    for row in left:
        if row['d'] in depths:
            cells[row['d']][row['graph_id']].append(float(row['correct']) - float(b[row['id']]['correct']))
    rng, draws = np.random.default_rng(seed), np.zeros(bootstrap)
    for depth in sorted(cells):
        groups = list(cells[depth].values())
        sums = np.array([sum(g) for g in groups], dtype=float)
        counts = np.array([len(g) for g in groups], dtype=float)
        for start in range(0, bootstrap, 512):
            size = min(512, bootstrap - start)
            indices = rng.integers(0, len(groups), (size, len(groups)))
            draws[start:start + size] += sums[indices].sum(1) / counts[indices].sum(1) / len(depths)
    tail = (1 - level) / 2
    return [float(v) for v in np.quantile(draws, [tail, 1 - tail])]


def check_arm(arm, entry):
    loop, settings = entry['config']['loop'], entry['config']['settings']
    apps, independent, gated, rank, alpha, k = SPEC[arm]
    gate_lr = settings.get('gate_learning_rate')
    if (gate_lr is not None) if arm in ONE_PASS else (gate_lr != RG_GATE_LEARNING_RATE):
        raise ValueError(f'{arm}: gate learning rate {gate_lr} does not match the arm definition')
    if settings.get('sample_applications') is not None:
        raise ValueError(f'{arm}: sampled applications are not part of this arm')
    if (loop['applications'], bool(loop['independent']), bool(loop['gated']), loop['rank'], loop['alpha']) != \
            (apps, independent, gated, rank, alpha):
        raise ValueError(f'{arm}: configuration does not match the arm definition')
    if entry['k'] != k:
        raise ValueError(f'{arm}: expected evaluation at K={k}, got K={entry["k"]}')


def learning_rates(manifest, arms):
    """final2: one LR per trained arm; RT K=8 evaluates the RT K=4 checkpoint, so it shares RT4's LR."""
    rates = dict(manifest.get('lr') or {})
    trained = [arm for arm in arms if arm != 'RT8']
    if set(rates) - {'RT8'} != set(trained):
        raise ValueError(f'manifest needs learning-rate entries for exactly {", ".join(trained)}')
    if rates.setdefault('RT8', rates['RT4']) != rates['RT4']:
        raise ValueError('RT8 evaluates the RT4 checkpoint and must share its learning rate')
    return {arm: rates[arm] for arm in arms}


def load_seed(seed, paths, split, arms, identity, rates=None):
    if set(paths) != set(arms):
        raise ValueError(f'seed {seed}: manifest needs exactly {", ".join(arms)}')
    entries = {arm: load_entry(paths[arm]) for arm in arms}
    hashes = set()
    role = 'final' if split == 'final2' else split
    for arm, entry in entries.items():
        config = entry['config']
        if config['settings']['seed'] != int(seed):
            raise ValueError(f'{arm}: training seed differs from manifest seed {seed}')
        if rates is None:
            if config['loop']['region'] != 'L4' or config['settings']['learning_rate'] != 3e-4:
                raise ValueError(f'{arm}: expected region L4 at LR 3e-4')
        elif config['loop']['region'] != 'L4':
            raise ValueError(f'{arm}: expected region L4')
        elif config['settings']['learning_rate'] != rates[arm]:
            raise ValueError(f"{arm}: learning rate {config['settings']['learning_rate']:g} differs from the "
                             f'manifest LR {rates[arm]:g}')
        check_arm(arm, entry)
        hashes.add(config['plan_hash'])
        identity['dev_hash'].add(config['dev_hash'])
        if split == 'final':
            if entry['run'] is None or entry['run']['split'] != 'final':
                raise ValueError(f'{arm}: final mode needs a final-split evaluation.json')
            identity['data_sha256'].add(entry['run']['data_sha256'])
        elif split == 'final2':
            if entry['run'] is None or entry['run']['split'] != 'final':
                raise ValueError(f'{arm}: final2 mode needs final-split evaluation.json files')
            identity['data_sha256'].add(entry['run']['data_sha256'])
            identity['evaluation_manifest'].add(entry['run']['provenance']['dataset_manifest_sha256'])
        elif entry['run'] is not None:
            raise ValueError(f'{arm}: dev mode uses training after.json files')
        if any(r['split'] != role for r in entry['predictions']):
            raise ValueError(f'{arm}: predictions must all be from the {role} split')
    if len(hashes) != 1:
        raise ValueError(f'seed {seed}: plan_hash differs across arms')
    if split in ('final', 'final2') and \
            entries['RT4']['run']['checkpoint_sha256'] != entries['RT8']['run']['checkpoint_sha256']:
        raise ValueError(f'seed {seed}: RT K=4 and RT K=8 must evaluate the same checkpoint')
    return {arm: entry['predictions'] for arm, entry in entries.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--split', choices=tuple(MODES), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--expect-data-sha256', help='final2 (required): sha256 of the final-2 final.jsonl')
    args = p.parse_args(argv)
    if (args.split == 'final2') != (args.expect_data_sha256 is not None):
        p.error('--expect-data-sha256 is required with --split final2 and applies only to it')
    mode = MODES[args.split]
    loaded = json.loads(args.manifest.read_text())
    manifest = loaded['seeds']
    seeds = list(manifest)
    identity = {'dev_hash': set(), 'data_sha256': set()}
    rates = None
    if args.split == 'final2':
        if not seeds:
            raise ValueError('manifest lists no seeds')
        rates = learning_rates(loaded, mode['arms'])
        identity['evaluation_manifest'] = set()
    data = [load_seed(seed, manifest[seed], args.split, mode['arms'], identity, rates) for seed in seeds]
    if args.split == 'final2':
        if identity['data_sha256'] != {args.expect_data_sha256}:
            raise ValueError(f"data_sha256 {sorted(identity['data_sha256'])} differs from the expected final-2 "
                             f'data {args.expect_data_sha256}')
        if len(identity.pop('evaluation_manifest')) != 1:
            raise ValueError('final2 evaluations come from different preparations (dataset manifests)')
    for key, values in identity.items():
        if len(values) > 1:
            raise ValueError(f'{key} differs across entries or seeds')
    level = mode['level']
    result = {'split': args.split, 'level': level, 'seeds': [int(s) for s in seeds], 'comparisons': {},
              'accuracy': {}, 'note': mode['note']}
    if args.split == 'final2':
        result.update(data_sha256=args.expect_data_sha256, learning_rates=rates)
    for name, left, right in mode['comparisons']:
        entry = {}
        for region, depths in DEPTHS.items():
            lefts, rights = [d[left] for d in data], [d[right] for d in data]
            pooled = pooled_comparison(lefts, rights, depths, bootstrap=args.bootstrap)
            pooled['interval'] = interval(lefts, rights, depths, level=level, bootstrap=args.bootstrap)
            pooled.pop('ci95')  # only the pre-specified-level interval is reported
            pooled['level'] = level
            if region == '4-6':
                pooled['verdict'] = verdict({'ci95': pooled['interval'], 'per_seed': pooled['per_seed']})
            entry[region] = pooled
        if 'claims' in mode:
            entry['claim'] = mode['claims'][len(result['comparisons'])]
        result['comparisons'][name] = entry
    for arm in mode['arms']:
        result['accuracy'][arm] = {seed: {r: accuracy(d[arm], depths) for r, depths in DEPTHS.items()}
                                   for seed, d in zip(seeds, data)}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / f'confirm_{args.split}.json', result)
    pct = f'{level * 100:g}%'
    setting = 'L4, LR 3e-4' if rates is None else 'L4, per-arm LR from the manifest'
    lines = [f'# Loop results, {args.split} split ({setting})', '', mode['note'], '',
             f"Seeds: {', '.join(seeds)}. Pooled estimates use seed-averaged per-question correctness; intervals "
             f'are {pct} paired graph-cluster bootstrap intervals conditional on these checkpoints.', '']
    if rates is not None:
        lines += [f'Final-2 data sha256: {args.expect_data_sha256}.', '', '| Arm | LR | Gate LR |', '|---|---:|---:|']
        lines += [f"| {LABELS[arm]} | {rates[arm]:g} | {'none' if arm in ONE_PASS else f'{RG_GATE_LEARNING_RATE:g}'} |"
                  for arm in mode['arms']]
        lines.append('')
    lines += [f'| Comparison | Depths | Pooled (pp) [{pct}] | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |',
             '|---|---|---:|---|---:|---|']
    for name, entry in result['comparisons'].items():
        for region in DEPTHS:
            e = entry[region]
            per = ', '.join(pp(v) for v in e['per_seed'])
            sd = f"{e['seed_standard_deviation'] * 100:.1f}" if e['seed_standard_deviation'] is not None else 'n/a'
            label = f"{entry['claim']} {name}" if 'claim' in entry else name
            lines.append(f"| {label} | {region.replace('-', ' to ')} | {pp(e['estimate'])} "
                         f"[{pp(e['interval'][0])}, {pp(e['interval'][1])}] | {per} | {sd} | {e.get('verdict', '')} |")
    lines += ['', '| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | '
              'Accuracy depths 4 to 6, question-weighted (%) |', '|---|---|---:|---:|']
    for arm in mode['arms']:
        for seed, acc in result['accuracy'][arm].items():
            lines.append(f"| {LABELS[arm]} | {seed} | {acc['1-3'] * 100:.1f} | {acc['4-6'] * 100:.1f} |")
    lines += ['', 'UP4 has four rank-4 adapter banks, the same adapter parameter count as the rank-16 shared '
              'adapter of RT; UG4 has four rank-16 banks. RT, UG4 and UP4 are trained and evaluated at four '
              'applications (RT also at eight).', '']
    if rates is not None:
        lines[-1:] = ['', 'S1R64 is a one-pass rank-64 adapter (alpha 128) with the same LoRA parameter count as the '
                      'four rank-16 banks of UG4 (UG4 also has a per-channel gate). S1 and S1R64 have no gate.', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
