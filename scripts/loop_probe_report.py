"""Last questions for the L4 loop at this model scale, fixed before results.

--mode context: dense-distractor composition check on the context splits. The pre-specified cell is depth 4 with
24 off-path premises (an untrained depth with no endpoint cue). final-context opens the sealed context test once,
with three claims at a Bonferroni-corrected 98.33% level; dev-context replicates the primary claim at 95%. All other
depth by dose cells are secondary, with pointwise 95% intervals.
--mode ksweep: the shared loop (RT, trained at four applications) evaluated at K = 1, 2, 4, 8, 12 and 16 on the
development split, with measured time per question and peak memory. Comparisons against K=4 are secondary, 95%.
--mode calibration: NLL, calibration error and answer flips from the already-opened final-test evaluations.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import pooled_comparison, verdict

try:  # run as a script: the sibling module is on sys.path
    from loop_confirm_report import LABELS, SPEC, check_arm, interval
    from loop_control_report import load_entry, pp
except ImportError:  # imported as scripts.loop_probe_report
    from scripts.loop_confirm_report import LABELS, SPEC, check_arm, interval
    from scripts.loop_control_report import load_entry, pp

CONTEXT = {
    'final-context': {'arms': ('S1', 'RT4', 'RT8', 'UG4'), 'level': 1 - .05 / 3,
                      'claims': [('RT K=4 minus S1', 'RT4', 'S1'), ('UG4 minus S1', 'UG4', 'S1'),
                                 ('RT K=8 minus RT K=4', 'RT8', 'RT4')]},
    'dev-context': {'arms': ('S1', 'RT4'), 'level': .95, 'claims': [('RT K=4 minus S1', 'RT4', 'S1')]}}
PRIMARY = (4, 24)  # (depth, off-path premises)
CELL_DEPTHS, DOSES = (1, 2, 3, 4), (0, 4, 12, 24)
SWEEP = (1, 2, 4, 8, 12, 16)
DEPTHS = {'4-6': (4, 5, 6), '1-3': (1, 2, 3)}


def manifest_seeds(path):
    return json.loads(Path(path).read_text())


def common_checks(arm, entry, seed, split, identity, *, k=None):
    config = entry['config']
    if config['settings']['seed'] != int(seed):
        raise ValueError(f'{arm}: training seed differs from manifest seed {seed}')
    if config['loop']['region'] != 'L4' or config['settings']['learning_rate'] != 3e-4:
        raise ValueError(f'{arm}: expected region L4 at LR 3e-4')
    check_arm(arm, entry if k is None else dict(entry, k=SPEC[arm][5]))
    if k is not None and entry['k'] != k:
        raise ValueError(f'{arm}: expected evaluation at K={k}, got K={entry["k"]}')
    if entry['run'] is None or entry['run']['split'] != split:
        raise ValueError(f'{arm}: needs a {split} evaluation.json')
    if any(r['split'] != split.split('-')[0] for r in entry['predictions']):
        raise ValueError(f'{arm}: predictions must all be from the {split} split')
    # The batch plan depends on the training seed: it must agree across arms within a seed only.
    identity.setdefault(f'plan_hash (seed {seed})', set()).add(config['plan_hash'])
    identity['dev_hash'].add(config['dev_hash'])
    identity['data_sha256'].add(entry['run']['data_sha256'])


def cell(rows, depth, dose):
    return [r for r in rows if r['d'] == depth and r['off_path'] == dose]


def context(args):
    mode = CONTEXT[args.split]
    manifest = manifest_seeds(args.manifest)['seeds']
    seeds, identity, data = list(manifest), {'dev_hash': set(), 'data_sha256': set()}, []
    for seed in seeds:
        if set(manifest[seed]) != set(mode['arms']):
            raise ValueError(f'seed {seed}: manifest needs exactly {", ".join(mode["arms"])}')
        entries = {arm: load_entry(manifest[seed][arm]) for arm in mode['arms']}
        for arm, entry in entries.items():
            common_checks(arm, entry, seed, args.split, identity)
            if any('off_path' not in r or 'endpoint_cue' not in r for r in entry['predictions']):
                raise ValueError(f'{arm}: predictions lack off_path or endpoint_cue')
        if 'RT8' in entries and entries['RT4']['run']['checkpoint_sha256'] != entries['RT8']['run']['checkpoint_sha256']:
            raise ValueError(f'seed {seed}: RT K=4 and RT K=8 must evaluate the same checkpoint')
        data.append({arm: e['predictions'] for arm, e in entries.items()})
    for key, values in identity.items():
        if len(values) != 1:
            raise ValueError(f'{key} differs across entries or seeds')
    primary_rows = cell(data[0]['S1'], *PRIMARY)
    if not primary_rows or any(r['endpoint_cue']['available'] for r in primary_rows):
        raise ValueError('the pre-specified cell must exist and be free of the endpoint cue')
    level = mode['level']
    result = {'split': args.split, 'level': level, 'primary_cell': {'depth': PRIMARY[0], 'off_path': PRIMARY[1]},
              'seeds': [int(s) for s in seeds], 'claims': {}, 'cells': {}, 'accuracy': {}}
    for name, left, right in mode['claims']:
        lefts = [[r for r in d[left] if r['off_path'] == PRIMARY[1]] for d in data]
        rights = [[r for r in d[right] if r['off_path'] == PRIMARY[1]] for d in data]
        pooled = pooled_comparison(lefts, rights, (PRIMARY[0],), bootstrap=args.bootstrap)
        pooled['interval'] = interval(lefts, rights, (PRIMARY[0],), level=level, bootstrap=args.bootstrap)
        pooled.pop('ci95')
        pooled['level'] = level
        pooled['verdict'] = verdict({'ci95': pooled['interval'], 'per_seed': pooled['per_seed']})
        result['claims'][name] = pooled
        result['cells'][name] = {}
        for depth in CELL_DEPTHS:
            for dose in DOSES:
                lefts = [[r for r in d[left] if r['off_path'] == dose] for d in data]
                rights = [[r for r in d[right] if r['off_path'] == dose] for d in data]
                c = pooled_comparison(lefts, rights, (depth,), bootstrap=args.bootstrap)
                result['cells'][name][f'{depth}/{dose}'] = {'estimate': c['estimate'], 'ci95': c['ci95'],
                                                            'per_seed': c['per_seed']}
    cue = {}
    for depth in CELL_DEPTHS:
        for dose in DOSES:
            rows = cell(data[0]['S1'], depth, dose)
            cue[f'{depth}/{dose}'] = {'n': len(rows),
                                      'cue_available': float(np.mean([r['endpoint_cue']['available'] for r in rows]))}
            for arm in mode['arms']:
                result['accuracy'].setdefault(arm, {})[f'{depth}/{dose}'] = float(np.mean(
                    [np.mean([float(r['correct']) for r in cell(d[arm], depth, dose)]) for d in data]))
    result['cue'] = cue
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / f'context_{args.split}.json', result)
    pct = f'{level * 100:.4g}%'
    lines = [f'# Dense-distractor check, {args.split} split (L4, LR 3e-4)', '',
             f'Pre-specified cell: depth {PRIMARY[0]} with {PRIMARY[1]} off-path premises (untrained depth, no '
             f'endpoint cue). Claims use {pct} paired graph-cluster bootstrap intervals pooled over seeds '
             f"{', '.join(seeds)}, with the decision table. Other cells are secondary with pointwise 95% intervals.", '',
             f'| Claim (depth 4, 24 off-path) | Pooled (pp) [{pct}] | Per seed (pp) | Verdict |', '|---|---:|---|---|']
    for name, e in result['claims'].items():
        lines.append(f"| {name} | {pp(e['estimate'])} [{pp(e['interval'][0])}, {pp(e['interval'][1])}] | "
                     f"{', '.join(pp(v) for v in e['per_seed'])} | {e['verdict']} |")
    lines += ['', '## Secondary: every depth by dose cell (pooled pp, pointwise 95%)', '',
              '| Comparison | Depth | ' + ' | '.join(f'{q} off-path' for q in DOSES) + ' |',
              '|---|---:|' + '---:|' * len(DOSES)]
    for name, cells in result['cells'].items():
        for depth in CELL_DEPTHS:
            vals = [cells[f'{depth}/{q}'] for q in DOSES]
            lines.append(f'| {name} | {depth} | ' + ' | '.join(
                f"{pp(v['estimate'])} [{pp(v['ci95'][0])}, {pp(v['ci95'][1])}]" for v in vals) + ' |')
    lines += ['', '## Seed-averaged accuracy (%) and endpoint-cue availability', '',
              '| Depth | Off-path | Questions | Cue available | ' + ' | '.join(LABELS[a] for a in mode['arms']) + ' |',
              '|---:|---:|---:|---:|' + '---:|' * len(mode['arms'])]
    for depth in CELL_DEPTHS:
        for dose in DOSES:
            key = f'{depth}/{dose}'
            lines.append(f"| {depth} | {dose} | {cue[key]['n']} | {cue[key]['cue_available'] * 100:.0f}% | " +
                         ' | '.join(f"{result['accuracy'][a][key] * 100:.1f}" for a in mode['arms']) + ' |')
    lines += ['', 'Cells with the endpoint cue available are context diagnostics, not composition measurements. '
              'Depths 1 to 3 were trained depths; depth 4 was not.', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


def peak_bytes(path):
    return json.loads(Path(path).read_text()).get('resources', {}).get('cuda_peak_allocated_bytes')


def seconds_per_question(rows):
    return float(sum(r['batch_seconds'] / r['batch_size'] for r in rows) / len(rows))


def ksweep(args):
    manifest = manifest_seeds(args.manifest)
    seeds, identity, data, timing = list(manifest['seeds']), {'dev_hash': set(), 'data_sha256': set()}, [], {}
    for seed in seeds:
        paths = manifest['seeds'][seed]
        if set(paths) != {f'K{k}' for k in SWEEP}:
            raise ValueError(f'seed {seed}: manifest needs exactly ' + ', '.join(f'K{k}' for k in SWEEP))
        entries = {k: load_entry(paths[f'K{k}']) for k in SWEEP}
        checkpoints = set()
        for k, entry in entries.items():
            common_checks('RT4', entry, seed, 'dev', identity, k=k)
            if not entry['run'].get('measure') or any('batch_seconds' not in r for r in entry['predictions']):
                raise ValueError(f'K={k}: the sweep needs measured evaluations')
            checkpoints.add(entry['run']['checkpoint_sha256'])
            timing.setdefault(f'RT K={k}', []).append({'seed': int(seed),
                                                      'seconds_per_question': seconds_per_question(entry['predictions']),
                                                      'peak_bytes': peak_bytes(paths[f'K{k}'])})
        if len(checkpoints) != 1:
            raise ValueError(f'seed {seed}: every K must evaluate the same checkpoint')
        data.append({k: e['predictions'] for k, e in entries.items()})
    for arm, path in manifest.get('reference', {}).items():
        entry = load_entry(path)
        common_checks(arm, entry, entry['config']['settings']['seed'], 'dev', identity)
        if not entry['run'].get('measure'):
            raise ValueError(f'{arm}: reference timing needs a measured evaluation')
        timing[LABELS[arm]] = [{'seed': entry['config']['settings']['seed'],
                                'seconds_per_question': seconds_per_question(entry['predictions']),
                                'peak_bytes': peak_bytes(path)}]
    for key, values in identity.items():
        if len(values) != 1:
            raise ValueError(f'{key} differs across entries or seeds')
    result = {'split': 'dev', 'seeds': [int(s) for s in seeds], 'accuracy': {}, 'comparisons': {}, 'timing': timing}
    for k in SWEEP:
        result['accuracy'][f'K={k}'] = {
            **{str(d): float(np.mean([np.mean([float(r['correct']) for r in x[k] if r['d'] == d]) for x in data]))
               for d in range(1, 7)},
            **{r: float(np.mean([np.mean([float(q['correct']) for q in x[k] if q['d'] in ds]) for x in data]))
               for r, ds in DEPTHS.items()}}
    for k in SWEEP:
        if k == 4:
            continue
        result['comparisons'][f'K={k} minus K=4'] = {
            r: pooled_comparison([x[k] for x in data], [x[4] for x in data], ds, bootstrap=args.bootstrap)
            for r, ds in DEPTHS.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'ksweep_dev.json', result)
    lines = ['# Shared loop at more test-time applications (dev split, RT trained at K=4, L4, LR 3e-4)', '',
             f"Seeds: {', '.join(seeds)}. Secondary comparisons, pooled over seeds, pointwise 95% paired "
             'graph-cluster bootstrap intervals. Timing is measured on one A100 at microbatch 16 and describes this '
             'workload only.', '',
             '| K | ' + ' | '.join(f'Depth {d}' for d in range(1, 7)) + ' | Depths 1 to 3 | Depths 4 to 6 |',
             '|---:|' + '---:|' * 8]
    for k in SWEEP:
        a = result['accuracy'][f'K={k}']
        lines.append(f'| {k} | ' + ' | '.join(f'{a[str(d)] * 100:.1f}' for d in range(1, 7)) +
                     f" | {a['1-3'] * 100:.1f} | {a['4-6'] * 100:.1f} |")
    lines += ['', '| Comparison | Depths 4 to 6 (pp) [95%] | Per seed | Depths 1 to 3 (pp) [95%] |',
              '|---|---:|---|---:|']
    for name, e in result['comparisons'].items():
        hi, lo = e['4-6'], e['1-3']
        lines.append(f"| {name} | {pp(hi['estimate'])} [{pp(hi['ci95'][0])}, {pp(hi['ci95'][1])}] | "
                     f"{', '.join(pp(v) for v in hi['per_seed'])} | "
                     f"{pp(lo['estimate'])} [{pp(lo['ci95'][0])}, {pp(lo['ci95'][1])}] |")
    lines += ['', '| Configuration | Seconds per question (mean over seeds) | Peak allocated memory (GB) |',
              '|---|---:|---:|']
    for name, runs in timing.items():
        peaks = [t['peak_bytes'] for t in runs if t['peak_bytes'] is not None]
        lines.append(f"| {name} | {np.mean([t['seconds_per_question'] for t in runs]):.4f} | "
                     f"{(max(peaks) / 1e9 if peaks else float('nan')):.1f} |")
    lines.append('')
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


def expected_calibration_error(rows, bins=10):
    conf = np.array([r['confidence'] for r in rows])
    correct = np.array([float(r['correct']) for r in rows])
    edges = np.linspace(.5, 1., bins + 1)  # two options: confidence is at least one half
    total = 0.
    for i in range(bins):
        mask = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= edges[i + 1]))
        if mask.any():
            total += mask.sum() / len(rows) * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def calibration(args):
    manifest = manifest_seeds(args.manifest)['seeds']
    arms, result = ('S1', 'RT4', 'RT8', 'UG4', 'UP4'), {'split': 'final', 'arms': {}, 'flips': {}}
    for arm in arms:
        per = {}
        for region, depths in DEPTHS.items():
            stats = []
            for seed in manifest:
                rows = [r for r in load_entry(manifest[seed][arm])['predictions'] if r['d'] in depths]
                stats.append({'nll': float(np.mean([r['nll'] for r in rows])), 'ece': expected_calibration_error(rows),
                              'confident_wrong': float(np.mean([(not r['correct']) and r['confidence'] > .9
                                                                for r in rows]))})
            per[region] = {key: float(np.mean([s[key] for s in stats])) for key in stats[0]}
        result['arms'][arm] = per
    for name, left, right in (('RT K=4 versus S1', 'RT4', 'S1'), ('UG4 versus S1', 'UG4', 'S1'),
                              ('RT K=8 versus RT K=4', 'RT8', 'RT4')):
        counts = []
        for seed in manifest:
            a = {r['id']: r for r in load_entry(manifest[seed][left])['predictions'] if r['d'] >= 4}
            b = {r['id']: r for r in load_entry(manifest[seed][right])['predictions'] if r['d'] >= 4}
            counts.append({'wrong_to_right': sum(a[i]['correct'] and not b[i]['correct'] for i in a),
                           'right_to_wrong': sum(b[i]['correct'] and not a[i]['correct'] for i in a)})
        result['flips'][name] = {k: float(np.mean([c[k] for c in counts])) for k in counts[0]}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'calibration_final.json', result)
    lines = ['# Confidence and answer changes on the final test (descriptive)', '',
             'Means over seeds. ECE uses ten equal-width confidence bins from 0.5 to 1. "Confident wrong" is the '
             'share of questions answered wrongly with confidence above 0.9.', '',
             '| Arm | Depths | NLL | ECE | Confident wrong (%) |', '|---|---|---:|---:|---:|']
    for arm in arms:
        for region in DEPTHS:
            s = result['arms'][arm][region]
            lines.append(f"| {LABELS[arm]} | {region.replace('-', ' to ')} | {s['nll']:.3f} | {s['ece']:.3f} | "
                         f"{s['confident_wrong'] * 100:.1f} |")
    lines += ['', '| Change, depths 4 to 6 (900 questions per seed) | Wrong to right | Right to wrong |',
              '|---|---:|---:|']
    for name, f in result['flips'].items():
        lines.append(f"| {name} | {f['wrong_to_right']:.0f} | {f['right_to_wrong']:.0f} |")
    lines.append('')
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--mode', choices=('context', 'ksweep', 'calibration'), required=True)
    p.add_argument('--split', choices=tuple(CONTEXT), help='context mode only')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    if args.mode == 'context':
        if args.split is None:
            p.error('--split is required in context mode')
        context(args)
    elif args.mode == 'ksweep':
        ksweep(args)
    else:
        calibration(args)


if __name__ == '__main__':
    main()
