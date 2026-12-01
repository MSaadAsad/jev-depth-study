"""Select learning rates for completed loop trials from trained-depth development NLL."""
import argparse
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import EXTENDED_RATES, RATES, select_rates
from jevprobe.loop_training import read_checkpoint


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path, nargs='+', help='exactly the completed trial directories of one seed and grid (12 pilot, 16 follow-up)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--followup', action='store_true',
                   help='S1 versus RG on the extended learning-rate grid instead of the R2 pilot grid')
    args = p.parse_args(argv)
    trials = []
    for path in args.runs:
        status = json.loads((path / 'status.json').read_text())
        if status['state'] != 'complete':
            raise ValueError(f'incomplete trial: {path}')
        checkpoint = read_checkpoint(path / 'checkpoint.pt')
        trial = {'config': checkpoint['config'],
                 'before': json.loads((path / 'before.json').read_text())['predictions'],
                 'after': json.loads((path / 'after.json').read_text())['predictions']}
        if 'gate' in checkpoint.get('adapter', {}):
            trial['gate'] = checkpoint['adapter']['gate'].tolist()
        trials.append(trial)
    if args.followup:
        result = select_rates(trials, bootstrap=args.bootstrap, grid=EXTENDED_RATES, loop_arm='RG')
    else:
        result = select_rates(trials, bootstrap=args.bootstrap, grid=RATES)
    arm = result['loop_arm']
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'selection.json', result)
    lines = [f'# Loop {"follow-up" if args.followup else "pilot"} development results', '',
             'Learning rates are selected using depths 1 to 3 only. No final-test file is read.', '',
             f'| Region | S1 LR | {arm} LR | Learnability gate | {arm} minus S1, depths 1..3 (pp) '
             f'| Depths 4..6 (pp) | {arm} gate mean / max abs |',
             '|---|---:|---:|---|---:|---:|---:|']
    boundary = []
    for region, row in result['regions'].items():
        def effect(key):
            e = row[key]
            return f"{e['estimate'] * 100:+.1f} [{e['ci95'][0] * 100:+.1f}, {e['ci95'][1] * 100:+.1f}]"
        gate = row.get('loop_gate')
        gate_text = f"{gate['mean_abs']:.3g} / {gate['max_abs']:.3g}" if gate else 'n/a'
        for name in ('S1', arm):
            if row['boundary_selection'][name]:
                boundary.append(f"{region} {name}: selected {row['selected_rates'][name]:g} "
                                'at the top of the grid (boundary selection).')
        lines.append(f"| {region} | {row['selected_rates']['S1']:g} | {row['selected_rates'][arm]:g} | "
                     f"{'passed' if row['learnability']['passed'] else 'not demonstrated'} | "
                     f"{effect('trained_depth_difference')} | {effect('extrapolation_difference')} | {gate_text} |")
    if boundary:
        lines += [''] + boundary
    lines += ['', 'Intervals are pointwise graph-cluster bootstrap intervals conditional on these checkpoints. '
              'Depth-specific gains do not identify a retrieval or composition mechanism. '
              'Between-seed variability and compute-matched controls remain separate comparisons.', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
