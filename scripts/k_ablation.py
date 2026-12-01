"""Compare K=1 and K=4 evaluations of one loop checkpoint against its K=2 evaluation on dev."""
import argparse
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import paired_difference

TRAINED, EXTRAPOLATION = (1, 2, 3), (4, 5, 6)


def accuracy(rows, depths):
    chosen = [float(r['correct']) for r in rows if r['d'] in depths]
    return sum(chosen) / len(chosen)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evaluations', type=Path, nargs='+', help='evaluation.json files, exactly one with K=2')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    runs = {}
    for path in args.evaluations:
        data = json.loads(path.read_text())
        k = data['run']['applications']
        if k in runs:
            raise ValueError(f'duplicate K={k} evaluation: {path}')
        runs[k] = data
    if 2 not in runs:
        raise ValueError('exactly one K=2 evaluation is required')
    if len(runs) < 2:
        raise ValueError('at least one evaluation with K other than 2 is required')
    ignored = ('applications', 'measure')
    reference = runs[2]['run']
    for k, d in runs.items():
        for key in sorted((set(reference) | set(d['run'])) - set(ignored)):
            if d['run'].get(key) != reference.get(key):
                raise ValueError(f'evaluations differ in run key {key!r} (only applications and measure may differ)')
    if reference.get('checkpoint_sha256') is None:
        raise ValueError('K ablation requires a saved checkpoint (checkpoint_sha256 is missing)')
    if runs[2]['run']['split'] != 'dev':
        raise ValueError(f"K ablation uses the dev split, got {runs[2]['run']['split']!r}")
    base = runs[2]['predictions']
    result = {}
    for k in sorted(runs):
        if k == 2:
            continue
        preds = runs[k]['predictions']
        result[str(k)] = {
            'trained': paired_difference(preds, base, TRAINED, bootstrap=args.bootstrap),
            'extrapolation': paired_difference(preds, base, EXTRAPOLATION, bootstrap=args.bootstrap),
            'accuracy': {'trained': accuracy(preds, TRAINED), 'extrapolation': accuracy(preds, EXTRAPOLATION)}}
    identity = {'checkpoint_sha256': reference['checkpoint_sha256']}
    training = reference.get('training_config')
    if training:
        identity['training_config'] = {'loop': training['loop'], 'settings': training['settings']}
    result['2'] = {'accuracy': {'trained': accuracy(base, TRAINED), 'extrapolation': accuracy(base, EXTRAPOLATION)}}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'k_ablation.json', {**result, 'checkpoint': identity})

    def effect(e):
        return f"{e['estimate'] * 100:+.1f} [{e['ci95'][0] * 100:+.1f}, {e['ci95'][1] * 100:+.1f}]"
    lines = ['# Loop application-count ablation (dev split)', '',
             'Each row evaluates the same checkpoint with K applications of the looped region.', '',
             f"Checkpoint sha256: {identity['checkpoint_sha256']}", '']
    if 'training_config' in identity:
        loop, st = identity['training_config']['loop'], identity['training_config']['settings']
        lines += [f"Training: region {loop['region']}, applications {loop['applications']}, "
                  f"learning_rate {st['learning_rate']:g}, gate_learning_rate {st.get('gate_learning_rate')}.", '']
    lines += [
             '| K | Accuracy depths 1..3 (%) | Accuracy depths 4..6 (%) '
             '| K minus K=2, depths 1..3 (pp) | K minus K=2, depths 4..6 (pp) |',
             '|---:|---:|---:|---:|---:|']
    for k in sorted(runs):
        row = result[str(k)]
        acc = row['accuracy']
        diffs = ('0.0 (reference)', '0.0 (reference)') if k == 2 else (effect(row['trained']), effect(row['extrapolation']))
        lines.append(f"| {k} | {acc['trained'] * 100:.1f} | {acc['extrapolation'] * 100:.1f} | {diffs[0]} | {diffs[1]} |")
    lines += ['', 'Intervals are pointwise graph-cluster bootstrap intervals conditional on this checkpoint. '
              'Changing K alters the computation applied at test time and does not identify a mechanism.', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
