"""Pass-convergence report for one loop checkpoint evaluated on dev at several K (no GPU needed).

Input: evaluation.json files written by scripts/evaluate_loop.py for the same checkpoint,
typically K = 1..8 plus 12 and 16. Output: accuracy by depth by K and, per depth, the
distribution of the first evaluated K from which a question is correct at every larger
evaluated K ("becomes and stays correct").
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json

# Run keys that may differ between evaluations of the same checkpoint at different K.
VARYING = ('applications', 'measure')


def identity(run):
    """The run record minus K, timing, and the evaluate_loop.py hash (that script changed to allow more K)."""
    out = {k: v for k, v in run.items() if k not in VARYING}
    if 'provenance' in out:
        prov = dict(out['provenance'])
        if 'scripts_sha256' in prov:
            prov['scripts_sha256'] = {k: v for k, v in prov['scripts_sha256'].items() if k != 'evaluate_loop.py'}
        out['provenance'] = prov
    return out


def load(paths):
    runs = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        k = data['run']['applications']
        if not isinstance(k, int) or not 1 <= k <= 16:
            raise ValueError(f'{path}: K must be an integer from 1 to 16')
        if k in runs:
            raise ValueError(f'duplicate K={k} evaluation: {path}')
        runs[k] = data
    if len(runs) < 2:
        raise ValueError('need evaluations at two or more K values')
    reference = identity(runs[min(runs)]['run'])
    for k, data in runs.items():
        mine = identity(data['run'])
        for key in sorted(set(reference) | set(mine)):
            if mine.get(key) != reference.get(key):
                raise ValueError(f'K={k} differs from K={min(runs)} in run key {key!r}')
    if reference.get('split') != 'dev':
        raise ValueError('the pass report reads dev evaluations only')
    if not reference.get('checkpoint_sha256'):
        raise ValueError('evaluations must come from a saved checkpoint')
    ids = {k: sorted(p['id'] for p in data['predictions']) for k, data in runs.items()}
    if any(v != ids[min(runs)] for v in ids.values()):
        raise ValueError('evaluations cover different questions')
    return runs


def analyse(runs):
    ks = sorted(runs)
    by_id = {k: {p['id']: p for p in runs[k]['predictions']} for k in ks}
    first = by_id[ks[0]]
    depths = sorted({p['d'] for p in first.values()})
    accuracy, stable = {}, {}
    for d in depths:
        ids = sorted(i for i, p in first.items() if p['d'] == d)
        accuracy[str(d)] = {str(k): sum(bool(by_id[k][i]['correct']) for i in ids) / len(ids) for k in ks}
        counts = Counter()
        for i in ids:
            path = [bool(by_id[k][i]['correct']) for k in ks]
            onset = 'never'
            for j in range(len(ks)):
                if all(path[j:]):
                    onset = str(ks[j])
                    break
            counts[onset] += 1
        stable[str(d)] = dict(sorted(counts.items(), key=lambda kv: (kv[0] == 'never', int(kv[0]) if kv[0] != 'never' else 0)))
    for label, group in (('trained', (1, 2, 3)), ('extrapolation', (4, 5, 6))):
        cells = [accuracy[str(d)] for d in group if str(d) in accuracy]
        if cells:
            accuracy[label] = {str(k): sum(c[str(k)] for c in cells) / len(cells) for k in ks}
    return {'ks': ks, 'accuracy': accuracy, 'first_stable_k': stable,
            'n_by_depth': {str(d): sum(p['d'] == d for p in first.values()) for d in depths}}


def markdown(result, run):
    ks = result['ks']
    lines = ['# Pass-convergence report (dev split)', '',
             f"Checkpoint sha256: {run['checkpoint_sha256']}", '',
             'Accuracy (%) of one checkpoint evaluated with K applications of the looped region. '
             'Each column is a separate evaluation of the same dev questions.', '',
             '| Depth | n | ' + ' | '.join(f'K={k}' for k in ks) + ' |',
             '|---|---:|' + '---:|' * len(ks)]
    for d, row in result['accuracy'].items():
        n = result['n_by_depth'].get(d, '')
        lines.append(f'| {d} | {n} | ' + ' | '.join(f'{row[str(k)] * 100:.1f}' for k in ks) + ' |')
    lines += ['', '## First K at which a question becomes and stays correct', '',
              'For each question, the smallest evaluated K such that it is correct at that K and at every '
              'larger evaluated K. "never" means it is wrong at the largest evaluated K. Only the listed K '
              'values were evaluated, so gaps (for example 9 to 11) are not observed.', '',
              '| Depth | ' + ' | '.join(f'first K={k}' for k in ks) + ' | never |',
              '|---|' + '---:|' * (len(ks) + 1)]
    for d, counts in result['first_stable_k'].items():
        n = sum(counts.values())
        cells = [counts.get(str(k), 0) for k in ks] + [counts.get('never', 0)]
        lines.append(f'| {d} | ' + ' | '.join(f'{c} ({c / n * 100:.0f}%)' for c in cells) + ' |')
    lines += ['', 'Changing K changes the test-time computation; this table describes when answers settle, '
              'not which mechanism produces them.', '']
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evaluations', nargs='+', type=Path, help='evaluation.json files of one checkpoint')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    runs = load(args.evaluations)
    result = analyse(runs)
    run = runs[min(runs)]['run']
    result['checkpoint_sha256'] = run['checkpoint_sha256']
    result['inputs'] = {str(k): str(path) for k, path in zip(sorted(runs), sorted(
        args.evaluations, key=lambda q: json.loads(Path(q).read_text())['run']['applications']))}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'pass_report.json', result)
    (args.out / 'REPORT.md').write_text(markdown(result, run))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
