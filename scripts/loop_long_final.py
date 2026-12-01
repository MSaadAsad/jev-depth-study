"""Pre-registered claims on the sealed final-long split (48-entity chains), fixed after the dev-long results.

L1: RT K=8 minus S1 on depths 4 to 6.  L2: RT K=8 minus S1 on depths 7 to 12.
Pooled over seeds (seed-averaged correctness, paired graph-cluster bootstrap), intervals at 97.5%
(Bonferroni over two), verdicts from the same decision table.

Manifest: {"seeds": {"20261019": {"S1": path, "RT8": path}, ...}}
"""
import argparse
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import pooled_comparison, verdict

try:  # run as a script: sibling modules are on sys.path
    from loop_confirm_report import interval
    from loop_long_report import cohort, load_eval
except ImportError:  # imported as scripts.loop_long_final
    from scripts.loop_confirm_report import interval
    from scripts.loop_long_report import cohort, load_eval

CLAIMS = {'L1 RT K=8 minus S1, depths 4 to 6': (4, 5, 6), 'L2 RT K=8 minus S1, depths 7 to 12': tuple(range(7, 13))}
LEVEL = 1 - .05 / 2


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    seeds = json.loads(args.manifest.read_text())['seeds']
    left, right, datas, cohorts = [], [], set(), set()
    for seed, paths in seeds.items():
        if set(paths) != {'S1', 'RT8'}:
            raise ValueError(f'seed {seed}: manifest needs exactly S1 and RT8')
        s1 = load_eval(paths['S1'], 'S1', 1, seed, 'final-long', 'final')
        rt = load_eval(paths['RT8'], 'RT4', 8, seed, 'final-long', 'final')
        for e in (s1, rt):
            datas.add(e['run']['data_sha256'])
            cohorts.add(json.dumps(sorted(cohort(e['rows']).items())))
        if s1['run']['training_config']['plan_hash'] != rt['run']['training_config']['plan_hash']:
            raise ValueError(f'seed {seed}: plan_hash differs between arms')
        left.append(rt['rows']); right.append(s1['rows'])
    if len(datas) != 1 or len(cohorts) != 1:
        raise ValueError('all evaluations must use the same final-long data and questions')
    result = {'split': 'final-long', 'level': LEVEL, 'seeds': [int(s) for s in seeds], 'claims': {}}
    lines = ['# Longer chains, final-long split: pre-registered claims', '',
             f'Seeds: {", ".join(seeds)}. Pooled over seed-averaged correctness; intervals are '
             f'{LEVEL * 100:g}% paired graph-cluster bootstrap intervals (Bonferroni over two claims).', '',
             f'| Claim | Pooled (pp) [{LEVEL * 100:g}%] | Per seed (pp) | Verdict |', '|---|---:|---|---|']
    for name, depths in CLAIMS.items():
        pooled = pooled_comparison(left, right, depths, bootstrap=args.bootstrap)
        pooled['interval'] = interval(left, right, depths, level=LEVEL, bootstrap=args.bootstrap)
        pooled.pop('ci95')
        pooled['verdict'] = verdict({'ci95': pooled['interval'], 'per_seed': pooled['per_seed']})
        result['claims'][name] = pooled
        per = ', '.join(f'{v * 100:+.1f}' for v in pooled['per_seed'])
        lines.append(f"| {name} | {pooled['estimate'] * 100:+.1f} [{pooled['interval'][0] * 100:+.1f}, "
                     f"{pooled['interval'][1] * 100:+.1f}] | {per} | {pooled['verdict']} |")
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'long_final.json', result)
    (args.out / 'REPORT.md').write_text('\n'.join(lines + ['']))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
