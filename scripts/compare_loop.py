"""Report paired R2/S1 evaluations, with trained depths beside held-out depths."""
import argparse
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import compare_seeds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--r2', nargs='+', required=True, type=Path, help='R2 evaluation.json files, one per seed')
    p.add_argument('--s1', nargs='+', required=True, type=Path, help='matching S1 evaluation.json files, in the same seed order')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--plot', action='store_true', help='also save the primary/companion figure (requires matplotlib)')
    args = p.parse_args(argv)
    if len(args.r2) != len(args.s1):
        p.error('supply the same number of paired seed files')
    pairs = [(json.loads(a.read_text()), json.loads(b.read_text())) for a, b in zip(args.r2, args.s1)]
    result = compare_seeds(pairs, bootstrap=args.bootstrap)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'comparison.json', result)
    lines = [f"# {result['region']} paired loop comparison", '',
             f"Split: {result['split']}. Training seeds: {', '.join(map(str, result['seeds']))}.", '',
             '| Comparison | R2 minus S1 (pp) | Conditional 95% interval | Between-seed SD (pp) |',
             '|---|---:|---:|---:|']
    for label, key in [('Held-out depths 4..6', 'primary'), ('Trained depths 1..3', 'companion'), ('One hop', 'one_hop')]:
        row = result[key]
        sd = 'not estimable from one seed' if row['seed_standard_deviation'] is None else f"{100 * row['seed_standard_deviation']:.2f}"
        lines.append(f"| {label} | {100 * row['estimate']:+.2f} | "
                     f"[{100 * row['ci95'][0]:+.2f}, {100 * row['ci95'][1]:+.2f}] | {sd} |")
    lines += ['', result['uncertainty'] + '.', '',
              'These behavioral comparisons do not isolate retrieval from composition. A single seed is preliminary.', '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        keys = ('companion', 'primary')
        points = [result[k]['estimate'] * 100 for k in keys]
        lo = [max(0., (result[k]['estimate'] - result[k]['ci95'][0]) * 100) for k in keys]
        hi = [max(0., (result[k]['ci95'][1] - result[k]['estimate']) * 100) for k in keys]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(range(2), points, yerr=[lo, hi], fmt='o', color='#0000ee', capsize=5)
        ax.set(xticks=range(2), xticklabels=['Trained depths 1..3', 'Held-out depths 4..6'],
               ylabel='R2 minus S1 accuracy (percentage points)', title=f"{result['region']}: paired depth comparison")
        ax.axhline(0, color='gray', linewidth=.8)
        fig.tight_layout(); fig.savefig(args.out / 'depth-comparison.png', dpi=180); plt.close(fig)
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
