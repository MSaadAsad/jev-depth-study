"""Region alignment control: shared loop trained at K=4 on X4 (blocks 11-14) versus L4 (blocks 9-12), dev only.

X4 has the same block-type counts as L4 but straddles two hybrid units. Both comparisons (K=4 and K=8) are
secondary, pooled over seeds with the paired graph-cluster bootstrap at 95%, and use the decision table.
L4 after.json files may come from a different source tree: the source digest is recorded, not required to
match, while plan_hash, dev_hash and data identity must match.
"""
import argparse
import hashlib
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import pooled_comparison, verdict
from jevprobe.loop_training import RG_GATE_LEARNING_RATE

try:  # run as a script: the sibling module is on sys.path
    from loop_control_report import accuracy, load_entry, pp
except ImportError:  # imported as scripts.loop_region_report
    from scripts.loop_control_report import accuracy, load_entry, pp

DEPTHS = {'4-6': (4, 5, 6), '1-3': (1, 2, 3)}
ARMS = ('L4K4', 'L4K8', 'X4K4', 'X4K8')
REGION = {'L4K4': 'L4', 'L4K8': 'L4', 'X4K4': 'X4', 'X4K8': 'X4'}
LABELS = {'L4K4': 'RT4-L4 K=4', 'L4K8': 'RT4-L4 K=8', 'X4K4': 'RT4-X4 K=4', 'X4K8': 'RT4-X4 K=8'}
EVAL_K = {'L4K4': 4, 'L4K8': 8, 'X4K4': 4, 'X4K8': 8}
COMPARISONS = [('RT4-X4 K=4 minus RT4-L4 K=4', 'X4K4', 'L4K4'),
               ('RT4-X4 K=8 minus RT4-L4 K=8', 'X4K8', 'L4K8')]
CAVEATS = ('Secondary and uncorrected for multiplicity. X4 and L4 contain the same block types (three Gated '
           'DeltaNet, one full attention); X4 straddles two hybrid units. L4 checkpoints were trained by an '
           'earlier source tree. Final test not read.')


def check_arm(arm, entry):
    loop, settings = entry['config']['loop'], entry['config']['settings']
    if loop.get('region') != REGION[arm]:
        raise ValueError(f'{arm}: expected region {REGION[arm]}, got {loop.get("region")}')
    if settings.get('gate_learning_rate') != RG_GATE_LEARNING_RATE or settings.get('sample_applications') is not None:
        raise ValueError(f'{arm}: gate learning rate or sampled applications do not match the RT4 definition')
    if (loop.get('rank'), loop.get('alpha')) != (16, 32) or not loop['gated'] or loop['independent']:
        raise ValueError(f'{arm}: expected a shared gated rank-16 loop')
    if loop['applications'] != 4:
        raise ValueError(f'{arm}: expected 4 trained applications, got {loop["applications"]}')
    if entry['k'] != EVAL_K[arm]:
        raise ValueError(f'{arm}: expected evaluation at K={EVAL_K[arm]}, got K={entry["k"]}')


def load_seed(seed, paths, identity, sources):
    if set(paths) != set(ARMS):
        raise ValueError(f'seed {seed}: manifest needs exactly {", ".join(ARMS)}')
    entries = {arm: load_entry(paths[arm]) for arm in ARMS}
    hashes = set()
    for arm, entry in entries.items():
        config = entry['config']
        if config['settings']['seed'] != int(seed):
            raise ValueError(f'{arm}: training seed differs from manifest seed {seed}')
        if config['settings']['learning_rate'] != 3e-4:
            raise ValueError(f'{arm}: expected LR 3e-4')
        hashes.add(config['plan_hash'])
        identity['dev_hash'].add(config['dev_hash'])
        if entry['run'] is not None:
            identity['data_sha256'].add(entry['run']['data_sha256'])
        sources[REGION[arm]].add(config.get('provenance', {}).get('source_sha256'))
        check_arm(arm, entry)
        if any(r['split'] != 'dev' for r in entry['predictions']):
            raise ValueError(f'{arm}: only dev predictions may be used')
    if len(hashes) != 1:
        raise ValueError(f'seed {seed}: plan_hash differs across arms')
    for region in ('L4', 'X4'):  # the K=8 evaluation must come from the checkpoint behind the K=4 result
        trained = Path(paths[f'{region}K4']).with_name('checkpoint.pt').read_bytes()
        if hashlib.sha256(trained).hexdigest() != entries[f'{region}K8']['run']['checkpoint_sha256']:
            raise ValueError(f'seed {seed}: {region} K=8 must evaluate the same checkpoint that produced K=4')
    return {arm: entry['predictions'] for arm, entry in entries.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())['seeds']
    seeds = list(manifest)
    identity = {'dev_hash': set(), 'data_sha256': set()}
    sources = {'L4': set(), 'X4': set()}
    data = [load_seed(seed, manifest[seed], identity, sources) for seed in seeds]
    for key, values in identity.items():
        if len(values) > 1:
            raise ValueError(f'{key} differs across entries or seeds')
    result = {'seeds': [int(s) for s in seeds], 'label': 'secondary', 'comparisons': {}, 'accuracy': {},
              'source_sha256': {k: sorted(map(str, v)) for k, v in sources.items()}, 'caveats': CAVEATS}
    for name, left, right in COMPARISONS:
        entry = {}
        for region, depths in DEPTHS.items():
            pooled = pooled_comparison([d[left] for d in data], [d[right] for d in data], depths,
                                       bootstrap=args.bootstrap)
            if region == '4-6':
                pooled['verdict'] = verdict(pooled)
            entry[region] = pooled
        result['comparisons'][name] = entry
    for arm in ARMS:
        result['accuracy'][arm] = {seed: {r: accuracy(d[arm], depths) for r, depths in DEPTHS.items()}
                                   for seed, d in zip(seeds, data)}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'region_comparison.json', result)
    lines = ['# Region alignment control: X4 versus L4 (dev split, RT4, LR 3e-4, secondary)', '',
             f"Seeds: {', '.join(seeds)}. Pooled estimates use seed-averaged per-question correctness; "
             'intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints. '
             'Verdicts follow the pre-specified decision table on depths 4 to 6.', '',
             '| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |',
             '|---|---|---:|---|---:|---|']
    for name, entry in result['comparisons'].items():
        for region in DEPTHS:
            e = entry[region]
            per = ', '.join(pp(v) for v in e['per_seed'])
            sd = f"{e['seed_standard_deviation'] * 100:.1f}" if e['seed_standard_deviation'] is not None else 'n/a'
            lines.append(f"| {name} | {region.replace('-', ' to ')} | {pp(e['estimate'])} "
                         f"[{pp(e['ci95'][0])}, {pp(e['ci95'][1])}] | {per} | {sd} | {e.get('verdict', '')} |")
    lines += ['', '| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | Accuracy depths 4 to 6, question-weighted (%) |',
              '|---|---|---:|---:|']
    for arm in ARMS:
        for seed, acc in result['accuracy'][arm].items():
            lines.append(f"| {LABELS[arm]} | {seed} | {acc['1-3'] * 100:.1f} | {acc['4-6'] * 100:.1f} |")
    lines += ['', f"Source digests: L4 {', '.join(result['source_sha256']['L4'])}; "
                  f"X4 {', '.join(result['source_sha256']['X4'])}.", '', CAVEATS, '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
