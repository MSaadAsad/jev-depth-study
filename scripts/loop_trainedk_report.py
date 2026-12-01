"""Trained-depth control: shared loop trained at four applications (RT4) against UG4, RG and S1 (dev only).

Comparisons are fixed before results: RT K=4 minus UG4 (primary), RT K=4 minus RG K=4, RT K=8 minus RT K=4,
RT K=4 minus S1. Each is pooled over seeds with the paired graph-cluster bootstrap and the decision table.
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
except ImportError:  # imported as scripts.loop_trainedk_report
    from scripts.loop_control_report import accuracy, load_entry, pp

DEPTHS = {'4-6': (4, 5, 6), '1-3': (1, 2, 3)}
ARMS = ('S1', 'RG4', 'UG4', 'RT4', 'RT8')
LABELS = {'S1': 'S1', 'RG4': 'RG K=4', 'UG4': 'UG4', 'RT4': 'RT K=4', 'RT8': 'RT K=8'}
EVAL_K = {'S1': 1, 'RG4': 4, 'UG4': 4, 'RT4': 4, 'RT8': 8}
TRAINED = {'S1': 1, 'RG4': 2, 'UG4': 4, 'RT4': 4, 'RT8': 4}
COMPARISONS = [('RT K=4 minus UG4', 'RT4', 'UG4'), ('RT K=4 minus RG K=4', 'RT4', 'RG4'),
               ('RT K=8 minus RT K=4', 'RT8', 'RT4'), ('RT K=4 minus S1', 'RT4', 'S1')]
CAVEATS = ('RT and UG4 are both trained and evaluated at four applications; UG4 has four times the adapter '
           'parameters. RG was trained at two applications. All comparisons are secondary and uncorrected '
           'for multiplicity. Final test not read.')


def check_arm(arm, entry):
    loop, settings = entry['config']['loop'], entry['config']['settings']
    sampler = settings.get('sample_applications')
    gate_lr = settings.get('gate_learning_rate')
    if (gate_lr is not None) if arm == 'S1' else (gate_lr != RG_GATE_LEARNING_RATE):
        raise ValueError(f'{arm}: gate learning rate {gate_lr} does not match the arm definition')
    if loop.get('rank') != 16 or loop.get('alpha') != 32 or sampler is not None:
        raise ValueError(f'{arm}: expected rank 16, alpha 32 and no sampled applications')
    if arm == 'S1':
        ok = not loop['gated'] and not loop['independent']
    elif arm == 'UG4':
        ok = loop['gated'] and loop['independent']
    else:
        ok = loop['gated'] and not loop['independent']
    if not ok:
        raise ValueError(f'{arm}: configuration does not match the arm definition')
    if loop['applications'] != TRAINED[arm]:
        raise ValueError(f'{arm}: expected {TRAINED[arm]} trained applications, got {loop["applications"]}')
    if entry['k'] != EVAL_K[arm]:
        raise ValueError(f'{arm}: expected evaluation at K={EVAL_K[arm]}, got K={entry["k"]}')


def load_seed(seed, paths, identity):
    if set(paths) != set(ARMS):
        raise ValueError(f'seed {seed}: manifest needs exactly {", ".join(ARMS)}')
    entries = {arm: load_entry(paths[arm]) for arm in ARMS}
    hashes = set()
    for arm, entry in entries.items():
        config = entry['config']
        if config['settings']['seed'] != int(seed):
            raise ValueError(f'{arm}: training seed differs from manifest seed {seed}')
        if config['loop']['region'] != 'L4' or config['settings']['learning_rate'] != 3e-4:
            raise ValueError(f'{arm}: expected region L4 at LR 3e-4')
        hashes.add(config['plan_hash'])
        identity['dev_hash'].add(config['dev_hash'])
        if entry['run'] is not None:
            identity['data_sha256'].add(entry['run']['data_sha256'])
        check_arm(arm, entry)
        if any(r['split'] != 'dev' for r in entry['predictions']):
            raise ValueError(f'{arm}: only dev predictions may be used')
    if len(hashes) != 1:
        raise ValueError(f'seed {seed}: plan_hash differs across arms')
    rt4_checkpoint = Path(paths['RT4']).with_name('checkpoint.pt').read_bytes()
    if hashlib.sha256(rt4_checkpoint).hexdigest() != entries['RT8']['run']['checkpoint_sha256']:
        raise ValueError(f'seed {seed}: RT8 must evaluate the same checkpoint that produced RT4')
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
    data = [load_seed(seed, manifest[seed], identity) for seed in seeds]
    for key, values in identity.items():
        if len(values) > 1:
            raise ValueError(f'{key} differs across entries or seeds')
    result = {'seeds': [int(s) for s in seeds], 'comparisons': {}, 'accuracy': {}, 'caveats': CAVEATS}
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
    atomic_json(args.out / 'trained_k.json', result)
    lines = ['# Shared loop trained at four applications (dev split, L4, LR 3e-4)', '',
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
    lines += ['', '| Arm | Seed | Accuracy depths 1 to 3, question-weighted (%) | '
              'Accuracy depths 4 to 6, question-weighted (%) |', '|---|---|---:|---:|']
    for arm in ARMS:
        for seed, acc in result['accuracy'][arm].items():
            lines.append(f"| {LABELS[arm]} | {seed} | {acc['1-3'] * 100:.1f} | {acc['4-6'] * 100:.1f} |")
    lines += ['', CAVEATS, '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
