"""Deduction task: the JevK5 loop recipe on the new task, claims on the sealed final split.

Pre-registered (depths 4 to 6, 3 seeds pooled over seed-averaged correctness, paired graph-cluster bootstrap,
decision table), intervals at 98.33% (Bonferroni over three):
  D1 RT K=4 minus S1;  D2 UG4 minus S1;  D3 RT K=8 minus RT K=4.

Manifest: {"task": "deduction", "model": "jevk5", "lr": {"S1": 3e-4, "RT4": 3e-4, "UG4": 1e-4}, "B0": path,
           "seeds": {seed: {"S1": path, "RT4": path, "RT8": path, "UG4": path}},
           "regions": {"L4": after.json, "H2": after.json, "H4": after.json},      (secondary, dev)
           "readout": {name: readout.json},                                        (secondary, dev; absent = not run)
           "gates": {"b0_dev": path, "b0_dev_hard": path (optional), "s1_dev": path}}  (optional)
Every evaluation must carry the final-split hash recorded in DIR/manifest.json (files['final.jsonl']).
"""
import argparse
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import pooled_comparison, verdict
from jevprobe.loop_runtime import base_model_identity

try:  # run as a script: sibling modules are on sys.path
    from deduction_gate import pooled as gate_pooled
    from loop_confirm_report import interval
    from loop_control_report import accuracy, load_entry, pp
    from loop_long_report import cohort
    from loop_scale_report import ALLOWED_LR, ARMS, CLAIMS, DEPTHS, LABELS, LEVEL, load_b0, load_seed
    from loop_trainedk_report import check_arm
except ImportError:  # imported as scripts.loop_task_report
    from scripts.deduction_gate import pooled as gate_pooled
    from scripts.loop_confirm_report import interval
    from scripts.loop_control_report import accuracy, load_entry, pp
    from scripts.loop_long_report import cohort
    from scripts.loop_scale_report import ALLOWED_LR, ARMS, CLAIMS, DEPTHS, LABELS, LEVEL, load_b0, load_seed
    from scripts.loop_trainedk_report import check_arm

MODEL = 'jevk5'
REGIONS = ('L4', 'H2', 'H4')
REGION_SEED = 20261019
SEEDS = {'20261019', '20261020', '20261021'}
READOUT_BLOCKS = (12, 16)
READOUT_NAMES = ('deduction-B0', 'deduction-S1', 'comparison-B0', 'comparison-S1')


def region_section(paths, lrs, bootstrap):
    if set(paths) != set(REGIONS):
        raise ValueError(f'regions: manifest needs exactly {", ".join(REGIONS)}')
    rows = {}
    for name in REGIONS:
        where = f'region {name}'
        entry = load_entry(paths[name])
        check_arm('RT4', entry)
        config = entry['config']
        if config['loop']['region'] != name:
            raise ValueError(f'{where}: expected region {name}, got {config["loop"]["region"]}')
        if config['settings']['seed'] != REGION_SEED:
            raise ValueError(f'{where}: expected training seed {REGION_SEED}')
        if config['settings']['learning_rate'] != lrs['RT4']:
            raise ValueError(f'{where}: trained at LR {config["settings"]["learning_rate"]}, '
                             f'but the selected LR for RT4 is {lrs["RT4"]}')
        if any(r['split'] != 'dev' for r in entry['predictions']):
            raise ValueError(f'{where}: only dev predictions may be used')
        rows[name] = entry['predictions']
    out = {'accuracy': {n: accuracy(rows[n], DEPTHS) for n in REGIONS}, 'comparisons': {}}
    for name in ('H2', 'H4'):
        pooled = pooled_comparison([rows[name]], [rows['L4']], DEPTHS, bootstrap=bootstrap)
        pooled['verdict'] = verdict(pooled)
        out['comparisons'][f'{name} minus L4'] = pooled
    return out


def readout_section(paths):
    out = {}
    for name, path in paths.items():
        data = json.loads(Path(path).read_text())
        blocks, first = data['blocks'], data['first_readable_block']
        shown = ([first] if first is not None else []) + [b for b in READOUT_BLOCKS if b != first]
        out[name] = {'first_readable_block': first, 'checkpoint_settings': data.get('checkpoint_settings'),
                     'blocks': {str(b): {k: blocks[str(b)][k] for k in ('trained', 'extrapolation')}
                                for b in shown}}
    return out


def checkpoint_label(settings):
    if not settings:
        return ''
    parts = [f'seed {settings["seed"]}' if 'seed' in settings else '',
             f'LR {settings["learning_rate"]:g}' if 'learning_rate' in settings else '']
    return ', '.join(p for p in parts if p)


def region_lines(manifest, lrs, bootstrap, result):
    region = result['region'] = region_section(manifest['regions'], lrs, bootstrap)
    lines = ['## Region check (secondary, dev, RT K=4, seed 20261019, depths 4 to 6)', '',
             'Accuracy (%): ' + ', '.join(f'{n} {region["accuracy"][n] * 100:.1f}' for n in REGIONS) + '.', '',
             '| Comparison | Pooled (pp) [95%] | Verdict |', '|---|---:|---|']
    for name, pooled in region['comparisons'].items():
        lines.append(f'| {name} | {pp(pooled["estimate"])} [{pp(pooled["ci95"][0])}, '
                     f'{pp(pooled["ci95"][1])}] | {pooled["verdict"]} |')
    return lines + ['', 'Blocks 9 to 12 (L4) carry the claims; this check is reported as found and does not '
                    'move them.', '']


def readout_lines(manifest, result):
    paths = manifest['readout'] if manifest.get('readout') is not None else {}
    readout = result['readout'] = readout_section({n: p for n, p in paths.items() if n in READOUT_NAMES})
    lines = ['## Answer readout (secondary, dev)', '',
             'Out-of-fold probe accuracy at depths 1 to 3 / depths 4 to 6 (%).', '',
             '| Readout | Checkpoint | First readable block | At first readable block | Block 12 | Block 16 |',
             '|---|---|---:|---|---|---|']
    for name in READOUT_NAMES:
        if name not in readout:
            lines.append(f'| {name} | not run | not run | not run | not run | not run |')
            continue
        entry = readout[name]
        first, blocks = entry['first_readable_block'], entry['blocks']
        at_first = cell(blocks[str(first)]) if first is not None else 'none'
        lines.append(f'| {name} | {checkpoint_label(entry["checkpoint_settings"]) or "untrained"} | '
                     f'{first if first is not None else "none"} | {at_first} | '
                     f'{cell(blocks["12"])} | {cell(blocks["16"])} |')
    return lines + ['']


def gate_lines(gates, result):
    out, lines = {}, ['Gate inputs (dev, pooled accuracy %, depths 1 to 3 / depths 4 to 6):', '']
    for key, label in (('b0_dev', 'B0 on the standard data'), ('b0_dev_hard', 'B0 on the harder data'),
                       ('s1_dev', 'Selected S1, seed 20261019')):
        if gates.get(key):
            d13, d46 = gate_pooled(gates[key])
            out[key] = {'d13': d13, 'd46': d46}
            lines.append(f'- {label}: {d13 * 100:.1f} / {d46 * 100:.1f}')
    result['gates'] = out
    return lines + ['']


def cell(entry):
    return f'{entry["trained"] * 100:.1f} / {entry["extrapolation"] * 100:.1f}'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--data', type=Path, required=True, help='prepared deduction dataset directory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    lrs, seeds = manifest['lr'], manifest['seeds']
    if manifest.get('task') != 'deduction' or manifest.get('model') != MODEL:
        raise ValueError(f'manifest must have task deduction and model {MODEL}')
    if set(lrs) != {'S1', 'RT4', 'UG4'} or any(v not in ALLOWED_LR for v in lrs.values()):
        raise ValueError('lr must give S1, RT4 and UG4 a rate of 1e-4 or 3e-4')
    if set(seeds) != SEEDS:
        raise ValueError(f'the pre-registered seeds are {", ".join(sorted(SEEDS))}; the manifest has '
                         f'{", ".join(sorted(seeds))}')
    data_manifest = json.loads((args.data / 'manifest.json').read_text())
    final_hash = data_manifest['files']['final.jsonl']
    hard = bool(data_manifest.get('hard'))
    identity = {'data': set(), 'cohort': set()}
    by_seed = {s: load_seed(MODEL, s, paths, lrs, identity) for s, paths in seeds.items()}
    b0 = None
    if manifest.get('B0'):
        b0_run, b0 = load_b0(MODEL, manifest['B0'])
        identity['data'].add(b0_run['data_sha256'])
        identity['cohort'].add(json.dumps(sorted(cohort(b0).items())))
    if identity['data'] != {final_hash}:
        raise ValueError('every evaluation must use the deduction final split recorded in the data manifest')
    if len(identity['cohort']) != 1:
        raise ValueError('all evaluations must use the same final data and questions')
    arms = {arm: [by_seed[s][arm] for s in seeds] for arm in ARMS}
    repo, revision = base_model_identity(MODEL)
    result = {'task': 'deduction', 'model': MODEL, 'repo': repo, 'revision': revision, 'split': 'final',
              'dataset': {'hard': hard, 'settings': data_manifest.get('settings')},
              'level': LEVEL, 'final_sha256': final_hash, 'learning_rates': lrs, 'seeds': [int(s) for s in seeds],
              'accuracy': {}, 'claims': {}}
    lines = ['# Deduction task: pre-registered claims (final split)', '',
             'Dataset: ' + ('harder (pre-declared fallback after gate 1)' if hard else 'standard')
             + f' (settings {json.dumps(data_manifest.get("settings"), sort_keys=True)}).', '',
             f'Model `{repo}`, revision `{revision}`. Final split hash `{final_hash}`. Seeds: {", ".join(seeds)}. '
             'Learning rates selected on seed 20261019 (dev NLL, depths 1 to 3): '
             + ', '.join(f'{a} {v:g}' for a, v in lrs.items()) + '.', '',
             '## Accuracy (seed mean, %)', '', '| Arm | Depths 1 to 3 | Depths 4 to 6 |', '|---|---:|---:|']
    table = ([('B0', [b0])] if b0 else []) + [(arm, arms[arm]) for arm in ARMS]
    for arm, runs in table:
        acc = {k: sum(accuracy(r, d) for r in runs) / len(runs) for k, d in (('1-3', (1, 2, 3)), ('4-6', DEPTHS))}
        result['accuracy'][arm] = acc
        lines.append(f'| {LABELS[arm]} | {acc["1-3"] * 100:.1f} | {acc["4-6"] * 100:.1f} |')
    lines += ['', f'## Claims (depths 4 to 6, {LEVEL * 100:.2f}% intervals, Bonferroni over three)', '',
              f'| Claim | Pooled (pp) [{LEVEL * 100:.2f}%] | Per seed (pp) | Verdict |', '|---|---:|---|---|']
    for name, left, right in CLAIMS:
        name = 'D' + name[1:]
        pooled = pooled_comparison(arms[left], arms[right], DEPTHS, bootstrap=args.bootstrap)
        pooled['interval'] = interval(arms[left], arms[right], DEPTHS, level=LEVEL, bootstrap=args.bootstrap)
        pooled.pop('ci95')
        pooled['verdict'] = verdict({'ci95': pooled['interval'], 'per_seed': pooled['per_seed']})
        result['claims'][name] = pooled
        lines.append(f'| {name} | {pp(pooled["estimate"])} [{pp(pooled["interval"][0])}, '
                     f'{pp(pooled["interval"][1])}] | {", ".join(pp(v) for v in pooled["per_seed"])} | '
                     f'{pooled["verdict"]} |')
    lines += ['', 'Intervals are conditional on these trained checkpoints; seed variation is shown by the per-seed '
              'estimates. The final split was opened once, after training and learning-rate selection were '
              'complete.', '']
    # Claims are complete here. Secondary sections may fail without losing them.
    result['secondary_errors'] = {}
    sections = []
    if manifest.get('regions'):
        sections.append(('region', lambda: region_lines(manifest, lrs, args.bootstrap, result)))
    if manifest.get('readout') is not None:
        sections.append(('readout', lambda: readout_lines(manifest, result)))
    titles = {'gates': 'Gate inputs', 'region': 'Region check (secondary, dev)',
              'readout': 'Answer readout (secondary, dev)'}
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'task.json', result)
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    if manifest.get('gates'):  # near the top, after the dataset line
        try:
            lines[4:4] = gate_lines(manifest['gates'], result)
        except Exception as err:  # noqa: BLE001
            result.pop('gates', None)
            result['secondary_errors']['gates'] = f'{type(err).__name__}: {err}'
            lines[4:4] = ['Gate inputs: section failed: ' + f'{type(err).__name__}: {err}', '']
    for key, build in sections:
        try:
            lines += build()
        except Exception as err:  # noqa: BLE001 - a secondary section must not drop the claims
            result.pop(key, None)
            result['secondary_errors'][key] = f'{type(err).__name__}: {err}'
            lines += [f'## {titles[key]}', '', f'section failed: {type(err).__name__}: {err}', '']
    atomic_json(args.out / 'task.json', result)
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
