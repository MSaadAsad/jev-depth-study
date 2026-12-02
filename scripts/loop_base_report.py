"""Loop retrofit on base Qwen3.5-4B against the same recipe on JevK5 (dev split only).

Pre-specified, secondary comparisons pooled over seeds with the paired graph-cluster bootstrap and the decision
table (depths 4 to 6; depths 1 to 3 shown alongside): Qwen RT K=4 minus Qwen S1, Qwen UG4 minus Qwen S1, Qwen RT
K=8 minus Qwen RT K=4. A cross-model accuracy table, and the difference of differences
(Qwen RT K=4 minus Qwen S1) minus (JevK5 RT K=4 minus JevK5 S1) on the identical dev questions.

Manifest: {"qwen3.5-4b": {"B0": path?, "seeds": {seed: {"S1", "RT4", "RT8", "UG4": path}}},
           "jevk5": {"B0": path?, "seeds": {seed: {"S1", "RT4", optional "RT8", "UG4": path}}}}
Trained arms are training after.json files (checkpoint.pt alongside) or evaluate_loop.py evaluation.json files;
B0 is an untrained evaluation.json.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import paired_difference, pooled_comparison, verdict
from jevprobe.loop_runtime import base_model_identity

try:  # run as a script: the sibling modules are on sys.path
    from loop_control_report import accuracy, load_entry, pp
    from loop_trainedk_report import check_arm
except ImportError:  # imported as scripts.loop_base_report
    from scripts.loop_control_report import accuracy, load_entry, pp
    from scripts.loop_trainedk_report import check_arm

QWEN, JEV = 'qwen3.5-4b', 'jevk5'
NAMES = {QWEN: 'Qwen', JEV: 'JevK5'}
DEPTHS = {'4-6': (4, 5, 6), '1-3': (1, 2, 3)}
ARMS = ('S1', 'RT4', 'RT8', 'UG4')
LABELS = {'B0': 'B0 (untrained)', 'S1': 'S1', 'RT4': 'RT K=4', 'RT8': 'RT K=8', 'UG4': 'UG4'}
COMPARISONS = [('Qwen RT K=4 minus Qwen S1', 'RT4', 'S1'), ('Qwen UG4 minus Qwen S1', 'UG4', 'S1'),
               ('Qwen RT K=8 minus Qwen RT K=4', 'RT8', 'RT4')]
DD_NAME = '(Qwen RT K=4 minus Qwen S1) minus (JevK5 RT K=4 minus JevK5 S1)'
RECIPE_SETTINGS = ('seed', 'epochs', 'learning_rate', 'effective_batch', 'microbatch', 'warmup_fraction',
                   'clip_norm', 'gate_learning_rate', 'sample_applications')
RECIPE_LOOP = ('region', 'applications', 'rank', 'alpha', 'gated', 'independent')
CAVEATS = ('All comparisons are secondary and uncorrected for multiplicity. Intervals are paired graph-cluster '
           'bootstrap 95% intervals conditional on these trained checkpoints; seed variability is shown separately '
           'by the per-seed estimates. Per-seed differences of differences pair the two models\' runs that share a '
           'training seed (and therefore the same batch order). The learning rate (3e-4) and gate learning rate '
           '(1e-2) were selected on JevK5 and reused unchanged for Qwen. UG4 has four times the adapter parameters '
           'of RT. Final test not read.')


def recipe(config):
    settings = config['settings']
    return ({k: settings.get(k) for k in RECIPE_SETTINGS}, {k: config['loop'][k] for k in RECIPE_LOOP},
            config['dtype'])


def check_model(model, entry, where):
    expected = base_model_identity(model)
    records = [entry['config']['provenance']] + ([entry['run']['provenance']] if entry['run'] else [])
    for record in records:
        if (record['base_model'], record['revision']) != expected:
            raise ValueError(f'{where}: belongs to base model {record["base_model"]}@{record["revision"]}, '
                             f'not {expected[0]}@{expected[1]}')


def load_seed(model, seed, paths, identity):
    entries = {arm: load_entry(path) for arm, path in paths.items()}
    plans = set()
    for arm, entry in entries.items():
        where = f'{NAMES[model]} {arm} seed {seed}'
        check_model(model, entry, where)
        config = entry['config']
        if config['settings']['seed'] != int(seed):
            raise ValueError(f'{where}: training seed differs from manifest seed {seed}')
        if config['loop']['region'] != 'L4' or config['settings']['learning_rate'] != 3e-4:
            raise ValueError(f'{where}: expected region L4 at LR 3e-4')
        check_arm(arm, entry)
        if any(r['split'] != 'dev' for r in entry['predictions']):
            raise ValueError(f'{where}: only dev predictions may be used')
        plans.add(config['plan_hash'])
        identity['dev_hash'].add(config['dev_hash'])
        identity['train_hash'].add(config['train_hash'])
        identity['plan_hash', seed].add(config['plan_hash'])
        if entry['run'] is not None:
            identity['data_sha256'].add(entry['run']['data_sha256'])
        identity['recipe', arm, seed].add(json.dumps(recipe(config), sort_keys=True))
    if len(plans) != 1:
        raise ValueError(f'{NAMES[model]} seed {seed}: plan_hash differs across arms')
    if 'RT8' in entries:
        checkpoint = Path(paths['RT4']).with_name('checkpoint.pt').read_bytes()
        if hashlib.sha256(checkpoint).hexdigest() != entries['RT8']['run']['checkpoint_sha256']:
            raise ValueError(f'{NAMES[model]} seed {seed}: RT8 must evaluate the same checkpoint that produced RT4')
    return {arm: entry['predictions'] for arm, entry in entries.items()}


def load_b0(model, path, identity):
    data = json.loads(Path(path).read_text())
    run = data['run']
    loop = run['loop']
    if (run.get('checkpoint_sha256') is not None or run.get('training_config') or loop['rank'] != 0
            or loop['gated'] or run['applications'] != 1):
        raise ValueError(f'{NAMES[model]} B0: expected an untrained single-pass evaluation')
    expected = base_model_identity(model)
    if (run['provenance']['base_model'], run['provenance']['revision']) != expected:
        raise ValueError(f'{NAMES[model]} B0: belongs to base model {run["provenance"]["base_model"]}')
    if run['split'] != 'dev' or any(r['split'] != 'dev' for r in data['predictions']):
        raise ValueError(f'{NAMES[model]} B0: only dev predictions may be used')
    identity['data_sha256'].add(run['data_sha256'])
    return data['predictions']


def gain_rows(left_by_seed, right_by_seed):
    """Seed-averaged per-question correctness of left minus right (a value in [-1, 1] per question)."""
    for left, right in zip(left_by_seed, right_by_seed):
        paired_difference(left, right, (1, 2, 3, 4, 5, 6), bootstrap=1)  # same questions on both sides
    rows = deepcopy(left_by_seed[0])
    maps = [({r['id']: r for r in left}, {r['id']: r for r in right})
            for left, right in zip(left_by_seed, right_by_seed)]
    for row in rows:
        row['correct'] = float(np.mean([float(a[row['id']]['correct']) - float(b[row['id']]['correct'])
                                        for a, b in maps]))
    return rows


def difference_of_differences(qwen, jev, depths, *, bootstrap):
    """(Qwen left minus right) minus (JevK5 left minus right), paired by question, graph-cluster bootstrap."""
    (q_left, q_right), (j_left, j_right) = qwen, jev
    result = paired_difference(gain_rows(q_left, q_right), gain_rows(j_left, j_right), depths, bootstrap=bootstrap)
    result['per_seed'] = [paired_difference(gain_rows([a], [b]), gain_rows([c], [d]), depths,
                                            bootstrap=1)['estimate']
                          for a, b, c, d in zip(q_left, q_right, j_left, j_right)]
    seeds = result['per_seed']
    result['seed_standard_deviation'] = float(np.std(seeds, ddof=1)) if len(seeds) > 1 else None
    return result


def accuracy_table(data, b0, seeds):
    table = {}
    for arm in ARMS:
        if arm not in data[0]:
            continue
        per_seed = {seed: {r: accuracy(d[arm], depths) for r, depths in DEPTHS.items()}
                    for seed, d in zip(seeds, data)}
        table[arm] = {'per_seed': per_seed,
                      'mean': {r: float(np.mean([v[r] for v in per_seed.values()])) for r in DEPTHS}}
    if b0 is not None:
        table['B0'] = {'mean': {r: accuracy(b0, depths) for r, depths in DEPTHS.items()}}
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    if set(manifest) != {QWEN, JEV}:
        raise ValueError(f'manifest needs exactly the sections {QWEN} and {JEV}')
    seeds = list(manifest[QWEN]['seeds'])
    if not seeds or list(manifest[JEV]['seeds']) != seeds:
        raise ValueError('both models need the same seeds, in the same order')
    for seed in seeds:
        if set(manifest[QWEN]['seeds'][seed]) != set(ARMS):
            raise ValueError(f'Qwen needs exactly {", ".join(ARMS)} for seed {seed}')
    jev_arms = set(manifest[JEV]['seeds'][seeds[0]])
    if not {'S1', 'RT4'} <= jev_arms or not jev_arms <= set(ARMS):
        raise ValueError(f'JevK5 needs S1 and RT4 (optionally RT8, UG4); got {sorted(jev_arms)}')
    if any(set(arms) != jev_arms for arms in manifest[JEV]['seeds'].values()):
        raise ValueError('JevK5 arms differ across seeds')
    identity = {'dev_hash': set(), 'train_hash': set(), 'data_sha256': set()}
    for seed in seeds:
        identity['plan_hash', seed] = set()
        for arm in ARMS:
            identity['recipe', arm, seed] = set()
    data, b0 = {}, {}
    for model in (QWEN, JEV):
        data[model] = [load_seed(model, seed, manifest[model]['seeds'][seed], identity) for seed in seeds]
        b0[model] = load_b0(model, manifest[model]['B0'], identity) if manifest[model].get('B0') else None
    # One set of questions and training rows for both models, and the same recipe and batch order per seed.
    for key, values in identity.items():
        if len(values) > 1:
            name = key if isinstance(key, str) else ' '.join(map(str, key))
            raise ValueError(f'{name} differs across entries, seeds or models; the comparison needs the same '
                             'questions, training rows, batch order and recipe for both models')
    result = {'seeds': [int(s) for s in seeds], 'models': {m: dict(zip(('repo', 'revision'), base_model_identity(m)))
                                                          for m in (QWEN, JEV)},
              'qwen_comparisons': {}, 'accuracy': {}, 'difference_of_differences': {}, 'caveats': CAVEATS}
    for name, left, right in COMPARISONS:
        entry = result['qwen_comparisons'][name] = {}
        for region, depths in DEPTHS.items():
            pooled = pooled_comparison([d[left] for d in data[QWEN]], [d[right] for d in data[QWEN]], depths,
                                       bootstrap=args.bootstrap)
            if region == '4-6':
                pooled['verdict'] = verdict(pooled)
            entry[region] = pooled
    for region, depths in DEPTHS.items():
        pairs = {m: ([d['RT4'] for d in data[m]], [d['S1'] for d in data[m]]) for m in (QWEN, JEV)}
        dd = difference_of_differences(pairs[QWEN], pairs[JEV], depths, bootstrap=args.bootstrap)
        if region == '4-6':
            dd['verdict'] = verdict(dd)
            dd['verdict_meaning'] = 'X = Qwen loop gain larger; Y = JevK5 loop gain larger'
        dd['components'] = {m: pooled_comparison(*pairs[m], depths, bootstrap=args.bootstrap) for m in (QWEN, JEV)}
        result['difference_of_differences'][region] = dd
    for model in (QWEN, JEV):
        result['accuracy'][model] = accuracy_table(data[model], b0[model], seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'base_model.json', result)
    (args.out / 'REPORT.md').write_text(render(result, seeds))
    print(f'Wrote {args.out / "REPORT.md"}')


def row(name, region, e):
    per = ', '.join(pp(v) for v in e['per_seed'])
    sd = f"{e['seed_standard_deviation'] * 100:.1f}" if e['seed_standard_deviation'] is not None else 'n/a'
    return (f"| {name} | {region.replace('-', ' to ')} | {pp(e['estimate'])} [{pp(e['ci95'][0])}, "
            f"{pp(e['ci95'][1])}] | {per} | {sd} | {e.get('verdict', '')} |")


def render(result, seeds):
    q, j = result['models'][QWEN], result['models'][JEV]
    lines = ['# Loop retrofit on base Qwen3.5-4B (dev split, L4, LR 3e-4)', '',
             f"Qwen: `{q['repo']}@{q['revision']}`. JevK5: `{j['repo']}@{j['revision']}`. Seeds: {', '.join(seeds)}. "
             'Both models were trained and evaluated on the identical prepared questions (same dev and training '
             'files, same batch order per seed). Pooled estimates use seed-averaged per-question correctness; '
             'verdicts follow the pre-specified decision table on depths 4 to 6.', '',
             '## Qwen comparisons', '',
             '| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |',
             '|---|---|---:|---|---:|---|']
    for name, entry in result['qwen_comparisons'].items():
        lines += [row(name, region, entry[region]) for region in DEPTHS]
    lines += ['', '## Difference of differences', '',
              'Does the loop gain over the one-pass fine-tune depend on the base model? Positive values mean a '
              'larger RT K=4 gain on Qwen than on JevK5. Verdict: X = Qwen gain larger, Y = JevK5 gain larger.', '',
              '| Contrast | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict (depths 4 to 6) |',
              '|---|---|---:|---|---:|---|']
    for region in DEPTHS:
        dd = result['difference_of_differences'][region]
        lines.append(row(DD_NAME, region, dd))
        for model in (QWEN, JEV):
            lines.append(row(f'{NAMES[model]} RT K=4 minus {NAMES[model]} S1', region, dd['components'][model]))
    lines += ['', '## Accuracy by model (mean over seeds, question-weighted)', '',
              '| Arm | JevK5 depths 1 to 3 (%) | JevK5 depths 4 to 6 (%) | Qwen depths 1 to 3 (%) | '
              'Qwen depths 4 to 6 (%) |', '|---|---:|---:|---:|---:|']

    def cell(model, arm, region):
        values = result['accuracy'][model].get(arm)
        return f"{values['mean'][region] * 100:.1f}" if values else 'n/a'
    for arm in ('B0', *ARMS):
        if all(arm not in result['accuracy'][m] for m in (QWEN, JEV)):
            continue
        lines.append(f"| {LABELS[arm]} | {cell(JEV, arm, '1-3')} | {cell(JEV, arm, '4-6')} | "
                     f"{cell(QWEN, arm, '1-3')} | {cell(QWEN, arm, '4-6')} |")
    lines += ['', '| Model | Arm | Seed | Accuracy depths 1 to 3 (%) | Accuracy depths 4 to 6 (%) |',
              '|---|---|---|---:|---:|']
    for model in (QWEN, JEV):
        for arm in ARMS:
            for seed, acc in result['accuracy'][model].get(arm, {}).get('per_seed', {}).items():
                lines.append(f"| {NAMES[model]} | {LABELS[arm]} | {seed} | {acc['1-3'] * 100:.1f} | "
                             f"{acc['4-6'] * 100:.1f} |")
    lines += ['', result['caveats'], '']
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
