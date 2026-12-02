"""Scale replication: the JevK5 loop recipe on JevK5-2B and JevK5-9B, claims on each model's sealed final split.

Pre-registered per model (depths 4 to 6, 3 seeds pooled over seed-averaged correctness, paired graph-cluster
bootstrap, decision table), intervals at 98.33% (Bonferroni over the three claims of that model):
  C1 RT K=4 minus S1;  C2 UG4 minus S1;  C3 RT K=8 minus RT K=4.
Learning rates are chosen per arm on seed 20261019 by select_lr.py (3e-4 against 1e-4, dev NLL at depths 1 to 3)
before the other seeds are trained; every seed of an arm must use the arm's selected rate.

Manifest: {"model": "jevk5-9b", "lr": {"S1": 3e-4, "RT4": 3e-4, "UG4": 1e-4}, "B0": path?,
           "seeds": {seed: {"S1": path, "RT4": path, "RT8": path, "UG4": path}}}
Every trained path is an evaluate_loop.py evaluation.json on split final (microbatch 16, bf16).
"""
import argparse
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import pooled_comparison, verdict
from jevprobe.loop_runtime import base_model_identity

try:  # run as a script: sibling modules are on sys.path
    from loop_confirm_report import interval
    from loop_control_report import accuracy, load_entry, pp
    from loop_long_report import cohort
    from loop_trainedk_report import check_arm
except ImportError:  # imported as scripts.loop_scale_report
    from scripts.loop_confirm_report import interval
    from scripts.loop_control_report import accuracy, load_entry, pp
    from scripts.loop_long_report import cohort
    from scripts.loop_trainedk_report import check_arm

MODELS = ('jevk5-9b', 'jevk5-2b')
ARMS = ('S1', 'RT4', 'RT8', 'UG4')
TRAINED_ARM = {'S1': 'S1', 'RT4': 'RT4', 'RT8': 'RT4', 'UG4': 'UG4'}
LABELS = {'B0': 'B0 (untrained)', 'S1': 'S1', 'RT4': 'RT K=4', 'RT8': 'RT K=8', 'UG4': 'UG4'}
CLAIMS = [('C1 RT K=4 minus S1', 'RT4', 'S1'), ('C2 UG4 minus S1', 'UG4', 'S1'),
          ('C3 RT K=8 minus RT K=4', 'RT8', 'RT4')]
DEPTHS = (4, 5, 6)
LEVEL = 1 - .05 / 3
ALLOWED_LR = (1e-4, 3e-4)


def check_model(model, run, where):
    expected = base_model_identity(model)
    for record in (run['provenance'], run['training_config']['provenance']):
        if (record['base_model'], record['revision']) != expected:
            raise ValueError(f'{where}: belongs to {record["base_model"]}@{record["revision"]}, not {expected[0]}')


def load_b0(model, path):
    data = json.loads(Path(path).read_text())
    run = data['run']
    if run.get('checkpoint_sha256') is not None or run.get('training_config') or run['loop']['rank'] != 0:
        raise ValueError('B0: expected an untrained evaluation')
    if (run['provenance']['base_model'], run['provenance']['revision']) != base_model_identity(model):
        raise ValueError(f'B0: belongs to base model {run["provenance"]["base_model"]}')
    if run['split'] != 'final':
        raise ValueError(f'B0: expected split final, got {run["split"]}')
    return run, data['predictions']


def load_seed(model, seed, paths, lrs, identity):
    if set(paths) != set(ARMS):
        raise ValueError(f'seed {seed}: manifest needs exactly {", ".join(ARMS)}')
    out, plans = {}, set()
    for arm in ARMS:
        where = f'{arm} seed {seed}'
        entry = load_entry(paths[arm])
        run = entry['run']
        if run is None or run['split'] != 'final' or any(r['split'] != 'final' for r in entry['predictions']):
            raise ValueError(f'{where}: expected an evaluation on split final')
        check_model(model, run, where)
        check_arm(arm, entry)
        config = entry['config']
        if config['loop']['region'] != 'L4':
            raise ValueError(f'{where}: expected region L4')
        if config['settings']['seed'] != int(seed):
            raise ValueError(f'{where}: training seed differs from manifest seed {seed}')
        if config['settings']['learning_rate'] != lrs[TRAINED_ARM[arm]]:
            raise ValueError(f'{where}: trained at LR {config["settings"]["learning_rate"]}, '
                             f'but the selected LR for {TRAINED_ARM[arm]} is {lrs[TRAINED_ARM[arm]]}')
        plans.add(config['plan_hash'])
        identity['data'].add(run['data_sha256'])
        identity['cohort'].add(json.dumps(sorted(cohort(entry['predictions']).items())))
        out[arm] = (run, entry['predictions'])
    if len(plans) != 1:
        raise ValueError(f'seed {seed}: plan_hash differs across arms')
    if out['RT4'][0]['checkpoint_sha256'] != out['RT8'][0]['checkpoint_sha256']:
        raise ValueError(f'seed {seed}: RT8 must evaluate the same checkpoint as RT4')
    return {arm: rows for arm, (_, rows) in out.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    model, lrs, seeds = manifest['model'], manifest['lr'], manifest['seeds']
    if model not in MODELS:
        raise ValueError(f'model must be one of {", ".join(MODELS)}')
    if set(lrs) != {'S1', 'RT4', 'UG4'} or any(v not in ALLOWED_LR for v in lrs.values()):
        raise ValueError('lr must give S1, RT4 and UG4 a rate of 1e-4 or 3e-4')
    identity = {'data': set(), 'cohort': set()}
    by_seed = {s: load_seed(model, s, paths, lrs, identity) for s, paths in seeds.items()}
    b0 = None
    if manifest.get('B0'):
        b0_run, b0 = load_b0(model, manifest['B0'])
        identity['data'].add(b0_run['data_sha256'])
        identity['cohort'].add(json.dumps(sorted(cohort(b0).items())))
    if len(identity['data']) != 1 or len(identity['cohort']) != 1:
        raise ValueError('all evaluations must use the same final data and questions')
    arms = {arm: [by_seed[s][arm] for s in seeds] for arm in ARMS}
    repo, revision = base_model_identity(model)
    result = {'model': model, 'repo': repo, 'revision': revision, 'split': 'final', 'level': LEVEL,
              'learning_rates': lrs, 'seeds': [int(s) for s in seeds], 'accuracy': {}, 'claims': {}}
    lines = [f'# Scale replication on {repo}: pre-registered claims (final split)', '',
             f'Revision `{revision}`. Seeds: {", ".join(seeds)}. Learning rates selected on seed 20261019 '
             f'(dev NLL, depths 1 to 3): ' + ', '.join(f'{a} {v:g}' for a, v in lrs.items()) + '.', '',
             '## Accuracy (seed mean, %)', '', '| Arm | Depths 1 to 3 | Depths 4 to 6 |', '|---|---:|---:|']
    table = ([('B0', [b0])] if b0 else []) + [(arm, arms[arm]) for arm in ARMS]
    for arm, runs in table:
        acc = {k: sum(accuracy(r, d) for r in runs) / len(runs) for k, d in (('1-3', (1, 2, 3)), ('4-6', DEPTHS))}
        result['accuracy'][arm] = acc
        lines.append(f'| {LABELS[arm]} | {acc["1-3"] * 100:.1f} | {acc["4-6"] * 100:.1f} |')
    lines += ['', f'## Claims (depths 4 to 6, {LEVEL * 100:.2f}% intervals, Bonferroni over three)', '',
              f'| Claim | Pooled (pp) [{LEVEL * 100:.2f}%] | Per seed (pp) | Verdict |', '|---|---:|---|---|']
    for name, left, right in CLAIMS:
        pooled = pooled_comparison(arms[left], arms[right], DEPTHS, bootstrap=args.bootstrap)
        pooled['interval'] = interval(arms[left], arms[right], DEPTHS, level=LEVEL, bootstrap=args.bootstrap)
        pooled.pop('ci95')
        pooled['verdict'] = verdict({'ci95': pooled['interval'], 'per_seed': pooled['per_seed']})
        result['claims'][name] = pooled
        lines.append(f'| {name} | {pp(pooled["estimate"])} [{pp(pooled["interval"][0])}, '
                     f'{pp(pooled["interval"][1])}] | {", ".join(pp(v) for v in pooled["per_seed"])} | '
                     f'{pooled["verdict"]} |')
    lines += ['', 'Intervals are conditional on these trained checkpoints; seed variation is shown by the per-seed '
              'estimates. The final split was opened once for this model, after training and learning-rate '
              'selection were complete.', '']
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'scale.json', result)
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
