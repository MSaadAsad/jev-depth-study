"""Longer chains (depths 1 to 12): accuracy by depth by test-time loop count K, with pooled paired comparisons.

Reads evaluation.json files of existing checkpoints (S1 at K=1, RT4 at several K, optionally UG4 at K=4) on the
long-chain dev split. No new training. Comparisons are RT K=k minus S1 and RT K=k minus RT K=4 on depth bands,
pooled over seeds with the existing paired graph bootstrap. All comparisons are secondary and uncorrected.

Manifest: {"seeds": {"20261019": {"S1": {"1": path}, "RT4": {"1": path, "2": path, ...}, "UG4": {"4": path},
                                  "pilot": {"S1": {...}, "RT4": {...}}}}}
The optional "pilot" entry holds evaluations of the same checkpoints on the original dev split (depths 1 to 6,
24-entity chains). The accuracy difference long minus pilot at the same depth and K is the effect of the longer
prompt (and of the different graphs); the change across depths within the long split, where every prompt has
the same number of premises, is the effect of depth.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from jevprobe.evaluate import atomic_json
from jevprobe.loop_analysis import pooled_comparison, verdict
from jevprobe.loop_training import RG_GATE_LEARNING_RATE

DEPTHS = tuple(range(1, 13))
PILOT_DEPTHS = tuple(range(1, 7))
BANDS = {'1-3': (1, 2, 3), '4-6': (4, 5, 6), '7-9': (7, 8, 9), '10-12': (10, 11, 12)}
# arm: (trained applications, independent, gated, rank, alpha)
SPEC = {'S1': (1, False, False, 16, 32), 'RT4': (4, False, True, 16, 32), 'UG4': (4, True, True, 16, 32)}
LABELS = {'S1': 'S1', 'RT4': 'RT', 'UG4': 'UG4'}
TOLERANCE = .01
IDENTITY_KEYS = ('data_sha256', 'identity_manifest_sha256', 'dev_hash')
CAVEATS = ('Intervals are paired graph-cluster bootstrap 95% intervals conditional on these checkpoints, pooled over '
           'seeds, with seed SD reported separately. All comparisons are secondary and uncorrected for '
           'multiplicity. Each depth has only 100 questions per seed, so 1 percentage point is one question per '
           'seed: the needed K summary is descriptive and noisy. Within this split every prompt has '
           'the same number of premises, so changes across depth are not caused by prompt length; the effect of the '
           'longer prompt itself is the long minus pilot difference at matching depths, when pilot evaluations are given.')


def load_eval(path, arm, k, seed, split, role, depths=DEPTHS):
    path = Path(path)
    data = json.loads(path.read_text())
    run = data.get('run')
    if not run or not run.get('training_config'):
        raise ValueError(f'{path}: not an evaluation.json with a run record and training_config')
    if run.get('checkpoint_sha256') is None:
        raise ValueError(f'{path}: evaluation run lacks a checkpoint_sha256')
    if run.get('split') != split:
        raise ValueError(f'{path}: expected split {split}, got {run.get("split")}')
    if run.get('microbatch') != 16 or run.get('dtype') != 'bfloat16':
        raise ValueError(f'{path}: expected microbatch 16 and dtype bfloat16, '
                         f'got {run.get("microbatch")} and {run.get("dtype")}')
    if run.get('applications') != k:
        raise ValueError(f'{arm}: expected evaluation at K={k}, got K={run.get("applications")}')
    config = run['training_config']
    loop, settings = config['loop'], config['settings']
    apps, independent, gated, rank, alpha = SPEC[arm]
    gate_lr = settings.get('gate_learning_rate')
    ok = ((loop['applications'], bool(loop['independent']), bool(loop['gated']), loop['rank'], loop['alpha'])
          == (apps, independent, gated, rank, alpha)
          and ((gate_lr is None) if arm == 'S1' else gate_lr == RG_GATE_LEARNING_RATE)
          and settings.get('sample_applications') is None)
    if not ok:
        raise ValueError(f'{arm}: configuration does not match the arm definition')
    if loop['region'] != 'L4' or settings['learning_rate'] != 3e-4:
        raise ValueError(f'{arm}: expected region L4 at LR 3e-4')
    if settings['seed'] != int(seed):
        raise ValueError(f'{arm}: training seed {settings["seed"]} differs from manifest seed {seed}')
    if arm == 'S1' and k != 1:
        raise ValueError('S1 is evaluated at K=1 only')
    rows = data['predictions']
    if any(r['split'] != role for r in rows):
        raise ValueError(f'{path}: prediction rows are not all of role {role}')
    if sorted({r['d'] for r in rows}) != list(depths):
        raise ValueError(f'{path}: expected depths {depths[0]} to {depths[-1]}')
    return {'run': run, 'rows': rows}


def cohort(rows):
    return {r['id']: (r['graph_id'], r['d'], r['label'], r['prompt_sha256']) for r in rows}


def load_seed(seed, arms, split, role):
    arms = dict(arms)
    pilot = arms.pop('pilot', None)
    for arm in ('S1', 'RT4'):
        if arm not in arms:
            raise ValueError(f'seed {seed}: manifest needs {arm}')
    if '4' not in arms['RT4']:
        raise ValueError(f'seed {seed}: RT4 needs K=4 for the comparison baseline')
    loaded = {}
    for arm, by_k in arms.items():
        if arm not in SPEC:
            raise ValueError(f'unknown arm {arm}')
        loaded[arm] = {int(k): load_eval(path, arm, int(k), seed, split, role) for k, path in by_k.items()}
    if len(loaded['S1']) != 1 or 1 not in loaded['S1']:
        raise ValueError('S1 needs exactly the K=1 evaluation')
    checkpoints = {e['run']['checkpoint_sha256'] for e in loaded['RT4'].values()}
    if len(checkpoints) != 1:
        raise ValueError(f'seed {seed}: RT4 evaluations must use the same checkpoint across K')
    plans = {e['run']['training_config']['plan_hash'] for by_k in loaded.values() for e in by_k.values()}
    if len(plans) != 1:
        raise ValueError(f'seed {seed}: plan_hash differs across arms')
    loaded_pilot = {}
    for arm, by_k in (pilot or {}).items():
        if arm not in SPEC:
            raise ValueError(f'unknown pilot arm {arm}')
        loaded_pilot[arm] = {int(k): load_eval(path, arm, int(k), seed, 'dev', 'dev', PILOT_DEPTHS)
                             for k, path in by_k.items()}
        for k, e in loaded_pilot[arm].items():
            match = loaded.get(arm, {}).get(k)
            if match is None or match['run']['checkpoint_sha256'] != e['run']['checkpoint_sha256']:
                raise ValueError(f'seed {seed}: pilot {arm} K={k} needs the same checkpoint as its long evaluation')
    return loaded, loaded_pilot


def check_identity(seeds_data):
    entries = [e for loaded in seeds_data for by_k in loaded.values() for e in by_k.values()]
    for key in IDENTITY_KEYS:
        values = {e['run'][key] if key in e['run'] else e['run']['training_config'].get(key) for e in entries}
        if len(values) > 1 or None in values:
            raise ValueError(f'{key} differs across entries or seeds')
    reference = cohort(entries[0]['rows'])
    for e in entries:
        if cohort(e['rows']) != reference:
            raise ValueError('evaluation cohort differs between entries')


def accuracy(rows, depths):
    return float(np.mean([float(r['correct']) for r in rows if r['d'] in depths]))


def pooled_accuracy(entries, depths):
    return float(np.mean([accuracy(e['rows'], depths) for e in entries]))


def needed_k(by_k):
    """Smallest K whose accuracy is within 1 percentage point of the best K; returns (needed, best_k, best)."""
    best = max(by_k.values())
    best_k = min(k for k, v in by_k.items() if v == best)
    needed = min(k for k, v in by_k.items() if v >= best - TOLERANCE - 1e-9)
    return needed, best_k, best


def pp(v):
    return f'{v * 100:+.1f}'


def label(arm, k):
    return LABELS[arm] if arm == 'S1' else f'{LABELS[arm]} K={k}'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=('dev-long', 'final-long'), default='dev-long')
    p.add_argument('--allow-final', action='store_true')
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    if args.split == 'final-long' and not args.allow_final:
        p.error('final-long is sealed; use --allow-final only after freezing the analysis')
    role = 'final' if args.split == 'final-long' else 'dev'
    manifest = json.loads(args.manifest.read_text())['seeds']
    seeds = list(manifest)
    loaded = [load_seed(seed, manifest[seed], args.split, role) for seed in seeds]
    data, pilots = [x[0] for x in loaded], [x[1] for x in loaded]
    check_identity(data)
    pilot_arms = {arm: sorted(by_k) for arm, by_k in pilots[0].items()}
    if any({arm: sorted(by_k) for arm, by_k in pilot.items()} != pilot_arms for pilot in pilots):
        raise ValueError('every seed needs the same pilot evaluations')
    pilot_cohorts = {json.dumps(sorted(cohort(e['rows']).items())) for pilot in pilots
                     for by_k in pilot.values() for e in by_k.values()}
    if len(pilot_cohorts) > 1:
        raise ValueError('pilot evaluation cohort differs between entries')
    ks = sorted(data[0]['RT4'])
    if any(sorted(d['RT4']) != ks for d in data) or any(sorted(d) != sorted(data[0]) for d in data):
        raise ValueError('every seed needs the same arms and K values')
    result = {'split': args.split, 'seeds': [int(s) for s in seeds], 'accuracy': {}, 'comparisons': {},
              'needed_k': {}, 'caveats': CAVEATS}
    for arm in data[0]:
        result['accuracy'][arm] = {}
        for k in sorted(data[0][arm]):
            entries = [d[arm][k] for d in data]
            result['accuracy'][arm][str(k)] = {
                'by_depth': {str(d): pooled_accuracy(entries, (d,)) for d in DEPTHS},
                'by_band': {b: pooled_accuracy(entries, depths) for b, depths in BANDS.items()},
                'per_seed_by_band': {b: [accuracy(e['rows'], depths) for e in entries]
                                     for b, depths in BANDS.items()}}
    pairs = [(f'RT K={k} minus S1', ('RT4', k), ('S1', 1), f'RT K={k}', 'S1') for k in ks]
    pairs += [(f'RT K={k} minus RT K=4', ('RT4', k), ('RT4', 4), f'RT K={k}', 'RT K=4') for k in ks if k != 4]
    for name, (la, lk), (ra, rk), left, right in pairs:
        result['comparisons'][name] = {}
        for band, depths in BANDS.items():
            pooled = pooled_comparison([d[la][lk]['rows'] for d in data], [d[ra][rk]['rows'] for d in data],
                                       depths, bootstrap=args.bootstrap)
            pooled['verdict'] = verdict(pooled).replace('X better', f'{left} better').replace(
                'Y better', f'{right} better')
            result['comparisons'][name][band] = pooled
    result['length_effect'] = {}
    for arm, pks in pilot_arms.items():
        result['length_effect'][arm] = {}
        for k in pks:
            long_e, pilot_e = [d[arm][k] for d in data], [pl[arm][k] for pl in pilots]
            diff = {str(d): pooled_accuracy(long_e, (d,)) - pooled_accuracy(pilot_e, (d,)) for d in PILOT_DEPTHS}
            diff.update({b: pooled_accuracy(long_e, BANDS[b]) - pooled_accuracy(pilot_e, BANDS[b])
                         for b in ('1-3', '4-6')})
            result['length_effect'][arm][str(k)] = diff
    for arm in ('RT4',):
        table = {'by_depth': {}, 'by_band': {}}
        for scope, keys in (('by_depth', {str(d): str(d) for d in DEPTHS}), ('by_band', {b: b for b in BANDS})):
            for key in keys:
                by_k = {k: result['accuracy'][arm][str(k)][scope][key] for k in ks}
                needed, best_k, best = needed_k(by_k)
                table[scope][key] = {'needed_k': needed, 'best_k': best_k, 'best_accuracy': best,
                                     'accuracy_at_needed_k': by_k[needed],
                                     'accuracy_by_k': {str(k): v for k, v in by_k.items()}}
        result['needed_k'][arm] = table
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / 'long_chains.json', result)
    lines = [f'# Longer chains: accuracy by depth and test-time K ({args.split}, L4, LR 3e-4)', '',
             f"Seeds: {', '.join(seeds)}. Accuracy is the seed mean, in percent.", '']
    header = '| K | ' + ' | '.join(str(d) for d in DEPTHS) + ' |'
    rule = '|---|' + '---:|' * len(DEPTHS)
    for arm, by_k in result['accuracy'].items():
        lines += [f'## {LABELS[arm] if arm == "S1" else arm}: accuracy by depth (%)', '', header, rule]
        for k, cell in by_k.items():
            lines.append(f'| {k} | ' + ' | '.join(f"{cell['by_depth'][str(d)] * 100:.1f}" for d in DEPTHS) + ' |')
        lines.append('')
    lines += ['## Pooled paired comparisons by depth band', '',
              '| Comparison | Depths | Pooled (pp) | Per seed (pp) | Seed SD (pp) | Verdict |', '|---|---|---:|---|---:|---|']
    for name, entry in result['comparisons'].items():
        for band, e in entry.items():
            per = ', '.join(pp(v) for v in e['per_seed'])
            sd = f"{e['seed_standard_deviation'] * 100:.1f}" if e['seed_standard_deviation'] is not None else 'n/a'
            lines.append(f"| {name} | {band.replace('-', ' to ')} | {pp(e['estimate'])} "
                         f"[{pp(e['ci95'][0])}, {pp(e['ci95'][1])}] | {per} | {sd} | {e['verdict']} |")
    if result['length_effect']:
        lines += ['', '## Prompt length effect: long minus pilot dev accuracy at the same depth and K (pp)', '',
                  'Same checkpoints, different graphs (48-entity versus 24-entity chains); descriptive, no interval.', '',
                  '| Arm | K | ' + ' | '.join(f'd={d}' for d in PILOT_DEPTHS) + ' | 1 to 3 | 4 to 6 |',
                  '|---|---|' + '---:|' * (len(PILOT_DEPTHS) + 2)]
        for arm, by_k in result['length_effect'].items():
            for k, diff in by_k.items():
                cells = [pp(diff[str(d)]) for d in PILOT_DEPTHS] + [pp(diff['1-3']), pp(diff['4-6'])]
                lines.append(f'| {LABELS[arm]} | {k} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Needed K (RT): smallest K within 1 pp of that depth\'s best K', '',
              '| Depths | Needed K | Best K | Best accuracy (%) | Accuracy at needed K (%) |', '|---|---:|---:|---:|---:|']
    for scope in ('by_depth', 'by_band'):
        for key, e in result['needed_k']['RT4'][scope].items():
            lines.append(f"| {key.replace('-', ' to ')} | {e['needed_k']} | {e['best_k']} | "
                         f"{e['best_accuracy'] * 100:.1f} | {e['accuracy_at_needed_k'] * 100:.1f} |")
    lines += ['', CAVEATS, '']
    (args.out / 'REPORT.md').write_text('\n'.join(lines))
    print(f'Wrote {args.out / "REPORT.md"}')


if __name__ == '__main__':
    main()
