"""Paired graph bootstrap, depth-restricted LR selection and learnability checks."""
from collections import defaultdict

import numpy as np

from jevprobe.loop_training import metrics

RATES = (3e-5, 1e-4, 3e-4)
EXTENDED_RATES = (3e-5, 1e-4, 3e-4, 1e-3)


def paired_difference(left, right, depths, *, bootstrap=10000, seed=20261019):
    """left minus right; graph-cluster resampling within each depth."""
    if bootstrap < 1:
        raise ValueError('bootstrap count must be positive')
    a, b = {r['id']: r for r in left}, {r['id']: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b):
        raise ValueError('paired predictions need identical, unique question IDs')
    cells = defaultdict(lambda: defaultdict(list))
    for uid, row in a.items():
        other = b[uid]
        for key in ('graph_id', 'd', 'label', 'prompt_sha256'):
            if row[key] != other[key]:
                raise ValueError(f'paired prediction mismatch at {uid}/{key}')
        if row['d'] in depths:
            cells[row['d']][row['graph_id']].append(float(row['correct']) - float(other['correct']))
    if set(cells) != set(depths):
        raise ValueError('paired comparison is missing requested depths')
    rng, estimates, draws = np.random.default_rng(seed), [], np.zeros(bootstrap)
    for depth in sorted(cells):
        groups = list(cells[depth].values())
        sums = np.array([sum(g) for g in groups], dtype=float)
        counts = np.array([len(g) for g in groups], dtype=float)
        estimates.append(float(sums.sum() / counts.sum()))
        for start in range(0, bootstrap, 512):
            size = min(512, bootstrap - start)
            indices = rng.integers(0, len(groups), (size, len(groups)))
            draws[start:start + size] += sums[indices].sum(1) / counts[indices].sum(1) / len(depths)
    return {'estimate': float(np.mean(estimates)),
            'ci95': [float(v) for v in np.quantile(draws, [.025, .975])],
            'depths': list(depths), 'bootstrap': bootstrap, 'seed': seed,
            'unit': 'named graph within depth', 'interval_scope': 'conditional on these trained checkpoints'}


def pooled_comparison(left_by_seed, right_by_seed, depths, *, bootstrap=10000):
    """Seed-averaged left minus right, with per-seed estimates and their standard deviation."""
    from copy import deepcopy
    if not left_by_seed or len(left_by_seed) != len(right_by_seed):
        raise ValueError('pooled comparison needs the same non-zero number of seeds on both sides')

    def averaged(by_seed):
        rows = deepcopy(by_seed[0])
        maps = [{r['id']: r for r in preds} for preds in by_seed]
        for row in rows:
            row['correct'] = float(np.mean([float(m[row['id']]['correct']) for m in maps]))
        return rows
    result = paired_difference(averaged(left_by_seed), averaged(right_by_seed), depths, bootstrap=bootstrap)
    per_seed = [paired_difference(a, b, depths, bootstrap=1)['estimate']
                for a, b in zip(left_by_seed, right_by_seed)]
    result['per_seed'] = per_seed
    result['seed_standard_deviation'] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None
    return result


def verdict(result):
    """Pre-specified decision table on the pooled interval and per-seed signs."""
    low, high = result['ci95']
    seeds = result['per_seed']
    if low > 0:
        return 'X better' if all(v > 0 for v in seeds) else 'X better on average, not consistent across seeds'
    if high < 0:
        return 'Y better' if all(v < 0 for v in seeds) else 'Y better on average, not consistent across seeds'
    return 'No detectable difference'


def compare_seeds(pairs, *, bootstrap=10000):
    """Primary R2 minus S1 result with question uncertainty and seed variability separate."""
    from copy import deepcopy
    if not pairs:
        raise ValueError('no paired seeds supplied')
    seeds, signature, records, fixed_by_arm = set(), None, [], {}
    for left, right in pairs:
        run_a, run_b = left['run'], right['run']
        if run_a['loop']['region'] != run_b['loop']['region']:
            raise ValueError('compare S1 and R2 within the same region')
        for arm, run in [('R2', run_a), ('S1', run_b)]:
            loop = run['loop']
            if (run['applications'], loop['gated'], loop['independent']) != (
                    2 if arm == 'R2' else 1, arm == 'R2', False):
                raise ValueError('primary comparison requires R2 K=2 versus S1 K=1')
            training = deepcopy(run['training_config'])
            if arm == 'R2':
                current_seed = training['settings']['seed']
            elif training['settings']['seed'] != current_seed:
                raise ValueError('S1/R2 training seeds do not match')
            del training['settings']['seed']
            training.pop('plan_hash', None)  # Batch order deliberately changes across training seeds.
            if arm in fixed_by_arm and fixed_by_arm[arm] != training:
                raise ValueError('replication changes configuration beyond the training seed')
            fixed_by_arm[arm] = training
        common_a, common_b = deepcopy(run_a['training_config']), deepcopy(run_b['training_config'])
        for value in (common_a, common_b):
            value['settings'].pop('learning_rate')
            value['loop'].pop('applications')
            value['loop'].pop('gated')
        if common_a != common_b:
            raise ValueError('paired arms differ beyond selected LR, gate and application count')
        if current_seed in seeds:
            raise ValueError('duplicate training seed')
        seeds.add(current_seed)
        a, b = left['predictions'], right['predictions']
        paired_difference(a, b, (1, 2, 3, 4, 5, 6), bootstrap=1)
        if any(r['split'] != run_a['split'] or r['split'] != run_b['split'] for r in a + b):
            raise ValueError('evaluation split disagrees with predictions')
        current = {r['id']: (r['graph_id'], r['d'], r['label'], r['prompt_sha256']) for r in a}
        if signature is not None and signature != current:
            raise ValueError('evaluation cohort differs between seeds')
        signature = current
        if run_a['provenance'] != run_b['provenance'] or run_a['data_sha256'] != run_b['data_sha256']:
            raise ValueError('evaluation provenance differs between paired arms')
        by_a, by_b = {r['id']: r for r in a}, {r['id']: r for r in b}
        records.append((by_a, by_b))
    means = [deepcopy(list(mapping.values())) for mapping in records[0]]
    for index in (0, 1):
        for row in means[index]:
            row['correct'] = float(np.mean([mapping[index][row['id']]['correct'] for mapping in records]))
    seed_order = [pair[0]['run']['training_config']['settings']['seed'] for pair in pairs]
    output = {'seeds': seed_order, 'n_seeds': len(seeds),
              'region': pairs[0][0]['run']['loop']['region'], 'split': pairs[0][0]['run']['split'],
              'uncertainty': 'graph bootstrap conditions on trained checkpoints; seed SD is reported separately'}
    for name, depths in [('primary', (4, 5, 6)), ('companion', (1, 2, 3)), ('one_hop', (1,))]:
        effect = paired_difference(*means, depths, bootstrap=bootstrap)
        per_seed = [paired_difference(list(a.values()), list(b.values()), depths, bootstrap=1)['estimate']
                    for a, b in records]
        effect.update(seed_effects=[{'seed': seed, 'estimate': value} for seed, value in zip(seed_order, per_seed)],
                      seed_standard_deviation=float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else None)
        output[name] = effect
    output['primary_minus_companion'] = output['primary']['estimate'] - output['companion']['estimate']
    return output


def select_rates(trials, *, bootstrap=10000, require_grid=True, grid=RATES, loop_arm='R2'):
    if loop_arm not in ('R2', 'RG'):
        raise ValueError(f'loop_arm must be R2 or RG, got {loop_arm!r}')
    grouped = defaultdict(list)
    provenance = None
    gate_rates = set()
    for trial in trials:
        c = trial['config']
        loop, settings = c['loop'], c['settings']
        if loop['rank'] <= 0 or loop['independent']:
            continue
        if loop['applications'] == 2 and loop['gated']:
            gate_lr = settings.get('gate_learning_rate')
            arm = 'R2' if gate_lr is None else 'RG'
        elif loop['applications'] == 1 and not loop['gated']:
            arm = 'S1'
        else:
            raise ValueError('unsupported selection arm')
        if arm not in ('S1', loop_arm):
            raise ValueError(f'unexpected arm {arm} for loop arm {loop_arm}')
        if arm == loop_arm:
            gate_rates.add(gate_lr)
        fixed = {k: v for k, v in c.items() if k not in ('loop', 'settings')}
        fixed['settings'] = {k: v for k, v in settings.items() if k not in ('learning_rate', 'gate_learning_rate')}
        fixed['adapter'] = {k: v for k, v in loop.items()
                            if k not in ('region', 'applications', 'gated')}
        if provenance is None:
            provenance = fixed
        elif provenance != fixed:
            raise ValueError('learning-rate trials have different provenance or training budgets')
        if any(r['split'] != 'dev' for r in trial['after'] + trial['before']):
            raise ValueError('rate selection may only use development records')
        grouped[loop['region'], arm].append(trial)
    if len(gate_rates) > 1:
        raise ValueError('loop-arm trials differ in gate learning rate')
    expected = {(r, a) for r in ('L1', 'L4') for a in ('S1', loop_arm)}
    if require_grid and set(grouped) != expected:
        raise ValueError('selection needs all four region/arm groups')
    chosen = {}
    for key, values in grouped.items():
        rates = [v['config']['settings']['learning_rate'] for v in values]
        if len(set(rates)) != len(rates) or (require_grid and set(rates) != set(grid)):
            raise ValueError('missing, duplicate or unexpected learning-rate trials')
        def score(trial):
            # Never use extrapolation-depth metrics, including for a tie break.
            m = metrics([r for r in trial['after'] if r['d'] in (1, 2, 3)])
            if any(str(d) not in m for d in (1, 2, 3)):
                raise ValueError('trained-depth development cells are missing')
            return m['trained']['nll'], trial['config']['settings']['learning_rate']
        chosen[key] = min(values, key=score)
    result = {'loop_arm': loop_arm,
              'selection_rule': 'lowest macro development NLL at depths 1..3; ties use lower LR',
              'regions': {}}
    for region in ('L1', 'L4'):
        if (region, 'S1') not in chosen or (region, loop_arm) not in chosen:
            continue
        s, r = chosen[region, 'S1'], chosen[region, loop_arm]
        learning = paired_difference(s['after'], s['before'], (1, 2, 3), bootstrap=bootstrap)
        sm, bm = metrics(s['after']), metrics(s['before'])
        row = result['regions'][region] = {
            'selected_rates': {arm: chosen[region, arm]['config']['settings']['learning_rate']
                               for arm in ('S1', loop_arm)},
            'boundary_selection': {arm: chosen[region, arm]['config']['settings']['learning_rate'] == max(grid)
                                   for arm in ('S1', loop_arm)},
            'learnability': {'passed': learning['ci95'][0] > 0 and sm['trained']['nll'] < bm['trained']['nll'],
                             'accuracy_difference': learning,
                             'nll_difference': sm['trained']['nll'] - bm['trained']['nll'],
                             'failure_interpretation': 'one-pass learning not demonstrated under this recipe'},
            'trained_depth_difference': paired_difference(r['after'], s['after'], (1, 2, 3), bootstrap=bootstrap),
            'extrapolation_difference': paired_difference(r['after'], s['after'], (4, 5, 6), bootstrap=bootstrap),
        }
        if 'gate' in r:
            gate = np.abs(np.asarray(r['gate'], dtype=float))
            row['loop_gate'] = {'mean_abs': float(gate.mean()), 'max_abs': float(gate.max())}
    return result
