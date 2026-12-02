"""Base-model loop report on fake result files: pooled Qwen comparisons, cross-model table, difference of differences."""
import hashlib
import json

import numpy as np
import pytest

from jevprobe.loop_analysis import pooled_comparison
from jevprobe.loop_runtime import base_model_identity
from jevprobe.loop_training import atomic_torch
from scripts import loop_base_report as report

SEEDS = ('20261019', '20261020', '20261021')
QWEN, JEV = 'qwen3.5-4b', 'jevk5'
LOOPS = {  # arm: (trained applications, gated, independent, evaluated K)
    'S1': (1, False, False, 1), 'RT4': (4, True, False, 4), 'RT8': (4, True, False, 8), 'UG4': (4, True, True, 4)}
# Probability of a correct answer by (model, arm, depth group); deterministic per question and seed.
RATES = {(QWEN, 'S1'): (.9, .5), (QWEN, 'RT4'): (.95, .8), (QWEN, 'RT8'): (.95, .85), (QWEN, 'UG4'): (.9, .7),
         (JEV, 'S1'): (.9, .6), (JEV, 'RT4'): (.95, .7), (JEV, 'RT8'): (.95, .72), (JEV, 'UG4'): (.9, .65),
         (QWEN, 'B0'): (.6, .5), (JEV, 'B0'): (.6, .52)}


def dev_rows():
    out = []
    for d in range(1, 7):
        for g in range(10):
            for i in range(2):
                out.append({'id': f'q{d}-{g}-{i}', 'graph_id': f'g{d}-{g}', 'd': d, 'label': i,
                            'prompt_sha256': f'p{d}-{g}-{i}', 'split': 'dev'})
    return out


def predictions(model, arm, seed, change=None):
    trained, far = RATES[model, arm]
    rng = np.random.default_rng([int(seed), sorted(RATES).index((model, arm))])
    rows = []
    for r in dev_rows():
        rows.append(dict(r, correct=bool(rng.random() < (trained if r['d'] <= 3 else far))))
    if change:
        change(rows)
    return rows


def provenance(model):
    repo, revision = base_model_identity(model)
    return {'base_model': repo, 'revision': revision, 'dataset_manifest_sha256': f'manifest-{model}',
            'source_sha256': f'src-{model}'}


def training_config(model, arm, seed):
    applications, gated, independent, _ = LOOPS[arm]
    return {'loop': {'region': 'L4', 'applications': applications, 'rank': 16, 'alpha': 32., 'gated': gated,
                     'independent': independent, 'activation_checkpointing': True},
            'settings': {'seed': int(seed), 'epochs': 2, 'learning_rate': 3e-4, 'effective_batch': 16,
                         'microbatch': 16, 'warmup_fraction': .05, 'clip_norm': 1.,
                         'gate_learning_rate': None if arm == 'S1' else 1e-2, 'sample_applications': None},
            'option_ids': [32, 33], 'plan_hash': f'plan-{seed}', 'train_hash': 'train', 'dev_hash': 'dev',
            'provenance': provenance(model), 'device': 'cuda:0', 'dtype': 'torch.bfloat16'}


def write_after(path, config, preds):
    path.mkdir(parents=True)
    atomic_torch(path / 'checkpoint.pt', {'schema': 1, 'kind': 'jevprobe-loop-training', 'config': config,
                                          'step': 376, 'total_updates': 376})
    (path / 'after.json').write_text(json.dumps({'metrics': {}, 'predictions': preds}))
    return path / 'after.json'


def write_eval(path, run, preds):
    path.mkdir(parents=True)
    (path / 'evaluation.json').write_text(json.dumps({'metrics': {}, 'predictions': preds, 'run': run}))
    return path / 'evaluation.json'


def build(tmp_path, *, jev_arms=('S1', 'RT4', 'RT8', 'UG4'), b0=True, mutate=None, change=None):
    """mutate(model, arm, seed, config) edits a training config; change(model, arm, seed) returns a row editor."""
    manifest = {}
    for model, arms in ((QWEN, ('S1', 'RT4', 'RT8', 'UG4')), (JEV, jev_arms)):
        section = manifest[model] = {'seeds': {}}
        for seed in SEEDS:
            entry = section['seeds'][seed] = {}
            for arm in arms:
                if arm == 'RT8':
                    continue
                config = training_config(model, arm, seed)
                if mutate:
                    mutate(model, arm, seed, config)
                preds = predictions(model, arm, seed, change and change(model, arm, seed))
                entry[arm] = str(write_after(tmp_path / model / f'{arm}-{seed}', config, preds))
            if 'RT8' in arms:
                checkpoint = (tmp_path / model / f'RT4-{seed}' / 'checkpoint.pt').read_bytes()
                config = training_config(model, 'RT8', seed)
                run = {'training_config': config, 'checkpoint_sha256': hashlib.sha256(checkpoint).hexdigest(),
                       'applications': 8, 'split': 'dev', 'microbatch': 16, 'dtype': 'bfloat16',
                       'provenance': provenance(model), 'data_sha256': 'devfile', 'loop': config['loop']}
                if mutate:  # RT8 edits apply to the evaluation run record
                    mutate(model, 'RT8', seed, run)
                preds = predictions(model, 'RT8', seed, change and change(model, 'RT8', seed))
                entry['RT8'] = str(write_eval(tmp_path / model / f'RT8-{seed}', run, preds))
        if b0:
            run = {'loop': {'region': 'L1', 'applications': 1, 'rank': 0, 'alpha': 32., 'gated': False,
                            'independent': False, 'activation_checkpointing': True},
                   'applications': 1, 'split': 'dev', 'checkpoint_sha256': None, 'microbatch': 16,
                   'dtype': 'bfloat16', 'provenance': provenance(model), 'data_sha256': 'devfile'}
            if mutate:
                mutate(model, 'B0', None, run)
            section['B0'] = str(write_eval(tmp_path / model / 'B0', run, predictions(model, 'B0', 0)))
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    return path


def run(tmp_path, **kw):
    path = build(tmp_path, **kw)
    report.main([str(path), '--out', str(tmp_path / 'out'), '--bootstrap', '200'])
    return json.loads((tmp_path / 'out' / 'base_model.json').read_text()), (tmp_path / 'out' / 'REPORT.md').read_text()


def by_seed(model, arm):
    return [predictions(model, arm, seed) for seed in SEEDS]


def test_qwen_comparisons_are_pooled_over_seeds_with_verdicts(tmp_path):
    result, text = run(tmp_path)
    assert result['seeds'] == [int(s) for s in SEEDS]
    assert list(result['qwen_comparisons']) == ['Qwen RT K=4 minus Qwen S1', 'Qwen UG4 minus Qwen S1',
                                                'Qwen RT K=8 minus Qwen RT K=4']
    for name, left, right in [('Qwen RT K=4 minus Qwen S1', 'RT4', 'S1'), ('Qwen UG4 minus Qwen S1', 'UG4', 'S1'),
                              ('Qwen RT K=8 minus Qwen RT K=4', 'RT8', 'RT4')]:
        for region, depths in (('4-6', (4, 5, 6)), ('1-3', (1, 2, 3))):
            expected = pooled_comparison(by_seed(QWEN, left), by_seed(QWEN, right), depths, bootstrap=200)
            got = result['qwen_comparisons'][name][region]
            assert got['estimate'] == pytest.approx(expected['estimate'])
            assert got['per_seed'] == pytest.approx(expected['per_seed'])
            assert ('verdict' in got) == (region == '4-6')
    assert '| Qwen RT K=4 minus Qwen S1 | 4 to 6 |' in text and '—' not in text


def test_cross_model_accuracy_table_includes_available_arms_and_b0(tmp_path):
    result, text = run(tmp_path)
    acc = result['accuracy']
    for model in (QWEN, JEV):
        for arm in ('S1', 'RT4', 'RT8', 'UG4'):
            seeds = [report.accuracy(predictions(model, arm, s), (4, 5, 6)) for s in SEEDS]
            assert acc[model][arm]['per_seed']['20261020']['4-6'] == pytest.approx(seeds[1])
            assert acc[model][arm]['mean']['4-6'] == pytest.approx(np.mean(seeds))
        assert acc[model]['B0']['mean']['1-3'] == pytest.approx(
            report.accuracy(predictions(model, 'B0', 0), (1, 2, 3)))
    assert '| B0 (untrained) |' in text and '| RT K=8 |' in text


def test_difference_of_differences_matches_a_direct_calculation(tmp_path):
    result, text = run(tmp_path)
    dd = result['difference_of_differences']
    for region, depths in (('4-6', (4, 5, 6)), ('1-3', (1, 2, 3))):
        def gain(model, seeds=SEEDS):
            per_q = {}
            for seed in seeds:
                for a, b in zip(predictions(model, 'RT4', seed), predictions(model, 'S1', seed)):
                    per_q.setdefault((a['d'], a['id']), []).append(float(a['correct']) - float(b['correct']))
            means = {k: np.mean(v) for k, v in per_q.items()}
            return np.mean([np.mean([v for (d, _), v in means.items() if d == depth]) for depth in depths])
        assert dd[region]['estimate'] == pytest.approx(gain(QWEN) - gain(JEV))
        assert dd[region]['per_seed'] == pytest.approx([gain(QWEN, [s]) - gain(JEV, [s]) for s in SEEDS])
        low, high = dd[region]['ci95']
        assert low <= dd[region]['estimate'] <= high
        assert dd[region]['components'][QWEN]['estimate'] == pytest.approx(gain(QWEN))
        assert dd[region]['components'][JEV]['estimate'] == pytest.approx(gain(JEV))
    assert 'verdict' in dd['4-6'] and 'verdict' not in dd['1-3']
    assert '(Qwen RT K=4 minus Qwen S1) minus (JevK5 RT K=4 minus JevK5 S1)' in text


def test_jevk5_arms_are_optional_beyond_s1_and_rt4_and_b0_is_optional(tmp_path):
    result, text = run(tmp_path, jev_arms=('S1', 'RT4'), b0=False)
    assert set(result['accuracy'][JEV]) == {'S1', 'RT4'} and 'B0' not in result['accuracy'][QWEN]
    assert '| UG4 |' in text and 'n/a' in text
    with pytest.raises(ValueError, match='JevK5 needs S1 and RT4'):
        run(tmp_path / 'x', jev_arms=('S1', 'UG4'))


def wrong_model(model, arm):
    def mutate(m, a, seed, config):
        if (m, a) == (model, arm):
            other = JEV if model == QWEN else QWEN
            target = config.get('provenance', config.get('training_config', {}).get('provenance'))
            target.update(provenance(other))
    return mutate


@pytest.mark.parametrize('mutate,match', [
    (wrong_model(QWEN, 'RT4'), 'base model'),  # a JevK5 checkpoint listed as Qwen
    (wrong_model(JEV, 'S1'), 'base model'),  # a Qwen checkpoint listed as JevK5
    (wrong_model(QWEN, 'B0'), 'base model'),
    (lambda m, a, s, c: c.update(dev_hash='other') if (m, a) == (JEV, 'S1') else None, 'dev_hash'),
    (lambda m, a, s, c: c.update(train_hash='other') if m == QWEN and a != 'B0' else None, 'train_hash'),
    (lambda m, a, s, c: c.update(plan_hash='other') if (m, a, s) == (QWEN, 'S1', SEEDS[0]) else None,
     'plan_hash'),
    (lambda m, a, s, c: c['settings'].update(warmup_fraction=.1) if (m, a) == (QWEN, 'UG4') else None,
     'recipe'),
    (lambda m, a, s, c: c['settings'].update(learning_rate=1e-4) if (m, a) == (QWEN, 'S1') else None, 'LR 3e-4'),
    (lambda m, a, s, c: c['settings'].update(gate_learning_rate=None) if (m, a) == (QWEN, 'RT4') else None,
     'gate learning rate'),
    (lambda m, a, s, c: c.update(checkpoint_sha256='x') if (m, a) == (QWEN, 'RT8') else None, 'same checkpoint'),
    (lambda m, a, s, c: c.update(checkpoint_sha256='x') if a == 'B0' else None, 'untrained'),
    (lambda m, a, s, c: c['loop'].update(rank=16) if (m, a) == (JEV, 'B0') else None, 'untrained'),
    (lambda m, a, s, c: c.update(data_sha256='other') if (m, a) == (JEV, 'B0') else None, 'data_sha256'),
    (lambda m, a, s, c: c['settings'].update(seed=1) if (m, a) == (QWEN, 'UG4') else None, 'seed'),
])
def test_report_rejects_inconsistent_entries(tmp_path, mutate, match):
    with pytest.raises(ValueError, match=match):
        run(tmp_path, mutate=mutate)


def test_report_rejects_different_questions_across_models(tmp_path):
    def change(model, arm, seed):
        if model == JEV and arm == 'S1':
            return lambda rows: rows[-1].update(prompt_sha256='other')
    with pytest.raises(ValueError, match='mismatch'):
        run(tmp_path, change=change)


def test_report_rejects_non_dev_predictions_and_missing_or_mismatched_seeds(tmp_path):
    def change(model, arm, seed):
        if (model, arm) == (QWEN, 'UG4'):
            return lambda rows: rows[0].update(split='final')
    with pytest.raises(ValueError, match='dev predictions'):
        run(tmp_path / 'a', change=change)
    path = build(tmp_path / 'b')
    manifest = json.loads(path.read_text())
    del manifest[JEV]['seeds'][SEEDS[0]]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='same seeds'):
        report.main([str(path), '--out', str(tmp_path / 'b' / 'out'), '--bootstrap', '10'])
    manifest = json.loads(build(tmp_path / 'c').read_text())
    del manifest[QWEN]['seeds'][SEEDS[0]]['UG4']
    (tmp_path / 'c' / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Qwen needs'):
        report.main([str(tmp_path / 'c' / 'manifest.json'), '--out', str(tmp_path / 'c' / 'out')])
