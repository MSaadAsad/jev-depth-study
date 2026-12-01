import importlib
import json

import pytest

from jevprobe.loop_training import RG_GATE_LEARNING_RATE

report = importlib.import_module('scripts.loop_long_report')

KS = (1, 2, 4, 8, 12, 16)
SEEDS = (20261019, 20261020)
# correct questions out of 100 per (K) at shallow (depth <= 6) and deep (depth >= 7) depths
RT = {'shallow': {1: 70, 2: 80, 4: 90, 8: 90, 12: 89, 16: 90},
      'deep': {1: 50, 2: 55, 4: 60, 8: 75, 12: 80, 16: 79}}
S1 = {'shallow': 60, 'deep': 50}
UG = {'shallow': 85, 'deep': 52}


def n_correct(arm, k, d):
    band = 'shallow' if d <= 6 else 'deep'
    return {'S1': S1, 'UG4': UG}[arm][band] if arm != 'RT4' else RT[band][k]


def predictions(arm, k, seed, split='dev', ids='base'):
    rows = []
    shift = SEEDS.index(seed) * 7
    for d in range(1, 13):
        for i in range(100):
            rows.append({'id': f'q-{d}-{i}', 'graph_id': f'g-{d}-{i}', 'd': d, 'label': i % 2,
                         'prompt_sha256': f'p-{d}-{i}', 'split': split,
                         'correct': (i + shift) % 100 < n_correct(arm, k, d), 'confidence': .7, 'nll': 1.})
    return rows


def config(arm, seed):
    spec = {'S1': (1, False, False), 'RT4': (4, False, True), 'UG4': (4, True, True)}[arm]
    return {'plan_hash': f'plan-{seed}', 'dev_hash': 'dev',
            'settings': {'seed': seed, 'learning_rate': 3e-4,
                         'gate_learning_rate': None if arm == 'S1' else RG_GATE_LEARNING_RATE},
            'loop': {'region': 'L4', 'applications': spec[0], 'independent': spec[1], 'gated': spec[2],
                     'rank': 16, 'alpha': 32.}}


def write(tmp, arm, k, seed, **over):
    run = {'applications': k, 'split': 'dev-long', 'microbatch': 16, 'dtype': 'bfloat16',
           'data_sha256': 'data', 'identity_manifest_sha256': 'identity',
           'checkpoint_sha256': f'ck-{arm}-{seed}', 'training_config': config(arm, seed)}
    split = over.pop('row_split', 'dev')
    ids = over.pop('ids', 'base')
    run.update(over)
    path = tmp / f'{arm}-{seed}-K{k}.json'
    path.write_text(json.dumps({'run': run, 'predictions': predictions(arm, k, seed, split, ids)}))
    return str(path)


def write_pilot(tmp, arm, k, seed, **over):
    run = {'applications': k, 'split': 'dev', 'microbatch': 16, 'dtype': 'bfloat16', 'data_sha256': 'pilot-data',
           'identity_manifest_sha256': 'identity', 'checkpoint_sha256': f'ck-{arm}-{seed}',
           'training_config': config(arm, seed)}
    run.update(over)
    rows = [{'id': f'pq-{d}-{i}', 'graph_id': f'pg-{d}-{i}', 'd': d, 'label': i % 2, 'prompt_sha256': f'pp-{d}-{i}',
             'split': 'dev', 'correct': i < 95, 'confidence': .7, 'nll': 1.} for d in range(1, 7) for i in range(100)]
    path = tmp / f'pilot-{arm}-{seed}-K{k}.json'
    path.write_text(json.dumps({'run': run, 'predictions': rows}))
    return str(path)


def build(tmp, overrides=None, drop=(), pilot=False, pilot_over=None):
    overrides = overrides or {}
    seeds = {}
    for seed in SEEDS:
        entry = {'S1': {'1': write(tmp, 'S1', 1, seed, **overrides.get(('S1', 1, seed), {}))},
                 'RT4': {str(k): write(tmp, 'RT4', k, seed, **overrides.get(('RT4', k, seed), {})) for k in KS},
                 'UG4': {'4': write(tmp, 'UG4', 4, seed, **overrides.get(('UG4', 4, seed), {}))}}
        if pilot:
            entry['pilot'] = {'RT4': {'4': write_pilot(tmp, 'RT4', 4, seed, **(pilot_over or {}))}}
        for arm in drop:
            entry.pop(arm, None)
        seeds[str(seed)] = entry
    manifest = tmp / 'manifest.json'
    manifest.write_text(json.dumps({'seeds': seeds}))
    return manifest


def run(tmp, manifest, *extra):
    out = tmp / 'out'
    report.main([str(manifest), '--out', str(out), '--bootstrap', '50', *extra])
    return json.loads((out / 'long_chains.json').read_text()), (out / 'REPORT.md').read_text()


def test_accuracy_by_depth_by_k_and_bands(tmp_path):
    result, _ = run(tmp_path, build(tmp_path))
    acc = result['accuracy']
    assert acc['RT4']['8']['by_depth']['3'] == pytest.approx(.90)
    assert acc['RT4']['8']['by_depth']['9'] == pytest.approx(.75)
    assert acc['RT4']['1']['by_band']['10-12'] == pytest.approx(.50)
    assert acc['S1']['1']['by_band']['1-3'] == pytest.approx(.60)
    assert acc['UG4']['4']['by_depth']['12'] == pytest.approx(.52)
    assert set(acc['RT4']) == {str(k) for k in KS}
    assert set(acc['RT4']['4']['by_depth']) == {str(d) for d in range(1, 13)}
    assert result['seeds'] == list(SEEDS)


def test_pooled_comparisons_against_s1_and_rt4_on_all_bands(tmp_path):
    result, _ = run(tmp_path, build(tmp_path))
    c = result['comparisons']
    assert set(c) == {f'RT K={k} minus S1' for k in KS} | {f'RT K={k} minus RT K=4' for k in KS if k != 4}
    d = c['RT K=8 minus RT K=4']
    assert set(d) == {'1-3', '4-6', '7-9', '10-12'}
    assert d['7-9']['estimate'] == pytest.approx(.15) and d['1-3']['estimate'] == pytest.approx(0)
    assert d['7-9']['per_seed'] == pytest.approx([.15, .15]) and len(d['7-9']['ci95']) == 2
    assert d['7-9']['verdict'] == 'RT K=8 better'
    assert d['1-3']['verdict'] == 'No detectable difference'
    s = c['RT K=1 minus S1']
    assert s['1-3']['estimate'] == pytest.approx(.10) and s['10-12']['estimate'] == pytest.approx(0)


def test_needed_k_is_smallest_k_within_one_point_of_best(tmp_path):
    result, text = run(tmp_path, build(tmp_path))
    need = result['needed_k']['RT4']
    assert need['by_depth']['1']['needed_k'] == 4 and need['by_depth']['6']['needed_k'] == 4
    assert need['by_depth']['8']['needed_k'] == 12 and need['by_depth']['8']['best_k'] == 12
    assert need['by_depth']['8']['best_accuracy'] == pytest.approx(.80)
    assert need['by_band']['7-9']['needed_k'] == 12 and need['by_band']['1-3']['needed_k'] == 4
    assert 'needed k' in text.lower() and '—' not in text and '–' not in text


def test_tolerance_is_inclusive_at_exactly_one_point():
    assert report.needed_k({1: .79, 2: .80}) == (1, 2, .80)
    assert report.needed_k({1: .78, 2: .80}) == (2, 2, .80)
    assert report.needed_k({4: .5, 8: .5}) == (4, 4, .5)


@pytest.mark.parametrize('label,overrides,match', [
    ('wrong k in run', {('RT4', 8, 20261019): {'applications': 4}}, 'K=8'),
    ('wrong split', {('RT4', 2, 20261019): {'split': 'dev'}}, 'dev-long'),
    ('rows from final', {('RT4', 2, 20261019): {'row_split': 'final'}}, 'role'),
    ('other checkpoint across k', {('RT4', 12, 20261020): {'checkpoint_sha256': 'x'}}, 'same checkpoint'),
    ('other data', {('S1', 1, 20261020): {'data_sha256': 'y'}}, 'data_sha256'),
    ('no identity', {('S1', 1, 20261020): {'identity_manifest_sha256': 'z'}}, 'identity'),
    ('microbatch', {('UG4', 4, 20261019): {'microbatch': 1}}, 'microbatch'),
    ('bad seed', {('RT4', 1, 20261020): {'training_config': config('RT4', 5)}}, 'seed'),
    ('ungated rt', {('RT4', 1, 20261019): {'training_config': config('S1', 20261019)}}, 'RT4'),
    ('not independent ug', {('UG4', 4, 20261019): {'training_config': config('RT4', 20261019)}}, 'UG4'),
    ('no checkpoint', {('RT4', 4, 20261019): {'checkpoint_sha256': None}}, 'checkpoint'),
])
def test_identity_and_configuration_guards(tmp_path, label, overrides, match):
    with pytest.raises(ValueError, match=match):
        run(tmp_path, build(tmp_path, overrides))


def test_cohort_must_match_and_arms_must_be_present(tmp_path):
    manifest = build(tmp_path)
    path = tmp_path / 'RT4-20261019-K2.json'
    data = json.loads(path.read_text())
    data['predictions'][5]['prompt_sha256'] = 'changed'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='cohort'):
        run(tmp_path, manifest)
    with pytest.raises(ValueError, match='S1'):
        run(tmp_path, build(tmp_path, drop=('S1',)))


def test_missing_depth_is_refused(tmp_path):
    manifest = build(tmp_path)
    for path in tmp_path.glob('*-K*.json'):
        data = json.loads(path.read_text())
        data['predictions'] = [r for r in data['predictions'] if r['d'] != 12]
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='depths 1 to 12'):
        run(tmp_path, manifest)


def test_final_long_needs_allow_final(tmp_path):
    manifest = build(tmp_path)
    with pytest.raises(SystemExit):
        report.main([str(manifest), '--out', str(tmp_path / 'f'), '--split', 'final-long'])


def test_report_text_has_tables_and_no_dashes_for_prose(tmp_path):
    _, text = run(tmp_path, build(tmp_path))
    assert '| K |' in text and 'RT K=8 minus RT K=4' in text and 'Seed SD' in text
    assert '—' not in text


def test_length_effect_compares_long_with_pilot_at_matching_depth_and_k(tmp_path):
    result, text = run(tmp_path, build(tmp_path, pilot=True))
    effect = result['length_effect']['RT4']['4']
    assert effect['1'] == pytest.approx(.90 - .95) and effect['6'] == pytest.approx(.90 - .95)
    assert effect['1-3'] == pytest.approx(-.05) and 'Prompt length effect' in text
    with pytest.raises(ValueError, match='same checkpoint'):
        run(tmp_path, build(tmp_path, pilot=True, pilot_over={'checkpoint_sha256': 'other'}))
    with pytest.raises(ValueError, match='split'):
        run(tmp_path, build(tmp_path, pilot=True, pilot_over={'split': 'dev-long'}))
    plain, _ = run(tmp_path, build(tmp_path))
    assert plain['length_effect'] == {}
