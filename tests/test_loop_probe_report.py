import importlib
import json

import pytest

from test_loop_training import CONFIRM_SPEC, effect_rows

report = importlib.import_module('scripts.loop_probe_report')


def config_for(arm, seed=20261019):
    apps, indep, gated, rank, alpha, _ = CONFIRM_SPEC[arm]
    return {'plan_hash': f'plan-{seed}', 'dev_hash': 'dev',
            'settings': {'seed': seed, 'learning_rate': 3e-4, 'gate_learning_rate': None if arm == 'S1' else 1e-2},
            'loop': {'region': 'L4', 'applications': apps, 'gated': gated, 'independent': indep,
                     'rank': rank, 'alpha': alpha}}


def context_rows(split, n_correct, n=10, cue_in_primary=False):
    rows = []
    for d in (1, 2, 3, 4):
        for q in (0, 4, 12, 24):
            for i in range(n):
                cue = q == 0 or (cue_in_primary and (d, q) == (4, 24))
                rows.append({'id': f'{d}-{q}-{i}', 'graph_id': f'g-{d}-{q}-{i}', 'prompt_sha256': f'p-{d}-{q}-{i}', 'd': d, 'off_path': q,
                             'split': split.split('-')[0], 'label': i % 2, 'correct': i < n_correct,
                             'confidence': .7, 'nll': 1., 'endpoint_cue': {'available': cue, 'prediction': None}})
    return rows


def write_eval(path, arm, k, split, preds, checkpoint, measure=False, seed=20261019):
    run = {'applications': k, 'split': split, 'microbatch': 16, 'dtype': 'bfloat16', 'data_sha256': 'data',
           'checkpoint_sha256': checkpoint, 'training_config': config_for(arm, seed), 'measure': measure}
    path.write_text(json.dumps({'predictions': preds, 'run': run,
                                'resources': {'measured': measure, 'cuda_peak_allocated_bytes': 2e9}}))
    return str(path)


def build_context(tmp_path, tag, split, *, rt8_checkpoint='rt', cue_in_primary=False):
    arms = report.CONTEXT[split]['arms']
    flips = {'S1': 3, 'RT4': 6, 'RT8': 7, 'UG4': 8}
    paths = {}
    for arm in arms:
        ck = {'RT4': 'rt', 'RT8': rt8_checkpoint}.get(arm, arm)
        preds = context_rows(split, flips[arm], cue_in_primary=cue_in_primary)
        paths[arm] = write_eval(tmp_path / f'{tag}-{arm}.json', arm, CONFIRM_SPEC[arm][5], split, preds, ck)
    manifest = tmp_path / f'{tag}.json'
    manifest.write_text(json.dumps({'seeds': {'20261019': paths}}))
    return str(manifest)


def run_context(tmp_path, tag, split, **kw):
    report.main([build_context(tmp_path, tag, split, **kw), '--mode', 'context', '--split', split,
                 '--out', str(tmp_path / tag), '--bootstrap', '20'])


def test_context_report_claims_cells_and_guards(tmp_path):
    with pytest.raises(ValueError, match='same checkpoint'):
        run_context(tmp_path, 'a', 'final-context', rt8_checkpoint='other')
    with pytest.raises(ValueError, match='endpoint cue'):
        run_context(tmp_path, 'b', 'final-context', cue_in_primary=True)
    run_context(tmp_path, 'fin', 'final-context')
    out = json.loads((tmp_path / 'fin/context_final-context.json').read_text())
    assert list(out['claims']) == ['RT K=4 minus S1', 'UG4 minus S1', 'RT K=8 minus RT K=4']
    assert out['level'] == pytest.approx(1 - .05 / 3)
    claim = out['claims']['RT K=4 minus S1']
    assert claim['estimate'] == pytest.approx(.3) and 'ci95' not in claim and claim['verdict']
    assert set(out['cells']['UG4 minus S1']) == {f'{d}/{q}' for d in (1, 2, 3, 4) for q in (0, 4, 12, 24)}
    assert out['cue']['4/24']['cue_available'] == 0 and out['cue']['1/0']['cue_available'] == 1
    assert out['accuracy']['RT8']['4/24'] == pytest.approx(.7)
    text = (tmp_path / 'fin/REPORT.md').read_text()
    assert '98.33%' in text and '—' not in text
    run_context(tmp_path, 'dev', 'dev-context')
    dev = json.loads((tmp_path / 'dev/context_dev-context.json').read_text())
    assert list(dev['claims']) == ['RT K=4 minus S1'] and dev['level'] == .95


def test_context_report_rejects_wrong_split(tmp_path):
    manifest = build_context(tmp_path, 'x', 'dev-context')
    with pytest.raises(ValueError, match='manifest needs'):
        report.main([manifest, '--mode', 'context', '--split', 'final-context', '--out', str(tmp_path / 'x'),
                     '--bootstrap', '5'])


def sweep_rows(n_correct, seconds):
    rows = effect_rows(n_correct)
    for r in rows:
        r.update(batch_seconds=seconds, batch_size=4)
    return rows


def build_sweep(tmp_path, *, measure=True, odd_checkpoint=None):
    paths = {}
    for k in report.SWEEP:
        ck = 'other' if k == odd_checkpoint else 'rt'
        paths[f'K{k}'] = write_eval(tmp_path / f'K{k}.json', 'RT4', k, 'dev', sweep_rows(3 + k // 4, .1 * k), ck,
                                    measure=measure)
    ref = {'S1': write_eval(tmp_path / 'S1.json', 'S1', 1, 'dev', sweep_rows(3, .08), 'S1', measure=measure)}
    manifest = tmp_path / 'sweep.json'
    manifest.write_text(json.dumps({'seeds': {'20261019': paths}, 'reference': ref}))
    return str(manifest)


def test_ksweep_report_accuracy_comparisons_and_timing(tmp_path):
    def run(**kw):
        report.main([build_sweep(tmp_path, **kw), '--mode', 'ksweep', '--out', str(tmp_path / 'out'),
                     '--bootstrap', '20'])
    with pytest.raises(ValueError, match='measured'):
        run(measure=False)
    with pytest.raises(ValueError, match='same checkpoint'):
        run(odd_checkpoint=12)
    run()
    out = json.loads((tmp_path / 'out/ksweep_dev.json').read_text())
    assert list(out['comparisons']) == ['K=1 minus K=4', 'K=2 minus K=4', 'K=8 minus K=4', 'K=12 minus K=4',
                                        'K=16 minus K=4']
    assert out['comparisons']['K=16 minus K=4']['4-6']['estimate'] == pytest.approx(.3)
    assert out['accuracy']['K=4']['4-6'] == pytest.approx(.4)
    assert out['timing']['RT K=16'][0]['seconds_per_question'] == pytest.approx(.4)
    assert out['timing']['S1'][0]['seconds_per_question'] == pytest.approx(.02)


def test_expected_calibration_error_known_value():
    rows = [{'confidence': .95, 'correct': True}] * 3 + [{'confidence': .95, 'correct': False}]
    assert report.expected_calibration_error(rows) == pytest.approx(abs(.75 - .95))
    assert report.expected_calibration_error([{'confidence': 1.0, 'correct': True}]) == pytest.approx(0)


def test_context_report_pools_seeds_with_seed_specific_plans(tmp_path):
    paths = {}
    for seed in (20261019, 20261020):
        paths[str(seed)] = {arm: write_eval(tmp_path / f'{seed}-{arm}.json', arm, CONFIRM_SPEC[arm][5], 'dev-context',
                                            context_rows('dev-context', 5), arm, seed=seed)
                            for arm in report.CONTEXT['dev-context']['arms']}
    manifest = tmp_path / 'two.json'
    manifest.write_text(json.dumps({'seeds': paths}))
    report.main([str(manifest), '--mode', 'context', '--split', 'dev-context', '--out', str(tmp_path / 'two'),
                 '--bootstrap', '20'])
    assert json.loads((tmp_path / 'two/context_dev-context.json').read_text())['seeds'] == [20261019, 20261020]
