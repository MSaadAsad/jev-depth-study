import hashlib
from copy import deepcopy
from dataclasses import replace
import importlib
import json
import math

import pytest
import torch

from jevprobe.loop_analysis import (EXTENDED_RATES, RATES, compare_seeds, paired_difference, pooled_comparison,
                                    select_rates, verdict)
from jevprobe.loop_runtime import loop_config
from jevprobe.loop_training import TrainSettings, application_schedule, batch_plan, fit, read_checkpoint
from jevprobe.looped import LoopConfig, LoopedDecision
from test_looped import tiny


def toy_rows(role):
    return [{'id': f'{role}-{d}-{i}', 'graph_id': f'{role}-graph-{d}-{i}',
             'split': role, 'd': d, 'label': i % 2, 'input_ids': [1, 2, 3, 4 + i],
             'n_tokens': 4, 'prompt_sha256': f'{role}-{d}-{i}'}
            for d in (1, 2, 3) for i in range(2)]


def make_loop(initial=None):
    m = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=2, alpha=4))
    if initial is not None:
        m.load_adapter_state(initial)
    return m


def test_exact_resume_and_last_partial_accumulation(tmp_path, monkeypatch):
    a = make_loop()
    initial = a.adapter_state()
    b, c = make_loop(initial), make_loop(initial)
    settings = TrainSettings(seed=123, epochs=2, effective_batch=4, microbatch=1)
    train, dev = toy_rows('train'), toy_rows('dev')
    assert len(batch_plan(train, settings)) == 4
    assert sorted(len(v) for v in batch_plan(train, settings)) == [2, 2, 4, 4]
    fit(a, train, dev, tmp_path / 'full', settings, provenance={'test': 1})
    paused = fit(b, train, dev, tmp_path / 'resume', settings, provenance={'test': 1}, stop_after_updates=1)
    assert not paused['complete'] and paused['updates'] == 1
    original = c.forward
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        if c.training:
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt('interrupt a partially accumulated update')
        return original(*args, **kwargs)
    monkeypatch.setattr(c, 'forward', interrupted)
    checkpoint_before = (tmp_path / 'resume/checkpoint.pt').read_bytes()
    with pytest.raises(KeyboardInterrupt):
        fit(c, train, dev, tmp_path / 'resume', settings, provenance={'test': 1})
    assert (tmp_path / 'resume/checkpoint.pt').read_bytes() == checkpoint_before
    c = make_loop(initial)
    fit(c, train, dev, tmp_path / 'resume', settings, provenance={'test': 1})
    for name, value in a.adapter_state().items():
        torch.testing.assert_close(value, c.adapter_state()[name], atol=0, rtol=0)
    complete = read_checkpoint(tmp_path / 'resume/checkpoint.pt')
    assert complete['step'] == complete['scheduler']['last_epoch'] == 4
    assert json.loads((tmp_path / 'resume/status.json').read_text())['state'] == 'complete'
    assert torch.isfinite(complete['adapter']['gate']).all()
    with pytest.raises(ValueError, match='provenance'):
        fit(make_loop(initial), train, dev, tmp_path / 'resume', settings, provenance={'test': 2})
    with pytest.raises(ValueError, match='depths 1..3'):
        fit(make_loop(initial), [dict(train[0], d=4)], dev, tmp_path / 'bad', settings, provenance={})


def test_microbatch_accumulation_matches_full_effective_batch(tmp_path):
    a = make_loop()
    b = make_loop(a.adapter_state())
    settings = TrainSettings(seed=12, epochs=1, effective_batch=4, microbatch=1)
    train, dev = toy_rows('train'), toy_rows('dev')
    fit(a, train, dev, tmp_path / 'micro1', settings, provenance={})
    fit(b, train, dev, tmp_path / 'micro4', replace(settings, microbatch=4), provenance={})
    for name, value in a.adapter_state().items():
        torch.testing.assert_close(value, b.adapter_state()[name], atol=2e-6, rtol=2e-4)


def predictions(split='dev'):
    return [{'id': f'{d}-{i}', 'graph_id': f'g-{d}-{i}', 'prompt_sha256': f'p-{d}-{i}',
             'd': d, 'label': i % 2, 'split': split, 'correct': i == 0, 'confidence': .7,
             'nll': 1.} for d in range(1, 7) for i in range(2)]


def trial(region, arm, lr, gate_lr=None):
    from dataclasses import asdict
    loop = loop_config('R2' if arm == 'RG' else arm, region)
    settings = TrainSettings(learning_rate=lr, gate_learning_rate=(gate_lr or 1e-2) if arm == 'RG' else None)
    return {'config': {'loop': asdict(loop),
                       'settings': asdict(settings), 'provenance': {'same': True},
                       'train_hash': 'a', 'dev_hash': 'b'},
            'before': predictions(), 'after': predictions()}


def test_rate_selection_never_uses_extrapolation_and_requires_complete_search():
    trials = [trial(region, arm, rate) for region in ('L1', 'L4')
              for arm in ('S1', 'R2') for rate in RATES]
    for t in trials:
        lr = t['config']['settings']['learning_rate']
        for r in t['after']:
            r['nll'] = (.1 if lr == 1e-4 else .5) if r['d'] <= 3 else (0 if lr == 3e-4 else 100)
    selected = select_rates(trials, bootstrap=100)
    assert all(row['selected_rates'] == {'S1': 1e-4, 'R2': 1e-4}
               for row in selected['regions'].values())
    poisoned = deepcopy(trials)
    for t in poisoned:
        for r in t['after']:
            if r['d'] > 3:
                r['nll'] = 1000 - r['nll']
    assert {k: v['selected_rates'] for k, v in select_rates(poisoned, bootstrap=100)['regions'].items()} == {
        k: v['selected_rates'] for k, v in selected['regions'].items()}
    with pytest.raises(ValueError, match='learning-rate trials'):
        select_rates(trials[:-1], bootstrap=10)
    trials[0]['after'][0]['split'] = 'final'
    with pytest.raises(ValueError, match='development'):
        select_rates(trials, bootstrap=10)


def test_followup_selection_uses_extended_grid_and_rg_arm():
    trials = [trial(r, a, lr) for r in ('L1', 'L4') for a in ('S1', 'RG') for lr in EXTENDED_RATES]
    for t in trials:
        lr = t['config']['settings']['learning_rate']
        for row in t['after']:
            row['nll'] = (.1 if lr == 1e-3 else .5) if row['d'] <= 3 else 9.
    for t in trials:
        t['gate'] = [0.5, -1.0]
    out = select_rates(trials, bootstrap=50, grid=EXTENDED_RATES, loop_arm='RG')
    assert out['loop_arm'] == 'RG'
    for row in out['regions'].values():
        assert row['selected_rates'] == {'S1': 1e-3, 'RG': 1e-3}
        assert row['boundary_selection'] == {'S1': True, 'RG': True}
        assert row['loop_gate'] == {'mean_abs': .75, 'max_abs': 1.0}
    with pytest.raises(ValueError, match='learning-rate trials'):
        select_rates([t for t in trials if t['config']['settings']['learning_rate'] != 1e-3],
                     bootstrap=10, grid=EXTENDED_RATES, loop_arm='RG')
    with pytest.raises(ValueError, match='unexpected arm'):
        select_rates(trials + [trial('L1', 'R2', 1e-3)], bootstrap=10, grid=EXTENDED_RATES, loop_arm='RG')
    mixed = deepcopy(trials)
    mixed[-1]['config']['settings']['gate_learning_rate'] = 3e-2
    with pytest.raises(ValueError, match='gate learning rate'):
        select_rates(mixed, bootstrap=10, grid=EXTENDED_RATES, loop_arm='RG')


def test_pilot_selection_accepts_settings_without_gate_key():
    trials = [trial(r, a, lr) for r in ('L1', 'L4') for a in ('S1', 'R2') for lr in RATES]
    for t in trials:
        t['config']['settings'].pop('gate_learning_rate')
    out = select_rates(trials, bootstrap=20)
    assert set(out['regions']['L1']['selected_rates']) == {'S1', 'R2'}


def test_paired_comparison_validates_identity_and_reports_known_effect():
    base = predictions()
    better = deepcopy(base)
    for r in better:
        if r['d'] > 3:
            r['correct'] = True
    e = paired_difference(better, base, (4, 5, 6), bootstrap=100)
    assert e['estimate'] == .5
    assert e['ci95'][0] >= 0
    better[0]['label'] = 1 - better[0]['label']
    with pytest.raises(ValueError, match='mismatch'):
        paired_difference(better, base, (4, 5, 6), bootstrap=100)


@pytest.mark.parametrize('script,args', [
    ('scripts.prepare_loop_data', []), ('scripts.train_loop', []),
    ('scripts.train_loop', ['--matrix']), ('scripts.evaluate_loop', []),
    ('scripts.check_loop_training', []),
])
def test_cli_defaults_are_plan_only(script, args, monkeypatch, capsys):
    module = importlib.import_module(script)
    if hasattr(module, 'load_loop'):
        monkeypatch.setattr(module, 'load_loop', lambda *a, **kw: pytest.fail('loaded pretrained weights'))
    module.main(args)
    output = json.loads(capsys.readouterr().out)
    assert len(output) == 12 if isinstance(output, list) else 'plan only' in output['action']


@pytest.mark.parametrize('k', ['3', '8'])
def test_evaluate_cli_accepts_k8_plan_only(k, capsys):
    module = importlib.import_module('scripts.evaluate_loop')
    module.main(['--applications', k])
    output = json.loads(capsys.readouterr().out)
    assert output['applications'] == int(k)


def test_final_guard_happens_before_dataset_or_model_loading(monkeypatch):
    from jevprobe import loop_runtime
    from scripts import evaluate_loop
    monkeypatch.setattr(loop_runtime.Path, 'read_text', lambda *a, **k: pytest.fail('opened sealed data'))
    with pytest.raises(ValueError, match='sealed'):
        loop_runtime.read_prepared('does-not-exist', 'final')
    with pytest.raises(SystemExit):
        evaluate_loop.main(['--split', 'final'])


def test_paired_seed_mean_keeps_training_variability_separate():
    from dataclasses import asdict
    pairs = []
    for seed in (1, 2):
        results = []
        for arm in ('R2', 'S1'):
            config = trial('L1', arm, 3e-5)['config']
            config['settings']['seed'] = seed
            config['plan_hash'] = f'order-{seed}'
            config['loop'] = asdict(loop_config(arm, 'L1'))
            rows = predictions()
            if arm == 'R2':
                for row in rows:
                    if row['d'] >= 4:
                        row['correct'] = seed == 1
            results.append({'run': {'training_config': config, 'loop': config['loop'],
                                    'applications': 2 if arm == 'R2' else 1, 'split': 'dev',
                                    'provenance': {'same': True}, 'data_sha256': 'same'},
                            'predictions': rows})
        pairs.append(tuple(results))
    result = compare_seeds(pairs, bootstrap=100)
    assert result['primary']['estimate'] == 0
    assert result['primary']['seed_standard_deviation'] == pytest.approx(2 ** -.5)
    assert result['companion']['estimate'] == 0
    with pytest.raises(ValueError, match='duplicate training seed'):
        compare_seeds([pairs[0], pairs[0]], bootstrap=10)


def test_completed_training_cli_does_not_load_weights(tmp_path, monkeypatch, capsys):
    from scripts import train_loop
    from jevprobe.loop_training import atomic_torch, training_config
    out = tmp_path / 'complete'; out.mkdir()
    rows, dev = toy_rows('train'), toy_rows('dev')
    manifest = {'option_ids': [10, 11]}
    cfg = training_config(loop_config('R2', 'L1'), [10, 11], rows, dev, TrainSettings(),
                          {'test': 1}, torch.device('cpu'), torch.float32)
    atomic_torch(out / 'checkpoint.pt', {'schema': 1, 'kind': 'jevprobe-loop-training',
                                        'config': cfg, 'step': 2, 'total_updates': 2})
    (out / 'after.json').write_text('{}')
    monkeypatch.setattr(train_loop, 'read_prepared', lambda path, split, **kw: (rows if split == 'train' else dev, manifest))
    monkeypatch.setattr(train_loop, 'provenance', lambda *a, **kw: {'test': 1})
    monkeypatch.setattr(train_loop, 'load_loop', lambda *a, **kw: pytest.fail('loaded completed pretrained model'))
    train_loop.main(['--execute', '--device', 'cpu', '--dtype', 'float32', '--out', str(out)])
    assert 'already complete' in capsys.readouterr().out


def test_gate_learning_rate_gets_own_group_and_moves_gate_faster(tmp_path):
    a = make_loop(); init = a.adapter_state(); b = make_loop(init)
    base = TrainSettings(seed=5, epochs=1, effective_batch=4, microbatch=4, learning_rate=1e-4)
    train, dev = toy_rows('train'), toy_rows('dev')
    fit(a, train, dev, tmp_path / 'same', base, provenance={})
    fit(b, train, dev, tmp_path / 'fast', replace(base, gate_learning_rate=1e-2), provenance={})
    groups = read_checkpoint(tmp_path / 'fast/checkpoint.pt')['optimizer']['param_groups']
    assert sorted(g['initial_lr'] for g in groups) == [1e-4, 1e-2]
    assert [len(g['params']) for g in groups if g['initial_lr'] == 1e-2] == [1]
    assert len(read_checkpoint(tmp_path / 'same/checkpoint.pt')['optimizer']['param_groups']) == 1
    assert b.gate.abs().max() > 10 * a.gate.abs().max() > 0


def test_gate_learning_rate_validation(tmp_path):
    for bad in (0., -1e-2, float('nan')):
        with pytest.raises(ValueError):
            TrainSettings(gate_learning_rate=bad)
    s1 = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=2, alpha=4, applications=1, gated=False))
    with pytest.raises(ValueError, match='gate'):
        fit(s1, toy_rows('train'), toy_rows('dev'), tmp_path / 's1',
            TrainSettings(effective_batch=4, microbatch=4, gate_learning_rate=1e-2), provenance={})


def test_resume_with_gate_group_matches_uninterrupted(tmp_path):
    a = make_loop(); init = a.adapter_state(); b = make_loop(init)
    s = TrainSettings(seed=9, epochs=2, effective_batch=4, microbatch=1, gate_learning_rate=1e-2)
    train, dev = toy_rows('train'), toy_rows('dev')
    fit(a, train, dev, tmp_path / 'full', s, provenance={})
    fit(b, train, dev, tmp_path / 'res', s, provenance={}, stop_after_updates=1)
    c = make_loop(init); fit(c, train, dev, tmp_path / 'res', s, provenance={})
    for k, v in a.adapter_state().items():
        torch.testing.assert_close(v, c.adapter_state()[k], atol=0, rtol=0)


def test_train_cli_rg_plan_and_followup_matrix(capsys):
    train_loop = importlib.import_module('scripts.train_loop')
    train_loop.main(['--arm', 'RG', '--region', 'L4', '--lr', '1e-3', '--microbatch', '16',
                     '--out-root', 'runs/loop-followup'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['training']['gate_learning_rate'] == 1e-2 and plan['training']['learning_rate'] == 1e-3
    assert plan['loop']['gated'] and plan['loop']['applications'] == 2
    assert plan['out'] == 'runs/loop-followup/RG-L4-lr0.001-seed20261019'
    train_loop.main(['--arm', 'S1', '--region', 'L1', '--lr', '3e-4'])
    s1 = json.loads(capsys.readouterr().out)
    assert s1['training']['gate_learning_rate'] is None and s1['out'].startswith('runs/loop-pilot/')
    train_loop.main(['--matrix', '--followup'])
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 16 and {r['arm'] for r in rows} == {'S1', 'RG'}
    assert {r['lr'] for r in rows} == set(EXTENDED_RATES)
    train_loop.main(['--matrix'])
    assert len(json.loads(capsys.readouterr().out)) == 12


def test_report_cli_followup_marks_rg_and_boundary(tmp_path):
    report_loop = importlib.import_module('scripts.report_loop')
    dirs = []
    for region in ('L1', 'L4'):
        for arm in ('S1', 'RG'):
            for lr in EXTENDED_RATES:
                t = trial(region, arm, lr)
                for row in t['after']:
                    row['nll'] = (.1 if lr == 1e-3 else .5) if row['d'] <= 3 else 9.
                d = tmp_path / f'{arm}-{region}-{lr:g}'
                d.mkdir()
                (d / 'status.json').write_text(json.dumps({'state': 'complete'}))
                (d / 'before.json').write_text(json.dumps({'predictions': t['before']}))
                (d / 'after.json').write_text(json.dumps({'predictions': t['after']}))
                adapter = {'gate': torch.tensor([.5, -1.])} if arm == 'RG' else {}
                torch.save({'schema': 1, 'kind': 'jevprobe-loop-training',
                            'config': t['config'], 'adapter': adapter}, d / 'checkpoint.pt')
                dirs.append(str(d))
    report_loop.main([*dirs, '--out', str(tmp_path / 'rep'), '--bootstrap', '20', '--followup'])
    text = (tmp_path / 'rep/REPORT.md').read_text()
    assert '| RG LR |' in text and 'RG minus S1' in text and 'boundary' in text
    assert '0.75 / 1 |' in text
    assert '—' not in text


def test_k_ablation_pairs_against_k2_and_rejects_mixed_checkpoints(tmp_path):
    k_ablation = importlib.import_module('scripts.k_ablation')

    def write(name, k, sha, correct, dtype='float32'):
        preds = predictions()
        for r in preds:
            r['correct'] = correct(r)
        path = tmp_path / name
        run = {'applications': k, 'checkpoint_sha256': sha, 'split': 'dev', 'dtype': dtype,
               'measure': f'm{k}', 'training_config': {'loop': {'region': 'L1', 'applications': 2},
                                                       'settings': {'learning_rate': 3e-4, 'gate_learning_rate': 1e-2}}}
        path.write_text(json.dumps({'predictions': preds, 'run': run}))
        return str(path)
    k2 = write('k2.json', 2, 'x', lambda r: r['d'] <= 3)
    k1 = write('k1.json', 1, 'x', lambda r: True)
    k_ablation.main([k1, k2, '--out', str(tmp_path / 'out'), '--bootstrap', '20'])
    result = json.loads((tmp_path / 'out/k_ablation.json').read_text())
    assert result['1']['extrapolation']['estimate'] == 1.0
    assert result['1']['trained']['estimate'] == 0.0
    assert '—' not in (tmp_path / 'out/REPORT.md').read_text()
    other = write('k4.json', 4, 'y', lambda r: True)
    with pytest.raises(ValueError, match='checkpoint'):
        k_ablation.main([k2, other, '--out', str(tmp_path / 'bad')])
    assert 'Checkpoint sha256: x' in (tmp_path / 'out/REPORT.md').read_text()
    assert 'gate_learning_rate 0.01' in (tmp_path / 'out/REPORT.md').read_text()
    assert json.loads((tmp_path / 'out/k_ablation.json').read_text())['checkpoint']['checkpoint_sha256'] == 'x'
    with pytest.raises(ValueError, match='dtype'):
        k_ablation.main([k2, write('kd.json', 1, 'x', lambda r: True, dtype='bfloat16'), '--out', str(tmp_path / 'bad2')])
    with pytest.raises(ValueError, match='checkpoint'):
        k_ablation.main([write('n2.json', 2, None, lambda r: True), write('n1.json', 1, None, lambda r: True),
                         '--out', str(tmp_path / 'bad3')])


def test_select_rates_rejects_unknown_loop_arm():
    with pytest.raises(ValueError, match='loop_arm'):
        select_rates([], loop_arm='S1')


def test_history_records_gate_trajectory(tmp_path):
    settings = TrainSettings(seed=1, epochs=1, effective_batch=2, microbatch=1)
    gated = make_loop()
    with torch.no_grad():
        gated.gate.copy_(torch.linspace(-1, 1, gated.gate.numel()))
    fit(gated, toy_rows('train'), toy_rows('dev'), tmp_path / 'g', settings, provenance={'t': 1})
    hist = read_checkpoint(tmp_path / 'g/checkpoint.pt')['history']
    assert hist and gated.gate is not None
    for h in hist:
        assert all(math.isfinite(h[k]) for k in ('gate_norm', 'gate_mean_abs', 'gate_max_abs'))
        assert h['gate_max_abs'] >= h['gate_mean_abs'] >= 0
    s1 = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=2, alpha=4, applications=1, gated=False))
    fit(s1, toy_rows('train'), toy_rows('dev'), tmp_path / 's', settings, provenance={'t': 1})
    for h in read_checkpoint(tmp_path / 's/checkpoint.pt')['history']:
        assert h['gate_norm'] is None and h['gate_mean_abs'] is None and h['gate_max_abs'] is None


def test_application_schedule_deterministic_and_in_set():
    s = TrainSettings(seed=5, sample_applications=(1, 2, 3, 4))
    a = application_schedule(s, 200)
    assert a == application_schedule(s, 200) and len(a) == 200
    assert set(a) == {1, 2, 3, 4}
    assert application_schedule(replace(s, seed=6), 200) != a
    assert application_schedule(TrainSettings(seed=5), 200) is None


def test_sampler_does_not_change_batch_plan():
    s = TrainSettings(seed=7, epochs=2, effective_batch=4)
    rows = toy_rows('train')
    assert batch_plan(rows, s) == batch_plan(rows, replace(s, sample_applications=(1, 2, 3, 4)))


def test_fit_records_sampled_applications(tmp_path):
    s = TrainSettings(seed=3, epochs=2, effective_batch=2, microbatch=1, gate_learning_rate=1e-2,
                      sample_applications=(1, 2, 3, 4))
    m = make_loop()
    fit(m, toy_rows('train'), toy_rows('dev'), tmp_path, s, provenance={})
    hist = read_checkpoint(tmp_path / 'checkpoint.pt')['history']
    assert [h['applications'] for h in hist] == application_schedule(s, len(hist))
    assert len(hist) == len(batch_plan(toy_rows('train'), s))


def test_sampled_resume_matches_uninterrupted(tmp_path):
    a = make_loop(); init = a.adapter_state(); b = make_loop(init)
    s = TrainSettings(seed=9, epochs=2, effective_batch=2, microbatch=1, gate_learning_rate=1e-2,
                      sample_applications=(1, 2, 3, 4))
    train, dev = toy_rows('train'), toy_rows('dev')
    fit(a, train, dev, tmp_path / 'full', s, provenance={})
    fit(b, train, dev, tmp_path / 'res', s, provenance={}, stop_after_updates=2)
    c = make_loop(init); fit(c, train, dev, tmp_path / 'res', s, provenance={})
    for k, v in a.adapter_state().items():
        torch.testing.assert_close(v, c.adapter_state()[k], atol=0, rtol=0)
    ha = read_checkpoint(tmp_path / 'full/checkpoint.pt')['history']
    hc = read_checkpoint(tmp_path / 'res/checkpoint.pt')['history']
    assert [h['applications'] for h in ha] == [h['applications'] for h in hc]


def test_sampler_rejects_independent_or_ungated(tmp_path):
    s = TrainSettings(seed=1, epochs=1, effective_batch=2, sample_applications=(1, 2))
    independent = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=2, alpha=4, applications=2, independent=True))
    ungated = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=2, alpha=4, gated=False))
    for i, m in enumerate((independent, ungated)):
        with pytest.raises(ValueError, match='shared, gated loop'):
            fit(m, toy_rows('train'), toy_rows('dev'), tmp_path / str(i), s, provenance={})


def test_sample_applications_validation():
    for bad in ((), (0,), (2, 2), (1.5,), (True,)):
        with pytest.raises(ValueError):
            TrainSettings(sample_applications=bad)


def test_train_cli_ug4_and_rk_plans(capsys):
    train_loop = importlib.import_module('scripts.train_loop')
    train_loop.main(['--arm', 'UG4', '--region', 'L4', '--lr', '3e-4', '--seed', '20261020'])
    ug4 = json.loads(capsys.readouterr().out)
    assert ug4['loop']['applications'] == 4 and ug4['loop']['independent'] is True
    assert ug4['training']['gate_learning_rate'] == 0.01 and ug4['training']['sample_applications'] is None
    assert ug4['out'].endswith('UG4-L4-lr0.0003-seed20261020')
    train_loop.main(['--arm', 'RK', '--region', 'L4', '--lr', '3e-4', '--seed', '20261020'])
    rk = json.loads(capsys.readouterr().out)
    assert rk['loop']['applications'] == 2 and rk['loop']['independent'] is False
    assert rk['training']['sample_applications'] == [1, 2, 3, 4] and rk['training']['gate_learning_rate'] == 0.01
    assert rk['out'].endswith('RK-L4-lr0.0003-seed20261020')


def effect_rows(n_flip, n=10):
    """Ten questions per depth; the first n_flip are correct, the rest wrong."""
    return [{'id': f'{d}-{i}', 'graph_id': f'g-{d}-{i}', 'prompt_sha256': f'p-{d}-{i}', 'd': d,
             'label': i % 2, 'split': 'dev', 'correct': i < n_flip, 'confidence': .7, 'nll': 1.}
            for d in range(1, 7) for i in range(n)]


def test_pooled_comparison_matches_single_seed_and_averages():
    one = pooled_comparison([effect_rows(5)], [effect_rows(3)], (4, 5, 6), bootstrap=50)
    direct = paired_difference(effect_rows(5), effect_rows(3), (4, 5, 6), bootstrap=50)
    assert one['estimate'] == direct['estimate'] and one['per_seed'] == [one['estimate']]
    assert one['seed_standard_deviation'] is None
    two = pooled_comparison([effect_rows(5), effect_rows(7)], [effect_rows(3), effect_rows(3)],
                            (4, 5, 6), bootstrap=50)
    assert two['per_seed'] == pytest.approx([0.2, 0.4])
    assert two['estimate'] == pytest.approx(0.3)
    assert two['seed_standard_deviation'] == pytest.approx(math.sqrt(0.02))
    with pytest.raises(ValueError):
        pooled_comparison([effect_rows(5)], [], (4, 5, 6))


def test_verdict_table():
    assert verdict({'ci95': [.01, .2], 'per_seed': [.1, .2, .3]}) == 'X better'
    assert verdict({'ci95': [.01, .2], 'per_seed': [.1, 0.0, .3]}) == 'X better on average, not consistent across seeds'
    assert verdict({'ci95': [-.1, .2], 'per_seed': [.1, .2, .3]}) == 'No detectable difference'
    assert verdict({'ci95': [-.2, -.01], 'per_seed': [-.1, -.2, -.3]}) == 'Y better'
    assert verdict({'ci95': [-.2, -.01], 'per_seed': [-.1, 0.0, -.3]}) == 'Y better on average, not consistent across seeds'
    assert verdict({'ci95': [0.0, .05], 'per_seed': [.1, .2, .3]}) == 'No detectable difference'


def test_control_report_rejects_mismatched_plan_and_wrong_k(tmp_path):
    report = importlib.import_module('scripts.loop_control_report')
    spec = {'S1': (1, False, False, None, 1), 'RG4': (2, True, False, None, 4),
            'RG8': (2, True, False, None, 8), 'UG4': (4, True, True, None, 4),
            'RK2': (2, True, False, [1, 2, 3, 4], 2), 'RK4': (2, True, False, [1, 2, 3, 4], 4),
            'RK8': (2, True, False, [1, 2, 3, 4], 8)}

    def build(tag, plan='plan', rg8_k=8, rg8_apps=None, gate_lr=1e-2, drop_plan=False, microbatch=16,
              step=10, before=False):
        paths = {}
        for arm, (apps, gated, indep, sampler, k) in spec.items():
            settings = {'seed': 20261019, 'learning_rate': 3e-4,
                        'gate_learning_rate': None if arm == 'S1' else gate_lr}
            if sampler is not None:
                settings['sample_applications'] = sampler
            apps = rg8_apps if (arm == 'RG8' and rg8_apps) else apps
            preds = effect_rows(5 if arm.startswith('RK') else 3)
            config = {'plan_hash': 'other' if (arm == 'UG4' and plan != 'plan') else plan,
                      'dev_hash': 'dev', 'settings': settings,
                      'loop': {'region': 'L4', 'applications': apps, 'gated': gated,
                               'independent': indep, 'rank': 16, 'alpha': 32}}
            if drop_plan and arm == 'RK2':
                del config['plan_hash']
            if arm in ('S1', 'UG4'):  # training after.json: no run, K comes from the checkpoint config
                folder = tmp_path / f'{tag}-{arm}'
                folder.mkdir()
                torch.save({'schema': 1, 'kind': 'jevprobe-loop-training', 'step': step, 'total_updates': 10,
                            'config': config}, folder / 'checkpoint.pt')
                name = 'before.json' if before and arm == 'UG4' else 'after.json'
                (folder / name).write_text(json.dumps({'predictions': preds}))
                paths[arm] = str(folder / name)
                continue
            run = {'applications': rg8_k if arm == 'RG8' else k, 'split': 'dev', 'microbatch': 16,
                   'dtype': 'bfloat16', 'data_sha256': 'data', 'checkpoint_sha256': 'ck', 'training_config': config}
            if arm == 'RK2':
                run['microbatch'] = microbatch
            path = tmp_path / f'{tag}-{arm}.json'
            path.write_text(json.dumps({'predictions': preds, 'run': run}))
            paths[arm] = str(path)
        manifest = tmp_path / f'{tag}.json'
        manifest.write_text(json.dumps({'seeds': {'20261019': paths}}))
        return str(manifest)

    def run(tag, **kw):
        report.main([build(tag, **kw), '--out', str(tmp_path / tag), '--bootstrap', '20'])
    with pytest.raises(ValueError, match='plan_hash'):
        run('a', plan='x')
    with pytest.raises(ValueError, match='RG8'):
        run('d', rg8_apps=4)
    with pytest.raises(ValueError, match='RG8'):
        run('b', rg8_k=4)
    with pytest.raises(ValueError, match='RG4'):  # R2-style entry (no gate learning rate) given as RG
        run('e', gate_lr=None)
    with pytest.raises(ValueError, match='after.json'):
        run('f', before=True)
    with pytest.raises(ValueError, match='incomplete'):
        run('g', step=5)
    with pytest.raises(KeyError, match='plan_hash'):
        run('h', drop_plan=True)
    with pytest.raises(ValueError, match='microbatch'):
        run('i', microbatch=1)
    run('c')
    text = (tmp_path / 'c/REPORT.md').read_text()
    assert 'RG K=4 minus UG4' in text
    expected = verdict(json.loads((tmp_path / 'c/compute_control.json').read_text())
                       ['comparisons']['RG K=4 minus UG4']['4-6'])
    assert expected == 'No detectable difference'
    row = [l for l in text.splitlines() if l.startswith('| RG K=4 minus UG4 | 4 to 6 |')][0]
    assert row.endswith('| No detectable difference |')
    assert 'question-weighted' in text
    assert '—' not in text and 'Final test not read.' in text
    saved = json.loads((tmp_path / 'c/compute_control.json').read_text())
    assert all('verdict' not in c['1-3'] and 'verdict' in c['4-6'] for c in saved['comparisons'].values())


def test_train_cli_rt4_plan(capsys):
    train_loop = importlib.import_module('scripts.train_loop')
    train_loop.main(['--arm', 'RT4', '--region', 'L4', '--lr', '3e-4', '--seed', '20261020'])
    rt4 = json.loads(capsys.readouterr().out)
    assert rt4['loop']['applications'] == 4 and rt4['loop']['independent'] is False
    assert rt4['loop']['gated'] is True and rt4['loop']['rank'] == 16 and rt4['loop']['alpha'] == 32
    assert rt4['training']['gate_learning_rate'] == 0.01 and rt4['training']['sample_applications'] is None
    assert rt4['out'].endswith('RT4-L4-lr0.0003-seed20261020')


def test_shared_loop_trains_at_four_applications(tmp_path):
    s = TrainSettings(seed=3, epochs=1, effective_batch=2, microbatch=1, gate_learning_rate=1e-2)
    m = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=2, alpha=4, applications=4))
    calls = []
    original = m.forward
    m.forward = lambda *a, **kw: calls.append(kw.get('applications')) or original(*a, **kw)
    fit(m, toy_rows('train'), toy_rows('dev'), tmp_path, s, provenance={})
    assert read_checkpoint(tmp_path / 'checkpoint.pt')['config']['loop']['applications'] == 4
    assert calls and all(k in (None, 4) for k in calls)


def test_trainedk_report_checks_arms_and_writes_verdicts(tmp_path):
    report = importlib.import_module('scripts.loop_trainedk_report')
    spec = {'S1': (1, False, False, 1), 'RG4': (2, True, False, 4), 'UG4': (4, True, True, 4),
            'RT4': (4, True, False, 4), 'RT8': (4, True, False, 8)}

    def build(tag, rt4_apps=4, rt8_k=8, plan='plan', ug4_indep=True, other_checkpoint=False):
        paths = {}
        for arm, (apps, gated, indep, k) in spec.items():
            settings = {'seed': 20261019, 'learning_rate': 3e-4,
                        'gate_learning_rate': None if arm == 'S1' else 1e-2}
            if arm in ('RT4', 'RT8'):
                apps = rt4_apps
            if arm == 'UG4':
                indep = ug4_indep
            config = {'plan_hash': 'other' if (arm == 'RT4' and plan != 'plan') else plan, 'dev_hash': 'dev',
                      'settings': settings, 'loop': {'region': 'L4', 'applications': apps, 'gated': gated,
                                                     'independent': indep, 'rank': 16, 'alpha': 32}}
            preds = effect_rows(5 if arm.startswith('RT') else 3)
            if arm in ('S1', 'UG4', 'RT4'):
                folder = tmp_path / f'{tag}-{arm}'
                folder.mkdir()
                torch.save({'schema': 1, 'kind': 'jevprobe-loop-training', 'step': 10, 'total_updates': 10,
                            'config': config}, folder / 'checkpoint.pt')
                (folder / 'after.json').write_text(json.dumps({'predictions': preds}))
                paths[arm] = str(folder / 'after.json')
                continue
            ck = 'ck'
            if arm == 'RT8' and not other_checkpoint:
                ck = hashlib.sha256((tmp_path / f'{tag}-RT4' / 'checkpoint.pt').read_bytes()).hexdigest()
            run = {'applications': rt8_k if arm == 'RT8' else k, 'split': 'dev', 'microbatch': 16,
                   'dtype': 'bfloat16', 'data_sha256': 'data', 'checkpoint_sha256': ck, 'training_config': config}
            path = tmp_path / f'{tag}-{arm}.json'
            path.write_text(json.dumps({'predictions': preds, 'run': run}))
            paths[arm] = str(path)
        manifest = tmp_path / f'{tag}.json'
        manifest.write_text(json.dumps({'seeds': {'20261019': paths}}))
        return str(manifest)

    def run(tag, **kw):
        report.main([build(tag, **kw), '--out', str(tmp_path / tag), '--bootstrap', '20'])
    with pytest.raises(ValueError, match='RT4'):
        run('a', rt4_apps=2)
    with pytest.raises(ValueError, match='RT8'):
        run('b', rt8_k=4)
    with pytest.raises(ValueError, match='plan_hash'):
        run('c', plan='x')
    with pytest.raises(ValueError, match='UG4'):
        run('d', ug4_indep=False)
    with pytest.raises(ValueError, match='same checkpoint'):
        run('e', other_checkpoint=True)
    run('ok')
    text = (tmp_path / 'ok/REPORT.md').read_text()
    saved = json.loads((tmp_path / 'ok/trained_k.json').read_text())
    assert list(saved['comparisons']) == ['RT K=4 minus UG4', 'RT K=4 minus RG K=4', 'RT K=8 minus RT K=4',
                                         'RT K=4 minus S1']
    assert saved['comparisons']['RT K=4 minus UG4']['4-6']['estimate'] == pytest.approx(0.2)
    assert saved['comparisons']['RT K=4 minus UG4']['4-6']['verdict'] == verdict(
        saved['comparisons']['RT K=4 minus UG4']['4-6'])
    assert all('verdict' not in c['1-3'] for c in saved['comparisons'].values())
    assert '| RT K=4 minus UG4 | 4 to 6 |' in text and 'question-weighted' in text
    assert '—' not in text and 'Final test not read.' in text


def test_train_cli_up4_plan_matches_shared_parameter_count(capsys):
    train_loop = importlib.import_module('scripts.train_loop')
    train_loop.main(['--arm', 'UP4', '--region', 'L4', '--lr', '3e-4', '--seed', '20261021'])
    up4 = json.loads(capsys.readouterr().out)
    assert up4['loop']['applications'] == 4 and up4['loop']['independent'] is True and up4['loop']['gated'] is True
    assert up4['loop']['rank'] == 4 and up4['loop']['alpha'] == 8
    assert up4['training']['gate_learning_rate'] == 0.01 and up4['training']['sample_applications'] is None
    assert up4['out'].endswith('UP4-L4-lr0.0003-seed20261021')
    shared = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=16, alpha=32, applications=4))
    banks = LoopedDecision(tiny(), (10, 11), LoopConfig(rank=4, alpha=8, applications=4, independent=True))
    count = lambda m: sum(v.numel() for v in m.adapter_state().values())
    assert count(shared) == count(banks)


CONFIRM_SPEC = {  # arm: (trained applications, independent, gated, rank, alpha, evaluated K)
    'S1': (1, False, False, 16, 32, 1), 'RT4': (4, False, True, 16, 32, 4), 'RT8': (4, False, True, 16, 32, 8),
    'UG4': (4, True, True, 16, 32, 4), 'UP4': (4, True, True, 4, 8, 4)}


def build_confirm(tmp_path, tag, split, arms, *, up4_rank=4, rt8_checkpoint='rt', split_rows=None, n_flip=None):
    paths = {}
    for arm in arms:
        apps, indep, gated, rank, alpha, k = CONFIRM_SPEC[arm]
        rank = up4_rank if arm == 'UP4' else rank
        settings = {'seed': 20261019, 'learning_rate': 3e-4, 'gate_learning_rate': None if arm == 'S1' else 1e-2}
        config = {'plan_hash': 'plan', 'dev_hash': 'dev', 'settings': settings,
                  'loop': {'region': 'L4', 'applications': apps, 'gated': gated, 'independent': indep,
                           'rank': rank, 'alpha': alpha}}
        preds = effect_rows((n_flip or {}).get(arm, 3))
        for r in preds:
            r['split'] = split_rows or split
        if split == 'dev':
            folder = tmp_path / f'{tag}-{arm}'
            folder.mkdir()
            torch.save({'schema': 1, 'kind': 'jevprobe-loop-training', 'step': 10, 'total_updates': 10,
                        'config': config}, folder / 'checkpoint.pt')
            (folder / 'after.json').write_text(json.dumps({'predictions': preds}))
            paths[arm] = str(folder / 'after.json')
            continue
        ck = {'RT4': 'rt', 'RT8': rt8_checkpoint}.get(arm, arm)
        run = {'applications': k, 'split': split, 'microbatch': 16, 'dtype': 'bfloat16', 'data_sha256': 'final-data',
               'checkpoint_sha256': ck, 'training_config': config}
        path = tmp_path / f'{tag}-{arm}.json'
        path.write_text(json.dumps({'predictions': preds, 'run': run}))
        paths[arm] = str(path)
    manifest = tmp_path / f'{tag}.json'
    manifest.write_text(json.dumps({'seeds': {'20261019': paths}}))
    return str(manifest)


def test_confirm_interval_matches_pooled_ci95_and_widens():
    report = importlib.import_module('scripts.loop_confirm_report')
    left, right = [effect_rows(6), effect_rows(5)], [effect_rows(3), effect_rows(4)]
    base = pooled_comparison(left, right, (4, 5, 6), bootstrap=200)
    at95 = report.interval(left, right, (4, 5, 6), level=.95, bootstrap=200)
    assert at95 == pytest.approx(base['ci95'], abs=1e-12)
    at99 = report.interval(left, right, (4, 5, 6), level=.99, bootstrap=200)
    assert at99[0] <= at95[0] and at99[1] >= at95[1]


def test_confirm_report_dev_and_final_modes(tmp_path):
    report = importlib.import_module('scripts.loop_confirm_report')
    dev_arms, final_arms = ('S1', 'RT4', 'UG4', 'UP4'), ('S1', 'RT4', 'RT8', 'UG4', 'UP4')

    def run(tag, split, arms, **kw):
        report.main([build_confirm(tmp_path, tag, split, arms, **kw), '--split', split,
                     '--out', str(tmp_path / tag), '--bootstrap', '20'])
    with pytest.raises(ValueError, match='UP4'):
        run('a', 'dev', dev_arms, up4_rank=16)
    with pytest.raises(ValueError, match='same checkpoint'):
        run('b', 'final', final_arms, rt8_checkpoint='other')
    with pytest.raises(ValueError, match='final'):
        run('c', 'final', final_arms, split_rows='dev')
    with pytest.raises(ValueError, match='manifest needs'):
        run('d', 'final', dev_arms)
    run('dev', 'dev', dev_arms, n_flip={'UP4': 5})
    dev = json.loads((tmp_path / 'dev/confirm_dev.json').read_text())
    assert list(dev['comparisons']) == ['UP4 minus RT K=4', 'UG4 minus UP4', 'UP4 minus S1']
    assert dev['level'] == .95 and dev['comparisons']['UP4 minus RT K=4']['4-6']['estimate'] == pytest.approx(.2)
    run('fin', 'final', final_arms)
    fin = json.loads((tmp_path / 'fin/confirm_final.json').read_text())
    assert list(fin['comparisons']) == ['RT K=4 minus S1', 'UG4 minus S1', 'UG4 minus RT K=4',
                                        'RT K=8 minus RT K=4', 'UP4 minus RT K=4']
    assert fin['level'] == .99
    claim = fin['comparisons']['UG4 minus RT K=4']['4-6']
    assert claim['verdict'] == 'No detectable difference' and len(claim['interval']) == 2
    assert 'ci95' not in claim
    assert all('verdict' not in c['1-3'] for c in fin['comparisons'].values())
    text = (tmp_path / 'fin/REPORT.md').read_text()
    assert '99%' in text and 'final' in text and '—' not in text


def test_train_and_evaluate_clis_accept_region_x4_in_plan_mode(capsys):
    from scripts import evaluate_loop, train_loop
    train_loop.main(['--arm', 'RT4', '--region', 'X4', '--lr', '0.0003'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['loop']['region'] == 'X4' and plan['loop']['applications'] == 4
    assert plan['training']['gate_learning_rate'] == 1e-2 and 'RT4-X4-lr0.0003-seed20261019' in plan['out']
    evaluate_loop.main(['--region', 'X4', '--applications', '8'])
    assert json.loads(capsys.readouterr().out)['region'] == 'X4'
