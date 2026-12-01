"""Phase 1 paper controls: S1R64 arm, learning-rate fairness, final-2 preparation audit and report."""
from dataclasses import asdict
import importlib
import json

import pytest
import torch

from jevprobe.loop_analysis import select_rates
from jevprobe.loop_runtime import loop_config
from jevprobe.loop_training import TrainSettings
from jevprobe.looped import LoopConfig, LoopedDecision
from test_loop_training import effect_rows, trial
from test_looped import tiny


def plan(capsys, *args):
    importlib.import_module('scripts.train_loop').main(list(args))
    return json.loads(capsys.readouterr().out)


# 1. S1R64: one-pass adapter with UG4's adapter parameter count.

def test_train_cli_s1r64_plan_matches_ug4_adapter_parameter_count(capsys):
    s1r64 = plan(capsys, '--arm', 'S1R64', '--region', 'L4', '--lr', '3e-4', '--seed', '20261022')
    assert s1r64['loop'] == asdict(loop_config('S1', 'L4', rank=64, alpha=128.))
    assert s1r64['loop']['applications'] == 1 and s1r64['loop']['gated'] is False
    assert s1r64['loop']['independent'] is False and s1r64['loop']['rank'] == 64 and s1r64['loop']['alpha'] == 128
    assert s1r64['training']['gate_learning_rate'] is None and s1r64['training']['sample_applications'] is None
    assert s1r64['out'].endswith('S1R64-L4-lr0.0003-seed20261022')
    ug4 = plan(capsys, '--arm', 'UG4', '--region', 'L4', '--lr', '3e-4')
    one_pass = LoopedDecision(tiny(), (10, 11), LoopConfig(**s1r64['loop']))
    banks = LoopedDecision(tiny(), (10, 11), LoopConfig(**ug4['loop']))
    lora = lambda m: sum(v.numel() for k, v in m.adapter_state().items() if k != 'gate')
    total = lambda m: sum(v.numel() for v in m.adapter_state().values())
    assert lora(one_pass) == lora(banks) > 0
    assert 'gate' not in one_pass.adapter_state()
    assert total(banks) - total(one_pass) == banks.decoder.config.hidden_size  # UG4's per-channel gate only


@pytest.mark.parametrize('arm', ['RT4', 'UG4', 'UP4', 'S1R64'])
def test_lr_1e4_is_an_allowed_training_choice(capsys, arm):
    out = plan(capsys, '--arm', arm, '--region', 'L4', '--lr', '1e-4', '--seed', '20261019')
    assert out['training']['learning_rate'] == 1e-4 and out['out'].endswith(f'{arm}-L4-lr0.0001-seed20261019')


# 3. Learning-rate fairness: pick the lower depth 1-3 development NLL between two runs.

def lr_rows(nll_trained, nll_far):
    rows = effect_rows(5)
    for r in rows:
        r['nll'] = nll_trained if r['d'] <= 3 else nll_far
    return rows


def lr_run(tmp_path, name, lr, rows, *, seed=20261019, rank=16, step=376, plan_hash='plan'):
    loop = asdict(loop_config('UG4', 'L4', rank=rank, alpha=2. * rank))
    settings = asdict(TrainSettings(seed=seed, learning_rate=lr, gate_learning_rate=1e-2, microbatch=16))
    config = {'loop': loop, 'settings': settings, 'option_ids': [32, 33], 'plan_hash': plan_hash,
              'train_hash': 'train', 'dev_hash': 'dev', 'device': 'cuda:0', 'dtype': 'torch.bfloat16',
              'provenance': {'base_model': 'm', 'revision': 'r', 'dataset_manifest_sha256': 'data',
                             'source_sha256': 'src', 'scripts_sha256': {'train_loop.py': name},
                             'versions': {}}}
    folder = tmp_path / name
    folder.mkdir()
    torch.save({'schema': 1, 'kind': 'jevprobe-loop-training', 'step': step, 'total_updates': 376,
                'config': config}, folder / 'checkpoint.pt')
    (folder / 'after.json').write_text(json.dumps({'predictions': rows}))
    return str(folder / 'after.json')


def test_select_lr_uses_trained_depth_dev_nll_only(tmp_path, capsys):
    select_lr = importlib.import_module('scripts.select_lr')
    low = lr_run(tmp_path, 'low', 1e-4, lr_rows(.40, 9.))  # better at depths 1-3, far worse at 4-6
    high = lr_run(tmp_path, 'high', 3e-4, lr_rows(.45, .1))
    select_lr.main([high, low])
    assert float(capsys.readouterr().out.strip()) == 1e-4
    select_lr.main([low, high, '--json'])
    detail = json.loads(capsys.readouterr().out)
    assert detail['selected_lr'] == 1e-4
    assert detail['trained_depth_nll'] == pytest.approx({'0.0001': .40, '0.0003': .45})
    assert 'depths 1..3' in detail['selection_rule']
    tie = lr_run(tmp_path, 'tie', 3e-4, lr_rows(.40, .1))
    select_lr.main([tie, low])
    assert float(capsys.readouterr().out.strip()) == 1e-4  # ties go to the lower LR, as in the pilot


@pytest.mark.parametrize('change,match', [
    ({'seed': 20261020}, 'seed'), ({'rank': 4}, 'configuration'), ({'lr': 3e-4}, 'different learning rates'),
    ({'step': 100}, 'incomplete'), ({'plan_hash': 'other'}, 'configuration')])
def test_select_lr_rejects_mismatched_pairs(tmp_path, change, match):
    select_lr = importlib.import_module('scripts.select_lr')
    a = lr_run(tmp_path, 'a', 3e-4, lr_rows(.4, .4))
    kw = {k: v for k, v in change.items() if k != 'lr'}
    b = lr_run(tmp_path, 'b', change.get('lr', 1e-4), lr_rows(.4, .4), **kw)
    with pytest.raises(ValueError, match=match):
        select_lr.main([a, b])


def test_select_lr_rejects_extrapolation_only_or_non_dev_records(tmp_path):
    select_lr = importlib.import_module('scripts.select_lr')
    a = lr_run(tmp_path, 'a', 3e-4, lr_rows(.4, .4))
    rows = lr_rows(.4, .4)
    for r in rows:
        r['split'] = 'final'
    b = lr_run(tmp_path, 'b', 1e-4, rows)
    with pytest.raises(ValueError, match='dev'):
        select_lr.main([a, b])
    c = lr_run(tmp_path, 'c', 1e-4, [r for r in lr_rows(.4, .4) if r['d'] > 3])
    with pytest.raises(ValueError, match='trained-depth'):
        select_lr.main([a, c])


def test_select_lr_score_matches_pilot_selection():
    select_lr = importlib.import_module('scripts.select_lr')
    trials = [trial(region, arm, rate) for region in ('L1', 'L4') for arm in ('S1', 'R2')
              for rate in (3e-5, 1e-4, 3e-4)]
    nll = {3e-5: 1.3, 1e-4: .7, 3e-4: .9}
    for t in trials:
        rate = t['config']['settings']['learning_rate']
        t['after'] = [dict(r, nll=nll[rate] if r['d'] <= 3 else 5 - nll[rate]) for r in t['after']]
    pilot = select_rates(trials, bootstrap=10)['regions']['L4']['selected_rates']['S1']
    s1 = {t['config']['settings']['learning_rate']: t for t in trials
          if t['config']['loop']['region'] == 'L4' and t['config']['loop']['applications'] == 1}
    entries = [{'config': s1[lr]['config'], 'predictions': s1[lr]['after']} for lr in (1e-4, 3e-4)]
    assert select_lr.choose(entries)['selected_lr'] == pilot == 1e-4
    assert select_lr.trained_nll(s1[3e-4]['after']) == pytest.approx(.9)


# 2. Final-2 preparation audit: no graph, family, prompt or token sequence shared with earlier splits.

def record(role, key, ids=(1, 2, 3)):
    return {'id': f'{role}-{key}', 'base_id': f'{role}-{key}', 'split': role, 'graph_id': f'g-{key}',
            'family_id': f'g-{key}', 'prompt_sha256': f'p-{key}', 'input_ids': list(ids),
            'tokens_sha256': 'unused', 'd': 1, 'label': 0}


def old_preparation(tmp_path):
    from scripts.prepare_loop_data import write_prepared
    files = {'train': [record('train', 't1', (1,))], 'dev': [record('dev', 'd1', (2,))],
             'final': [record('final', 'f1', (3,))], 'final-context': [dict(record('final', 'c1', (4,)),
                                                                           family_id='g-f1')]}
    write_prepared(tmp_path / 'old', files, {'model': 'm'})
    return files


def test_exclusion_audit_accepts_fresh_final_and_identical_train_dev(tmp_path):
    from scripts.prepare_loop_data import exclusion_audit
    old = old_preparation(tmp_path)
    new = {'train': old['train'], 'dev': old['dev'], 'final': [record('final', 'n1', (5,)), record('final', 'n2', (6,))]}
    audit = exclusion_audit(new, [tmp_path / 'old'])
    entry = audit[str(tmp_path / 'old')]
    assert entry['identical_files'] == ['dev.jsonl', 'train.jsonl']
    assert entry['checked']['final']['n'] == 2
    assert entry['checked']['final']['compared_files'] == ['dev.jsonl', 'final-context.jsonl', 'final.jsonl',
                                                           'train.jsonl']
    assert all(v == 0 for k, v in entry['checked']['final'].items() if k.startswith('shared_'))
    manifest = json.loads((tmp_path / 'old' / 'manifest.json').read_text())
    from jevprobe.loop_data import sha
    assert entry['manifest_sha256'] == sha(manifest)


@pytest.mark.parametrize('field,value,match', [
    ('graph_id', 'g-c1', 'graph'), ('family_id', 'g-f1', 'graph'), ('prompt_sha256', 'p-d1', 'prompt'),
    ('input_ids', [4], 'token'), ('id', 'final-f1', 'ID')])
def test_exclusion_audit_rejects_any_shared_identity(tmp_path, field, value, match):
    from scripts.prepare_loop_data import exclusion_audit
    old = old_preparation(tmp_path)
    fresh = record('final', 'n1', (5,))
    fresh[field] = value
    with pytest.raises(ValueError, match=match):
        exclusion_audit({'train': old['train'], 'dev': old['dev'], 'final': [fresh]}, [tmp_path / 'old'])


def test_exclusion_audit_checks_regenerated_splits_and_file_hashes(tmp_path):
    from scripts.prepare_loop_data import exclusion_audit
    old = old_preparation(tmp_path)
    changed_train = [dict(old['train'][0], n_tokens=1)]  # not byte-identical, so it must not overlap
    with pytest.raises(ValueError, match='train: shares'):
        exclusion_audit({'train': changed_train, 'final': [record('final', 'n1', (5,))]}, [tmp_path / 'old'])
    (tmp_path / 'old' / 'final.jsonl').write_text('tampered\n')
    with pytest.raises(ValueError, match='hash'):
        exclusion_audit({'final': [record('final', 'n1', (5,))]}, [tmp_path / 'old'])


def test_prepare_plan_lists_exclusions(capsys):
    importlib.import_module('scripts.prepare_loop_data').main(
        ['--out', 'x', '--final-seed', '2026120101', '--exclude-prepared', 'data/loop-pilot'])
    out = json.loads(capsys.readouterr().out)
    assert out['excluded_preparations'] == ['data/loop-pilot'] and out['final_seed'] == 2026120101


# 4. Final-2 confirmation report: seven claims, per-arm LR from the manifest, Bonferroni over seven.

FINAL2_SPEC = {  # arm: (trained applications, independent, gated, rank, alpha, evaluated K, checkpoint arm)
    'S1': (1, False, False, 16, 32, 1, 'S1'), 'S1R64': (1, False, False, 64, 128, 1, 'S1R64'),
    'RT4': (4, False, True, 16, 32, 4, 'RT4'), 'RT8': (4, False, True, 16, 32, 8, 'RT4'),
    'UG4': (4, True, True, 16, 32, 4, 'UG4'), 'UP4': (4, True, True, 4, 8, 4, 'UP4')}
SEEDS = ('20261019', '20261020', '20261021', '20261022', '20261023')
LRS = {'S1': 3e-4, 'S1R64': 3e-4, 'RT4': 1e-4, 'UG4': 3e-4, 'UP4': 1e-4}
FLIPS = {'S1': 3, 'S1R64': 4, 'RT4': 5, 'RT8': 6, 'UG4': 7, 'UP4': 5}


def build_final2(tmp_path, tag, *, seeds=SEEDS, lrs=None, change=None, data='final2-data'):
    """change(arm, seed, run, config) may edit one entry in place."""
    manifest = {'lr': dict(LRS if lrs is None else lrs), 'seeds': {}}
    for seed in seeds:
        paths = {}
        for arm, (apps, indep, gated, rank, alpha, k, ck) in FINAL2_SPEC.items():
            lr = LRS['RT4' if arm == 'RT8' else arm]
            settings = {'seed': int(seed), 'learning_rate': lr,
                        'gate_learning_rate': None if arm.startswith('S1') else 1e-2}
            config = {'plan_hash': f'plan-{seed}', 'dev_hash': 'dev', 'settings': settings,
                      'loop': {'region': 'L4', 'applications': apps, 'gated': gated, 'independent': indep,
                               'rank': rank, 'alpha': float(alpha)}}
            rows = effect_rows(FLIPS[arm] + (int(seed) % 2))
            for r in rows:
                r['split'] = 'final'
            run = {'applications': k, 'split': 'final', 'microbatch': 16, 'dtype': 'bfloat16',
                   'data_sha256': data, 'checkpoint_sha256': f'{ck}-{seed}', 'training_config': config,
                   'provenance': {'dataset_manifest_sha256': 'final2-manifest'}}
            if change:
                change(arm, seed, run, config)
            path = tmp_path / f'{tag}-{arm}-{seed}.json'
            path.write_text(json.dumps({'predictions': rows, 'run': run}))
            paths[arm] = str(path)
        manifest['seeds'][seed] = paths
    path = tmp_path / f'{tag}.json'
    path.write_text(json.dumps(manifest))
    return str(path)


def run_final2(tmp_path, tag, *, expect='final2-data', **kw):
    report = importlib.import_module('scripts.loop_confirm_report')
    args = [build_final2(tmp_path, tag, **kw), '--split', 'final2', '--out', str(tmp_path / tag),
            '--bootstrap', '50']
    if expect is not None:
        args += ['--expect-data-sha256', expect]
    report.main(args)
    return tmp_path / tag


def test_final2_report_seven_claims_pooled_over_seeds(tmp_path):
    out = run_final2(tmp_path, 'ok')
    result = json.loads((out / 'confirm_final2.json').read_text())
    assert result['split'] == 'final2' and result['level'] == pytest.approx(1 - .05 / 7)
    assert result['seeds'] == [int(s) for s in SEEDS] and result['data_sha256'] == 'final2-data'
    assert result['learning_rates'] == {**LRS, 'RT8': LRS['RT4']}
    assert list(result['comparisons']) == ['RT K=4 minus S1', 'UG4 minus S1', 'UG4 minus RT K=4',
                                           'RT K=8 minus RT K=4', 'UP4 minus RT K=4', 'UG4 minus S1R64',
                                           'RT K=8 minus S1R64']
    assert [c['claim'] for c in result['comparisons'].values()] == [f'F{i}' for i in range(1, 8)]
    f6 = result['comparisons']['UG4 minus S1R64']['4-6']
    assert len(f6['per_seed']) == 5 and f6['estimate'] == pytest.approx(.3)
    assert f6['level'] == pytest.approx(1 - .05 / 7) and 'ci95' not in f6
    assert f6['verdict'] == 'X better'
    assert all('verdict' not in c['1-3'] for c in result['comparisons'].values())
    assert set(result['accuracy']) == set(FINAL2_SPEC)
    text = (out / 'REPORT.md').read_text()
    assert '| F6 UG4 minus S1R64 | 4 to 6 |' in text and '99.2857%' in text
    assert '| S1R64 | 0.0003 | none |' in text and '| RT K=4 | 0.0001 | 0.01 |' in text
    assert '—' not in text and 'final2' in text


@pytest.mark.parametrize('kw,match', [
    ({'expect': 'other-data'}, 'data_sha256'),
    ({'data': 'stale'}, 'data_sha256'),
    ({'lrs': {**LRS, 'UG4': 1e-4}}, 'UG4: learning rate'),
    ({'lrs': {k: v for k, v in LRS.items() if k != 'S1R64'}}, 'learning-rate entries'),
    ({'lrs': {**LRS, 'RT8': 3e-4}}, 'RT8'),
    ({'change': lambda arm, seed, run, config: arm == 'S1R64' and config['settings'].update(
        gate_learning_rate=1e-2)}, 'S1R64: gate'),
    ({'change': lambda arm, seed, run, config: arm == 'S1R64' and config['loop'].update(rank=16, alpha=32.)},
     'S1R64: configuration'),
    ({'change': lambda arm, seed, run, config: arm == 'UP4' and seed == '20261023' and run.update(split='dev')},
     'final-split'),
    ({'change': lambda arm, seed, run, config: arm == 'RT8' and seed == '20261022' and run.update(
        checkpoint_sha256='x')}, 'same checkpoint'),
    ({'change': lambda arm, seed, run, config: arm == 'S1' and run['provenance'].update(
        dataset_manifest_sha256='original')}, 'different preparations'),
    ({'change': lambda arm, seed, run, config: arm == 'UG4' and config['loop'].update(region='L1')}, 'region'),
])
def test_final2_report_rejects_wrong_entries(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        run_final2(tmp_path, 'bad', **kw)


def test_final2_report_requires_expected_data_hash_and_final_evaluations(tmp_path):
    with pytest.raises(SystemExit):
        run_final2(tmp_path, 'no-hash', expect=None)
    report = importlib.import_module('scripts.loop_confirm_report')
    from test_loop_training import build_confirm
    dev = build_confirm(tmp_path, 'dev', 'dev', ('S1', 'RT4', 'UG4', 'UP4'))
    with pytest.raises(SystemExit):  # the data hash option belongs to final2 only
        report.main([dev, '--split', 'dev', '--out', str(tmp_path / 'd'), '--expect-data-sha256', 'x'])
