"""JevBench report: arm and seed identification, tier accuracy, paired differences with a clustered bootstrap."""
import json

import numpy as np
import pytest

from jevprobe.loop_runtime import MODEL, REVISION

ITEMS = ([('easy', f'e{i}', None) for i in range(4)] + [('standard', f's{i}', f'g{i // 2}') for i in range(4)]
         + [('hard', f'h{i}', None) for i in range(4)])
LOOPS = {
    'S1': dict(region='L4', applications=1, rank=16, alpha=32., gated=False, independent=False),
    'S1R64': dict(region='L4', applications=1, rank=64, alpha=128., gated=False, independent=False),
    'RT4': dict(region='L4', applications=4, rank=16, alpha=32., gated=True, independent=False),
    'UG4': dict(region='L4', applications=4, rank=16, alpha=32., gated=True, independent=True),
    'UP4': dict(region='L4', applications=4, rank=4, alpha=8., gated=True, independent=True),
}


@pytest.fixture
def report():
    from scripts import jevbench_report
    return jevbench_report


def evaluation(arm, correct, *, seed=20261019, applications=None, lr=3e-4, sample=None, tokens='tok', items=ITEMS):
    if arm == 'B0':
        loop = dict(region='L4', applications=1, rank=0, alpha=32., gated=False, independent=False,
                    activation_checkpointing=True)
        training, checkpoint = None, None
    else:
        loop = dict(LOOPS[arm], activation_checkpointing=True)
        training = {'loop': loop, 'settings': {'seed': seed, 'learning_rate': lr, 'sample_applications': sample},
                    'provenance': {'source_sha256': 'src'}}
        checkpoint = f'{arm}-{seed}'
    run = {'evaluation': 'jevbench-public', 'loop': dict(loop),
           'applications': applications or loop['applications'], 'checkpoint_sha256': checkpoint,
           'model': MODEL, 'revision': REVISION, 'source_sha256': 'src',
           'jevbench': {'commit': 'c', 'files': {'easy.jsonl': 'x'}}, 'letter_token_ids': [32, 33],
           'tokens_sha256': tokens, 'dtype': 'bfloat16', 'device': 'cuda'}
    if training:
        run['training_config'] = training
    preds = [{'id': uid, 'tier': tier, 'group': group, 'correct': bool(c), 'prompt_sha256': f'p-{uid}',
              'n_options': 2, 'chosen': 'x' if c else 'y', 'expected': 'x'}
             for (tier, uid, group), c in zip(items, correct)]
    return {'run': run, 'predictions': preds, 'metrics': {}}


def write(tmp_path, name, value):
    path = tmp_path / name / 'evaluation.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(value))
    return path


ALL = [1] * 12
NONE = [0] * 12


def test_arm_identification(report):
    assert report.identify(evaluation('B0', ALL)['run']) == ('B0', None)
    assert report.identify(evaluation('S1', ALL, seed=7)['run']) == ('S1', 7)
    assert report.identify(evaluation('S1R64', ALL)['run']) == ('S1R64', 20261019)
    for k in (1, 4, 8):
        assert report.identify(evaluation('RT4', ALL, applications=k)['run']) == (f'RT4-K{k}', 20261019)
    assert report.identify(evaluation('UG4', ALL)['run'])[0] == 'UG4'
    assert report.identify(evaluation('UP4', ALL)['run'])[0] == 'UP4'
    with pytest.raises(ValueError, match='arm'):
        report.identify(evaluation('RT4', ALL, sample=[1, 4])['run'])  # varied-K control is not RT4
    with pytest.raises(ValueError, match='application'):
        report.identify(evaluation('S1', ALL, applications=4)['run'])
    odd = evaluation('S1', ALL)['run']
    odd['loop']['rank'] = odd['training_config']['loop']['rank'] = 8
    with pytest.raises(ValueError, match='arm'):
        report.identify(odd)
    odd['loop']['rank'] = 16
    with pytest.raises(ValueError, match='differs from its checkpoint'):
        report.identify(odd)


def test_accuracy_by_arm_tier_and_seed(report):
    runs = [evaluation('B0', [1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0]),
            evaluation('S1', ALL, seed=1), evaluation('S1', [1] * 8 + [0] * 4, seed=2)]
    table = report.accuracy_table(report.group_runs(runs))
    assert table['B0']['seeds'] == [None] and table['B0']['mean'] == {
        'easy': 1., 'standard': .75, 'hard': .25, 'all': 8 / 12}
    s1 = table['S1']
    assert s1['seeds'] == [1, 2] and s1['per_seed']['1']['hard'] == 1. and s1['per_seed']['2']['hard'] == 0.
    assert s1['mean']['hard'] == .5 and s1['mean']['all'] == pytest.approx(10 / 12)
    assert s1['seed_sd']['hard'] == pytest.approx(np.std([1., 0.], ddof=1))
    assert s1['learning_rate'] == 3e-4


def test_paired_difference_pooled_over_seeds(report):
    groups = report.group_runs([evaluation('B0', [0] * 4 + [1] * 8),
                                evaluation('RT4', ALL, seed=1), evaluation('RT4', [1] * 10 + [0] * 2, seed=2)])
    diff = report.paired(groups['RT4-K4'], groups['B0'], bootstrap=2000)
    assert diff['estimate']['easy'] == 1. and diff['estimate']['standard'] == 0.
    assert diff['estimate']['hard'] == -.25 and diff['estimate']['all'] == pytest.approx((4 - 1) / 12)
    assert diff['ci95']['easy'] == [1., 1.] and diff['ci95']['standard'] == [0., 0.]
    low, high = diff['ci95']['all']
    assert low <= diff['estimate']['all'] <= high and low < high
    assert diff['per_seed'] == {'1': pytest.approx({'easy': 1., 'standard': 0., 'hard': 0., 'all': 4 / 12}),
                                '2': pytest.approx({'easy': 1., 'standard': 0., 'hard': -.5, 'all': 2 / 12})}
    assert diff['fixed_broken']['1'] == {'fixed': 4, 'broken': 0} and diff['fixed_broken']['2'] == {
        'fixed': 4, 'broken': 2}
    again = report.paired(groups['RT4-K4'], groups['B0'], bootstrap=2000)
    assert again == diff


def test_same_seed_pairs_against_s1(report):
    groups = report.group_runs([evaluation('S1', ALL, seed=1), evaluation('S1', NONE, seed=2),
                                evaluation('UG4', NONE, seed=1), evaluation('UG4', ALL, seed=2)])
    diff = report.paired(groups['UG4'], groups['S1'], bootstrap=500)
    assert diff['estimate']['all'] == 0. and diff['pairing'] == 'same seed'
    assert diff['per_seed']['1']['all'] == -1. and diff['per_seed']['2']['all'] == 1.


def test_bootstrap_resamples_paraphrase_pairs_together(report):
    keys = report.cluster_keys([{'id': 's0', 'tier': 'standard', 'group': 'g0'},
                                {'id': 's1', 'tier': 'standard', 'group': 'g0'},
                                {'id': 'e0', 'tier': 'easy', 'group': None}])
    assert keys == [('standard', 'g0'), ('standard', 'g0'), ('easy', 'e0')]


@pytest.mark.parametrize('change,message', [
    (lambda e: e['predictions'].pop(), 'item'),
    (lambda e: e['predictions'][0].update(prompt_sha256='other'), 'prompt'),
    (lambda e: e['run'].update(tokens_sha256='other'), 'token'),
    (lambda e: e['run'].update(revision='main'), 'model'),
    (lambda e: e['run']['jevbench'].update(commit='d'), 'JevBench'),
])
def test_inconsistent_runs_are_refused(report, change, message):
    other = evaluation('S1', ALL, seed=1)
    change(other)
    with pytest.raises(ValueError, match=message):
        report.group_runs([evaluation('B0', ALL), other])


def test_duplicate_seed_and_mixed_learning_rates_are_refused(report):
    with pytest.raises(ValueError, match='seed'):
        report.group_runs([evaluation('S1', ALL, seed=1), evaluation('S1', NONE, seed=1)])
    with pytest.raises(ValueError, match='learning rate'):
        report.group_runs([evaluation('S1', ALL, seed=1), evaluation('S1', ALL, seed=2, lr=1e-4)])
    with pytest.raises(ValueError, match='B0'):
        report.group_runs([evaluation('B0', ALL), evaluation('B0', NONE)])


def test_cli_writes_secondary_report(report, tmp_path):
    paths = [write(tmp_path, 'b0', evaluation('B0', [1, 0] * 6))]
    for seed in (1, 2, 3):
        paths.append(write(tmp_path, f's1-{seed}', evaluation('S1', [1] * 6 + [0] * 6, seed=seed)))
        paths.append(write(tmp_path, f'rt4-{seed}', evaluation('RT4', ALL, seed=seed, applications=8)))
    out = tmp_path / 'report'
    report.main(['--evaluations', *map(str, paths), '--out', str(out), '--bootstrap', '300'])
    result = json.loads((out / 'jevbench-report.json').read_text())
    assert result['role'].startswith('secondary')
    assert set(result['accuracy']) == {'B0', 'S1', 'RT4-K8'}
    names = {(d['arm'], d['reference']) for d in result['differences']}
    assert names == {('S1', 'B0'), ('RT4-K8', 'B0'), ('RT4-K8', 'S1')}
    text = (out / 'jevbench-report.md').read_text()
    assert 'Secondary' in text and 'RT4-K8' in text and '—' not in text
    with pytest.raises(ValueError, match='B0'):
        report.main(['--evaluations', str(paths[1]), '--out', str(tmp_path / 'r2')])
