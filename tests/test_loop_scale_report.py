import importlib
import json

import pytest

from jevprobe.loop_runtime import base_model_identity
from jevprobe.loop_training import RG_GATE_LEARNING_RATE

report = importlib.import_module('scripts.loop_scale_report')

SEEDS = (20261019, 20261020, 20261021)
# correct out of 100 per depth: (depths 1-3, depths 4-6)
CORRECT = {'B0': (50, 50), 'S1': (95, 60), 'RT4': (95, 70), 'RT8': (95, 75), 'UG4': (96, 72)}
SPEC = {'S1': (1, False, False), 'RT4': (4, False, True), 'RT8': (4, False, True), 'UG4': (4, True, True)}
K = {'B0': 1, 'S1': 1, 'RT4': 4, 'RT8': 8, 'UG4': 4}


def provenance(model):
    repo, revision = base_model_identity(model)
    return {'base_model': repo, 'revision': revision}


def write(tmp, arm, seed, model='jevk5-9b', lr=3e-4, split='final', **over):
    shift = SEEDS.index(seed) * 7
    rows = [{'id': f'q-{d}-{i}', 'graph_id': f'g-{d}-{i}', 'd': d, 'label': i % 2, 'prompt_sha256': f'p-{d}-{i}',
             'split': split, 'correct': (i + shift) % 100 < CORRECT[arm][d > 3], 'confidence': .7, 'nll': 1.}
            for d in range(1, 7) for i in range(100)]
    run = {'applications': K[arm], 'split': split, 'microbatch': 16, 'dtype': 'bfloat16', 'data_sha256': 'data',
           'provenance': provenance(model)}
    if arm == 'B0':
        run.update(checkpoint_sha256=None, training_config=None, loop={'rank': 0, 'gated': False})
    else:
        apps, independent, gated = SPEC[arm]
        trained = 'RT4' if arm == 'RT8' else arm
        run.update(checkpoint_sha256=f'ck-{trained}-{seed}', training_config={
            'plan_hash': f'plan-{seed}', 'provenance': provenance(model),
            'settings': {'seed': seed, 'learning_rate': lr,
                         'gate_learning_rate': None if arm == 'S1' else RG_GATE_LEARNING_RATE},
            'loop': {'region': 'L4', 'applications': apps, 'independent': independent, 'gated': gated,
                     'rank': 16, 'alpha': 32.}})
    run.update(over)
    path = tmp / f'{arm}-{seed}-{model}-{lr}-{split}.json'
    path.write_text(json.dumps({'run': run, 'predictions': rows}))
    return str(path)


def build(tmp, lrs=None, over=None, model='jevk5-9b'):
    lrs = lrs or {'S1': 3e-4, 'RT4': 3e-4, 'UG4': 1e-4}
    over = over or {}
    seeds = {str(s): {arm: write(tmp, arm, s, model=model, lr=lrs['RT4' if arm == 'RT8' else arm],
                                 **over.get((arm, s), {})) for arm in report.ARMS} for s in SEEDS}
    manifest = tmp / 'm.json'
    manifest.write_text(json.dumps({'model': model, 'lr': lrs, 'B0': write(tmp, 'B0', SEEDS[0], model=model),
                                    'seeds': seeds}))
    return str(manifest)


def test_scale_claims_and_accuracy(tmp_path):
    report.main([build(tmp_path), '--out', str(tmp_path / 'out'), '--bootstrap', '50'])
    out = json.loads((tmp_path / 'out/scale.json').read_text())
    assert out['level'] == pytest.approx(1 - .05 / 3)
    assert out['repo'] == 'alibiserikbay/JevK5-9B'
    c1, c2, c3 = out['claims'].values()
    assert c1['estimate'] == pytest.approx(.10)
    assert c2['estimate'] == pytest.approx(.12)
    assert c3['estimate'] == pytest.approx(.05)
    assert out['accuracy']['B0']['4-6'] == pytest.approx(.5)
    text = (tmp_path / 'out/REPORT.md').read_text()
    assert 'UG4 1e-04' in text or 'UG4 0.0001' in text
    assert '—' not in text


def test_scale_works_for_the_2b_model(tmp_path):
    report.main([build(tmp_path, model='jevk5-2b'), '--out', str(tmp_path / 'out'), '--bootstrap', '20'])
    assert json.loads((tmp_path / 'out/scale.json').read_text())['repo'] == 'alibiserikbay/JevK5-2B'


@pytest.mark.parametrize('over, match', [
    ({('S1', SEEDS[0]): {'split': 'dev'}}, 'split final'),
    ({('RT8', SEEDS[1]): {'checkpoint_sha256': 'other'}}, 'same checkpoint'),
    ({('UG4', SEEDS[0]): {'provenance': provenance('jevk5')}}, 'belongs to'),
    ({('S1', SEEDS[0]): {'microbatch': 8}}, 'microbatch 16'),
])
def test_scale_rejects_inconsistent_evaluations(tmp_path, over, match):
    with pytest.raises(ValueError, match=match):
        report.main([build(tmp_path, over=over), '--out', str(tmp_path / 'o'), '--bootstrap', '5'])


def test_scale_rejects_a_seed_off_the_selected_rate(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['lr']['UG4'] = 3e-4
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='selected LR'):
        report.main([str(path), '--out', str(tmp_path / 'o'), '--bootstrap', '5'])


def test_scale_rejects_the_4b_and_unknown_rates(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    for change, match in (({'model': 'jevk5'}, 'model must be'), ({'lr': {'S1': 1e-3, 'RT4': 3e-4, 'UG4': 1e-4}},
                                                                   'lr must')):
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps(dict(manifest, **change)))
        with pytest.raises(ValueError, match=match):
            report.main([str(path), '--out', str(tmp_path / 'o'), '--bootstrap', '5'])
