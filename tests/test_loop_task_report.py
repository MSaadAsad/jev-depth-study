import importlib
import json

import pytest
import torch

from jevprobe.loop_training import RG_GATE_LEARNING_RATE
from test_loop_scale_report import SEEDS, write

report = importlib.import_module('scripts.loop_task_report')

LRS = {'S1': 3e-4, 'RT4': 3e-4, 'UG4': 1e-4}
REGION_CORRECT = {'L4': 70, 'H2': 64, 'H4': 75}


def data_dir(tmp, final='data', **extra):
    d = tmp / 'data'
    d.mkdir(exist_ok=True)
    (d / 'manifest.json').write_text(json.dumps({'files': {'final.jsonl': final}, **extra}))
    return str(d)


def region_entry(tmp, region, *, gated=True, seed=20261019, lr=3e-4):
    rows = [{'id': f'q-{d}-{i}', 'graph_id': f'g-{d}-{i}', 'd': d, 'label': i % 2, 'prompt_sha256': f'p-{d}-{i}', 'split': 'dev',
             'correct': i < REGION_CORRECT[region], 'confidence': .7, 'nll': 1.} for d in range(1, 7)
            for i in range(100)]
    config = {'plan_hash': 'p',
              'settings': {'seed': seed, 'learning_rate': lr, 'gate_learning_rate': RG_GATE_LEARNING_RATE},
              'loop': {'region': region, 'applications': 4, 'gated': gated, 'independent': False,
                       'rank': 16, 'alpha': 32}}
    folder = tmp / f'region-{region}-{seed}-{lr}-{gated}'
    folder.mkdir(exist_ok=True)
    torch.save({'schema': 1, 'kind': 'jevprobe-loop-training', 'step': 10, 'total_updates': 10,
                'config': config}, folder / 'checkpoint.pt')
    (folder / 'after.json').write_text(json.dumps({'predictions': rows}))
    return str(folder / 'after.json')


def readout(tmp, name, first, settings=None):
    blocks = {str(b): {'by_depth': {}, 'trained': .5 + b / 100, 'extrapolation': .4 + b / 100}
              for b in range(1, 33)}
    path = tmp / f'readout-{name}.json'
    path.write_text(json.dumps({'data_manifest_sha256': 'x', 'checkpoint_sha256': None, 'checkpoint_settings': settings, 'blocks': blocks,
                                'first_readable_block': first}))
    return str(path)


def build(tmp, over=None):
    over = over or {}
    seeds = {str(s): {arm: write(tmp, arm, s, model='jevk5', lr=LRS['RT4' if arm == 'RT8' else arm],
                                 **over.get((arm, s), {})) for arm in ('S1', 'RT4', 'RT8', 'UG4')}
             for s in SEEDS}
    manifest = {'task': 'deduction', 'model': 'jevk5', 'lr': LRS, 'B0': write(tmp, 'B0', SEEDS[0], model='jevk5'),
                'seeds': seeds,
                'regions': {r: region_entry(tmp, r) for r in ('L4', 'H2', 'H4')},
                'readout': {'deduction-B0': readout(tmp, 'a', 9), 'deduction-S1': readout(tmp, 'b', None)}}
    path = tmp / 'm.json'
    path.write_text(json.dumps(manifest))
    return str(path)


def run(tmp, manifest=None, data=None):
    report.main([manifest or build(tmp), '--data', data or data_dir(tmp), '--out', str(tmp / 'out'),
                 '--bootstrap', '50'])
    return json.loads((tmp / 'out/task.json').read_text()), (tmp / 'out/REPORT.md').read_text()


def test_task_claims(tmp_path):
    out, text = run(tmp_path)
    assert out['level'] == pytest.approx(1 - .05 / 3)
    assert list(out['claims']) == ['D1 RT K=4 minus S1', 'D2 UG4 minus S1', 'D3 RT K=8 minus RT K=4']
    d1, d2, d3 = out['claims'].values()
    assert d1['estimate'] == pytest.approx(.10)
    assert d2['estimate'] == pytest.approx(.12)
    assert d3['estimate'] == pytest.approx(.05)
    assert out['accuracy']['B0']['4-6'] == pytest.approx(.5)
    assert text.startswith('# Deduction task: pre-registered claims (final split)')
    assert 'First readable block' in text


def test_task_rejects_other_data(tmp_path):
    manifest = build(tmp_path, over={('S1', SEEDS[0]): {'data_sha256': 'other'}})
    with pytest.raises(ValueError, match='deduction final'):
        run(tmp_path, manifest)
    with pytest.raises(ValueError, match='deduction final'):
        run(tmp_path, build(tmp_path), data_dir(tmp_path, final='not-data'))


def test_region_section(tmp_path):
    out, text = run(tmp_path)
    comps = out['region']['comparisons']
    assert comps['H2 minus L4']['estimate'] == pytest.approx(-.06)
    assert comps['H4 minus L4']['estimate'] == pytest.approx(.05)
    assert 'H2 minus L4' in text and 'H4 minus L4' in text
    assert out['readout']['deduction-B0']['first_readable_block'] == 9
    assert set(out['readout']['deduction-B0']['blocks']) == {'9', '12', '16'}
    assert out['readout']['deduction-S1']['first_readable_block'] is None


@pytest.mark.parametrize('entry, match', [
    (dict(gated=False), 'RT4'),
    (dict(seed=20261020), 'training seed'),
    (dict(lr=1e-4), 'selected LR'),
])
def test_region_wrong_entries_fail_the_section_not_the_claims(tmp_path, entry, match):
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['regions']['H2'] = region_entry(tmp_path, 'H2', **entry)
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    out, text = run(tmp_path, str(path))
    assert len(out['claims']) == 3 and 'D1 RT K=4 minus S1' in text
    assert 'region' not in out and match in out['secondary_errors']['region']
    assert 'section failed:' in text and match in text


def test_region_wrong_region_name_fails_section(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['regions']['H2'] = region_entry(tmp_path, 'H4')
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    out, text = run(tmp_path, str(path))
    assert 'expected region H2' in out['secondary_errors']['region'] and len(out['claims']) == 3


def test_readout_failure_keeps_claims(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['readout']['deduction-S1'] = str(tmp_path / 'missing.json')
    manifest['readout'] = {'deduction-B0': str(tmp_path / 'missing.json')}
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    out, text = run(tmp_path, str(path))
    assert len(out['claims']) == 3 and 'readout' in out['secondary_errors']
    assert 'section failed:' in text and 'D3 RT K=8 minus RT K=4' in text
    assert 'region' in out  # the other secondary section still rendered


def test_claim_validation_still_raises_with_secondary_sections(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['lr'] = {'S1': 2e-4, 'RT4': 3e-4, 'UG4': 1e-4}
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='rate of 1e-4 or 3e-4'):
        run(tmp_path, str(path))


def test_missing_readouts_marked_not_run(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['readout'] = {'deduction-B0': readout(tmp_path, 'c', 9)}
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    out, text = run(tmp_path, str(path))
    assert list(out['readout']) == ['deduction-B0']
    for name in ('deduction-S1', 'comparison-B0', 'comparison-S1'):
        assert f'| {name} | not run | not run' in text
    assert '| deduction-B0 | untrained | 9 |' in text


def test_readout_table_shows_checkpoint_seed_and_lr(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['readout'] = {'deduction-S1': readout(tmp_path, 'd', 9, {'seed': 20261019, 'learning_rate': 3e-4})}
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    out, text = run(tmp_path, str(path))
    assert out['readout']['deduction-S1']['checkpoint_settings']['seed'] == 20261019
    assert 'seed 20261019, LR 0.0003' in text


def test_dataset_recorded_standard_and_hard(tmp_path):
    out, text = run(tmp_path, data=data_dir(tmp_path, hard=False, settings={'chain_len': 6}))
    assert 'Dataset: standard' in text and out['dataset'] == {'hard': False, 'settings': {'chain_len': 6}}
    out, text = run(tmp_path, data=data_dir(tmp_path, hard=True, settings={'chain_len': 9}))
    assert 'Dataset: harder (pre-declared fallback after gate 1)' in text and out['dataset']['hard'] is True
    assert text.index('Dataset:') < text.index('## Accuracy')


def dev_rows(correct13, correct46):
    return json.dumps({'predictions': [{'id': f'{d}-{i}', 'graph_id': f'g{d}-{i}', 'd': d, 'label': 1, 'correct':
                                        i < (correct13 if d <= 3 else correct46), 'confidence': .6, 'nll': 1.,
                                        'prompt_sha256': f'p{d}-{i}', 'split': 'dev'}
                                       for d in range(1, 7) for i in range(100)]})


def test_gate_accuracies_printed(tmp_path):
    for name, vals in (('b0', (55, 30)), ('b0h', (50, 20)), ('s1', (90, 85))):
        (tmp_path / f'{name}.json').write_text(dev_rows(*vals))
    manifest = json.loads(open(build(tmp_path)).read())
    manifest['gates'] = {'b0_dev': str(tmp_path / 'b0.json'), 'b0_dev_hard': str(tmp_path / 'b0h.json'),
                         's1_dev': str(tmp_path / 's1.json')}
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    out, text = run(tmp_path, str(path))
    assert out['gates']['b0_dev']['d46'] == pytest.approx(.30)
    assert 'B0 on the harder data: 50.0 / 20.0' in text and 'Selected S1, seed 20261019: 90.0 / 85.0' in text
    assert text.index('Gate inputs') < text.index('## Accuracy')
    del manifest['gates']['b0_dev_hard']
    path.write_text(json.dumps(manifest))
    out, text = run(tmp_path, str(path))
    assert 'harder data' not in text and 'b0_dev_hard' not in out['gates']


def test_no_em_dash(tmp_path):
    assert '—' not in run(tmp_path)[1]


def test_task_requires_the_three_preregistered_seeds(tmp_path):
    manifest = json.loads(open(build(tmp_path)).read())
    del manifest['seeds']['20261021']
    path = tmp_path / 'm2.json'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='pre-registered seeds'):
        run(tmp_path, str(path))
