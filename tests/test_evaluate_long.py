"""Evaluating existing checkpoints on the long-chain splits. Self-contained so it also runs in the old tree."""
from dataclasses import asdict
import importlib
import json
import random

import pytest

from jevprobe.data.transitive import sample_example
from jevprobe.evaluate import source_digest
from jevprobe.loop_data import decision_record, sha
from jevprobe.loop_runtime import MODEL, REVISION
from jevprobe.looped import LoopConfig, LoopedDecision
from test_looped import tiny

ev = importlib.import_module('scripts.evaluate_loop')
prep = importlib.import_module('scripts.prepare_loop_data')


class Tokenizer:
    def encode(self, text, **kwargs):
        return [1, 2, 3, 4 + len(text) % 7]


def rows(role, tag, n=4):
    out = []
    for i in range(n):
        ex = sample_example(1 + i % 3, i % 2 == 0, 'train' if role != 'final' else 'test',
                            random.Random(i + 100 * len(tag)), f'{tag}-{role}-{i}')
        out.append(decision_record(ex, role, Tokenizer()))
    return out


@pytest.fixture
def world(tmp_path):
    meta = {'model': MODEL, 'revision': REVISION, 'option_ids': [10, 11]}
    dev = rows('dev', 'pilot')
    pilot = prep.write_prepared(tmp_path / 'pilot', {'train': rows('train', 'pilot'), 'dev': dev}, meta)
    long = prep.write_prepared(tmp_path / 'long', {'dev-long': rows('dev', 'long', 6),
                                                   'final-long': rows('final', 'long', 6)}, meta)
    config = LoopConfig(rank=2, alpha=4, applications=4)
    saved = {'step': 1, 'total_updates': 1,
             'config': {'loop': asdict(config), 'option_ids': [10, 11], 'dev_hash': sha(dev),
                        'settings': {'seed': 1},
                        'provenance': {'base_model': MODEL, 'revision': REVISION,
                                       'dataset_manifest_sha256': sha(pilot), 'source_sha256': source_digest()}},
             'adapter': LoopedDecision(tiny(), (10, 11), config).adapter_state()}
    ckpt = tmp_path / 'checkpoint.pt'
    ckpt.write_bytes(b'checkpoint')
    return {'tmp': tmp_path, 'pilot': pilot, 'long': long, 'saved': saved, 'ckpt': ckpt, 'config': config}


def run(monkeypatch, world, *extra, split='dev-long', k='3', out='out', data=None, saved=None):
    monkeypatch.setattr(ev, 'read_checkpoint', lambda path: saved or world['saved'])
    monkeypatch.setattr(ev, 'load_loop', lambda config, ids, device, dtype, **kw: LoopedDecision(tiny(), (10, 11), config))
    args = ['--execute', '--data', str(data or world['tmp'] / 'long'), '--split', split, '--checkpoint',
            str(world['ckpt']), '--applications', k, '--out', str(world['tmp'] / out), '--device', 'cpu',
            '--dtype', 'float32', '--microbatch', '2', '--identity-data', str(world['tmp'] / 'pilot'), *extra]
    ev.main(args)
    return json.loads((world['tmp'] / out / 'evaluation.json').read_text())


@pytest.mark.parametrize('k', ['1', '5', '12', '16'])
def test_plan_only_accepts_long_splits_and_any_k_up_to_16(k, capsys):
    ev.main(['--split', 'dev-long', '--applications', k])
    out = json.loads(capsys.readouterr().out)
    assert out['split'] == 'dev-long' and out['applications'] == int(k)


def test_k_outside_range_and_sealed_final_long_are_refused():
    for bad in ('0', '17'):
        with pytest.raises(SystemExit):
            ev.main(['--applications', bad])
    with pytest.raises(SystemExit):
        ev.main(['--split', 'final-long'])
    with pytest.raises(SystemExit):
        ev.main(['--split', 'final-long', '--execute'])


def test_long_evaluation_verifies_identity_against_pilot_and_records_it(monkeypatch, world):
    result = run(monkeypatch, world)
    r = result['run']
    assert r['split'] == 'dev-long' and r['applications'] == 3 and len(result['predictions']) == 6
    assert r['data_sha256'] == world['long']['files']['dev-long.jsonl']
    assert r['identity_manifest_sha256'] == sha(world['pilot'])
    assert r['provenance']['dataset_manifest_sha256'] == sha(world['long'])
    assert {p['split'] for p in result['predictions']} == {'dev'}
    again = run(monkeypatch, world)  # complete result is reused without loading a model
    assert again == result


def test_identity_check_is_not_weakened(monkeypatch, world):
    base = world['saved']
    for mutate, message in [
            (lambda c: c['provenance'].update(dataset_manifest_sha256='0' * 64), 'manifests differ'),
            (lambda c: c.update(option_ids=[10, 12]), 'option order'),
            (lambda c: c['provenance'].update(source_sha256='0' * 64), 'source implementation'),
            (lambda c: c['provenance'].update(revision='other'), 'different base model'),
            (lambda c: c.update(dev_hash='0' * 64), 'development')]:
        saved = {**base, 'config': json.loads(json.dumps(base['config']))}
        mutate(saved['config'])
        saved['adapter'] = base['adapter']
        with pytest.raises(ValueError, match=message):
            run(monkeypatch, world, saved=saved, out='bad')


def test_long_data_without_pilot_identity_cannot_vouch_for_a_checkpoint(monkeypatch, world):
    # Pointing the identity check at the long manifest itself must fail: the checkpoint was trained on the pilot.
    monkeypatch.setattr(ev, 'read_checkpoint', lambda path: world['saved'])
    with pytest.raises(ValueError, match='manifests differ'):
        ev.main(['--execute', '--data', str(world['tmp'] / 'long'), '--split', 'dev-long', '--checkpoint',
                 str(world['ckpt']), '--out', str(world['tmp'] / 'x'), '--device', 'cpu', '--dtype', 'float32',
                 '--identity-data', str(world['tmp'] / 'long')])


def test_changed_pilot_dev_file_is_detected(monkeypatch, world):
    (world['tmp'] / 'pilot' / 'dev.jsonl').write_text('tampered')
    with pytest.raises(ValueError, match='hash changed'):
        run(monkeypatch, world, out='tampered')


def test_final_long_needs_allow_final_and_a_finished_run(monkeypatch, world):
    result = run(monkeypatch, world, '--allow-final', split='final-long', out='final')
    assert {p['split'] for p in result['predictions']} == {'final'}
    unfinished = {**world['saved'], 'total_updates': 5}
    with pytest.raises(ValueError, match='unfinished'):
        run(monkeypatch, world, '--allow-final', split='final-long', out='final2', saved=unfinished)


def test_pilot_splits_still_use_their_own_manifest_as_identity(monkeypatch, world):
    monkeypatch.setattr(ev, 'read_checkpoint', lambda path: world['saved'])
    monkeypatch.setattr(ev, 'load_loop', lambda config, ids, device, dtype, **kw: LoopedDecision(tiny(), (10, 11), config))
    ev.main(['--execute', '--data', str(world['tmp'] / 'pilot'), '--split', 'dev', '--checkpoint', str(world['ckpt']),
             '--applications', '2', '--out', str(world['tmp'] / 'pilot-out'), '--device', 'cpu', '--dtype', 'float32'])
    result = json.loads((world['tmp'] / 'pilot-out' / 'evaluation.json').read_text())
    assert result['run']['split'] == 'dev' and 'identity_manifest_sha256' not in result['run']
