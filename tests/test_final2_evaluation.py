"""A second fresh final test: evaluate existing checkpoints on a new preparation iff train/dev match."""
import json

import pytest
import torch

from jevprobe.data.transitive import build_dataset
from jevprobe.loop_data import prepare_records, sha
from jevprobe.loop_runtime import MODEL, REVISION, loop_config, provenance
from jevprobe.loop_training import TrainSettings, fit, read_checkpoint
from jevprobe.looped import LoopedDecision
from test_looped import tiny

OPTIONS = [10, 11]


class Tokenizer:
    def encode(self, text, **kwargs):
        return [1, 2, 3, 4] if len(text) > 10 else [10 if text == 'A' else 11]


def prepare(path, *, source_seed=55, dev_seed=2026101901, final_seed=2026101902):
    from scripts.prepare_loop_data import write_prepared
    files, audits = prepare_records(build_dataset(2, 'train', source_seed), Tokenizer(), dev_per_depth=2,
                                    final_per_depth=2, dev_seed=dev_seed, final_seed=final_seed,
                                    surface_audits=False)
    meta = {'model': MODEL, 'revision': REVISION, 'option_ids': OPTIONS, 'option_order': ['true', 'false'],
            'settings': {'dev_seed': dev_seed, 'final_seed': final_seed}, 'audits': audits}
    return write_prepared(path, files, meta)


def rows(path, split):
    return [json.loads(line) for line in (path / f'{split}.jsonl').read_text().splitlines()]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    original, final2 = tmp_path / 'original', tmp_path / 'final2'
    manifest = prepare(original)
    prepare(final2, final_seed=2026120101)
    prepare(tmp_path / 'other-dev', dev_seed=7, final_seed=2026120101)
    prepare(tmp_path / 'other-train', source_seed=56, final_seed=2026120101)
    config = loop_config('S1', 'L4', rank=2, alpha=4., checkpointing=False)
    torch.manual_seed(3)
    model = LoopedDecision(tiny(), OPTIONS, config)
    settings = TrainSettings(seed=5, epochs=1, learning_rate=1e-3, effective_batch=4, microbatch=2)
    fit(model, rows(original, 'train'), rows(original, 'dev'), tmp_path / 'run', settings,
        provenance=provenance(manifest))
    from scripts import evaluate_loop
    monkeypatch.setattr(evaluate_loop, 'load_loop',
                        lambda config, option_ids, **kw: LoopedDecision(tiny(), option_ids, config))
    return tmp_path, evaluate_loop


def evaluate(module, data, checkpoint, out, split='final'):
    module.main(['--data', str(data), '--split', split, '--allow-final', '--checkpoint', str(checkpoint),
                 '--out', str(out), '--device', 'cpu', '--dtype', 'float32', '--execute'])
    return json.loads((out / 'evaluation.json').read_text())


def test_final2_accepts_checkpoint_with_matching_train_and_dev(setup):
    tmp_path, module = setup
    checkpoint = tmp_path / 'run' / 'checkpoint.pt'
    config = read_checkpoint(checkpoint)['config']
    new = json.loads((tmp_path / 'final2' / 'manifest.json').read_text())
    assert new['files']['train.jsonl'] == json.loads((tmp_path / 'original/manifest.json').read_text())[
        'files']['train.jsonl']
    assert config['provenance']['dataset_manifest_sha256'] != sha(new)
    result = evaluate(module, tmp_path / 'final2', checkpoint, tmp_path / 'eval-final2')
    run = result['run']
    assert run['split'] == 'final' and run['data_sha256'] == new['files']['final.jsonl']
    assert run['provenance']['dataset_manifest_sha256'] == sha(new)
    assert run['training_data_identity'] == {
        'train_hash': config['train_hash'], 'dev_hash': config['dev_hash'], 'plan_hash': config['plan_hash'],
        'training_manifest_sha256': config['provenance']['dataset_manifest_sha256']}
    assert {r['id'] for r in result['predictions']} == {r['id'] for r in rows(tmp_path / 'final2', 'final')}
    # The original preparation keeps the unchanged same-manifest path and record.
    same = evaluate(module, tmp_path / 'original', checkpoint, tmp_path / 'eval-original')
    assert 'training_data_identity' not in same['run']


@pytest.mark.parametrize('data', ['other-dev', 'other-train'])
def test_final2_rejects_checkpoint_trained_on_other_data(setup, data):
    tmp_path, module = setup
    with pytest.raises(ValueError, match='train/dev'):
        evaluate(module, tmp_path / data, tmp_path / 'run' / 'checkpoint.pt', tmp_path / 'eval')
    assert not (tmp_path / 'eval' / 'evaluation.json').exists()


def test_final2_rejects_changed_plan_and_non_final_split(setup):
    tmp_path, module = setup
    saved = read_checkpoint(tmp_path / 'run' / 'checkpoint.pt')
    saved['config']['plan_hash'] = 'tampered'
    torch.save(saved, tmp_path / 'tampered.pt')
    with pytest.raises(ValueError, match='train/dev'):
        evaluate(module, tmp_path / 'final2', tmp_path / 'tampered.pt', tmp_path / 'eval-a')
    with pytest.raises(ValueError, match='manifests differ'):
        evaluate(module, tmp_path / 'final2', tmp_path / 'run' / 'checkpoint.pt', tmp_path / 'eval-b', split='dev')
