"""Selecting base Qwen3.5-4B instead of JevK5 for the loop retrofit; the JevK5 default path is unchanged."""
import importlib
import json
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE
import pytest
import torch

from jevprobe import loop_runtime
from jevprobe.data.transitive import build_dataset
from jevprobe.loop_data import prepare_records, sha
from jevprobe.loop_runtime import (BASE_MODELS, DEFAULT_BASE_MODEL, MODEL, REVISION, base_model_identity,
                                   loop_config, provenance, read_prepared)
from jevprobe.loop_training import TrainSettings, fit, read_checkpoint
from jevprobe.looped import LoopedDecision
from test_looped import tiny

OPTIONS = [10, 11]
JEV = ('alibiserikbay/JevK5', 'c4f7fdb3aeab5582336406e78d3bef11bf98833d')
QWEN = ('Qwen/Qwen3.5-4B', '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a')
HUB = Path(HF_HUB_CACHE)


class Tokenizer:
    def encode(self, text, **kwargs):
        return [1, 2, 3, 4] if len(text) > 10 else [10 if text == 'A' else 11]


def prepare(path, key):
    from scripts.prepare_loop_data import write_prepared
    files, audits = prepare_records(build_dataset(2, 'train', 55), Tokenizer(), dev_per_depth=2,
                                    final_per_depth=2, surface_audits=False)
    repo, revision = base_model_identity(key)
    meta = {'model': repo, 'revision': revision, 'option_ids': OPTIONS, 'option_order': ['true', 'false'],
            'audits': audits}
    return write_prepared(path, files, meta)


def rows(path, split):
    return [json.loads(line) for line in (path / f'{split}.jsonl').read_text().splitlines()]


def test_registry_defaults_to_jevk5_and_pins_both_checkpoints():
    assert DEFAULT_BASE_MODEL == 'jevk5'
    assert (MODEL, REVISION) == JEV == base_model_identity('jevk5') == base_model_identity()
    assert base_model_identity('qwen3.5-4b') == QWEN
    assert set(BASE_MODELS) == {'jevk5', 'qwen3.5-4b', 'jevk5-9b', 'jevk5-2b'}
    assert base_model_identity('jevk5-9b') == ('alibiserikbay/JevK5-9B', 'd6521a18a86999190e9d775c915af3d6d6772fc4')
    assert base_model_identity('jevk5-2b') == ('alibiserikbay/JevK5-2B', '7922d1f55df137b72ef763fced56fd09efc5e99d')
    assert BASE_MODELS['jevk5-9b'].data == Path('data/loop-pilot-9b')
    assert BASE_MODELS['jevk5-2b'].data == Path('data/loop-pilot-2b')
    assert BASE_MODELS['jevk5'].data == Path('data/loop-pilot')
    assert BASE_MODELS['qwen3.5-4b'].data == Path('data/loop-pilot-qwen')
    with pytest.raises(ValueError, match='unknown base model'):
        base_model_identity('Qwen/Qwen3.5-4B')


def test_read_prepared_and_provenance_use_the_selected_model(tmp_path):
    prepare(tmp_path / 'jev', 'jevk5')
    qwen = prepare(tmp_path / 'qwen', 'qwen3.5-4b')
    assert read_prepared(tmp_path / 'jev', 'dev')[0]  # default path unchanged
    with pytest.raises(ValueError, match='different checkpoint'):
        read_prepared(tmp_path / 'qwen', 'dev')
    with pytest.raises(ValueError, match='different checkpoint'):
        read_prepared(tmp_path / 'jev', 'dev', base_model='qwen3.5-4b')
    dev, manifest = read_prepared(tmp_path / 'qwen', 'dev', base_model='qwen3.5-4b')
    assert manifest == qwen and len(dev) == 12
    recorded = provenance(manifest, base_model='qwen3.5-4b')
    assert (recorded['base_model'], recorded['revision']) == QWEN
    assert (provenance(manifest)['base_model'], provenance(manifest)['revision']) == JEV


def test_load_loop_loads_the_selected_checkpoint_offline(monkeypatch):
    calls = []

    def fake_load(repo, device, dtype, revision, local_files_only):
        calls.append((repo, revision, local_files_only))
        return tiny(), Tokenizer()
    monkeypatch.setattr(loop_runtime, 'load_model', fake_load)
    config = loop_config('B0', 'L4')
    loop_runtime.load_loop(config, OPTIONS, device='cpu', dtype='float32')
    loop = loop_runtime.load_loop(config, OPTIONS, device='cpu', dtype='float32', base_model='qwen3.5-4b')
    assert calls == [(*JEV, True), (*QWEN, True)]
    assert isinstance(loop, LoopedDecision)
    with pytest.raises(ValueError, match='unknown base model'):
        loop_runtime.load_loop(config, OPTIONS, device='cpu', dtype='float32', base_model='other')


@pytest.mark.parametrize('script', ['scripts.prepare_loop_data', 'scripts.train_loop', 'scripts.evaluate_loop'])
def test_cli_plans_name_the_selected_model_and_its_data(script, capsys):
    module = importlib.import_module(script)
    module.main(['--base-model', 'qwen3.5-4b'])
    plan = json.loads(capsys.readouterr().out)
    assert 'plan only' in plan['action'] and plan['base_model'] == {'key': 'qwen3.5-4b', 'repo': QWEN[0],
                                                                     'revision': QWEN[1]}
    module.main([])
    plan = json.loads(capsys.readouterr().out)
    assert plan['base_model']['repo'] == JEV[0]
    with pytest.raises(SystemExit):
        module.main(['--base-model', 'Qwen/Qwen3.5-4B'])


def test_cli_default_data_follows_the_selected_model(capsys):
    from scripts import evaluate_loop, prepare_loop_data, train_loop
    prepare_loop_data.main(['--base-model', 'qwen3.5-4b'])
    assert json.loads(capsys.readouterr().out)['out'] == 'data/loop-pilot-qwen'
    prepare_loop_data.main([])
    assert json.loads(capsys.readouterr().out)['out'] == 'data/loop-pilot'
    train_loop.main(['--base-model', 'qwen3.5-4b', '--arm', 'RT4', '--region', 'L4', '--lr', '3e-4'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['data'] == 'data/loop-pilot-qwen'
    assert plan['out'] == 'runs/loop-base-qwen/RT4-L4-lr0.0003-seed20261019'
    train_loop.main(['--arm', 'RT4', '--region', 'L4', '--lr', '3e-4'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['data'] == 'data/loop-pilot' and plan['out'] == 'runs/loop-pilot/RT4-L4-lr0.0003-seed20261019'
    evaluate_loop.main(['--base-model', 'qwen3.5-4b'])
    assert json.loads(capsys.readouterr().out)['data'] == 'data/loop-pilot-qwen'


def test_prepare_loads_the_selected_tokenizer_offline(monkeypatch):
    import transformers
    from scripts import prepare_loop_data
    seen = []

    def stop(repo, revision, local_files_only):
        seen.append((repo, revision, local_files_only))
        raise RuntimeError('tokenizer requested')
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', stop)
    for argv, expected in [([], JEV), (['--base-model', 'qwen3.5-4b'], QWEN)]:
        with pytest.raises(RuntimeError, match='tokenizer requested'):
            prepare_loop_data.main(['--write', '--out', 'unused', *argv])
        assert seen[-1] == (*expected, True)


def test_reference_comparison_reports_identical_and_differing_rows(tmp_path):
    from scripts.prepare_loop_data import encode, reference_comparison
    reference = prepare(tmp_path / 'jev', 'jevk5')
    files = {split: rows(tmp_path / 'jev', split) for split in ('train', 'dev')}
    final_sha = reference['files']['final.jsonl']
    same = reference_comparison(files | {'final': [{'sealed': True}]}, tmp_path / 'jev')
    assert same['identical_files'] == ['dev.jsonl', 'train.jsonl']
    assert same['differing_files'] == ['final.jsonl'] and same['row_differences'] == {}
    assert same['reference_manifest_sha256'] == sha(reference)
    assert same['reference_model'] == {'model': JEV[0], 'revision': JEV[1]}
    assert same['reference_files'] == {name: reference['files'][name] for name in
                                       ('dev.jsonl', 'final.jsonl', 'train.jsonl')}
    assert final_sha  # the final split is compared by recorded hash only
    changed = json.loads(json.dumps(files))
    changed['dev'][0]['input_ids'] = changed['dev'][0]['input_ids'] + [5]
    changed['dev'][1]['n_tokens'] += 1
    diff = reference_comparison(changed, tmp_path / 'jev')
    assert diff['identical_files'] == ['train.jsonl'] and diff['differing_files'] == ['dev.jsonl']
    assert diff['row_differences'] == {'dev.jsonl': {'rows': 12, 'rows_differing': 2, 'missing_ids': 0,
                                                     'extra_ids': 0,
                                                     'fields': {'input_ids': 1, 'n_tokens': 1}}}
    assert encode(files)['dev.jsonl'] == (tmp_path / 'jev' / 'dev.jsonl').read_bytes()


def test_reference_comparison_never_reads_a_sealed_final_file(tmp_path, monkeypatch):
    from scripts.prepare_loop_data import reference_comparison
    prepare(tmp_path / 'jev', 'jevk5')
    files = {split: rows(tmp_path / 'jev', split) for split in ('train', 'dev')}
    for method in ('read_bytes', 'read_text', 'open'):
        original = getattr(Path, method)

        def guarded(self, *a, _original=original, **k):
            if self.name.startswith('final'):
                pytest.fail(f'opened sealed file {self}')
            return _original(self, *a, **k)
        monkeypatch.setattr(Path, method, guarded)
    result = reference_comparison(files | {'final': [{'x': 1}]}, tmp_path / 'jev')
    assert 'final.jsonl' in result['differing_files'] and 'final.jsonl' not in result['row_differences']


def test_reference_comparison_checks_reference_train_dev_hashes(tmp_path):
    from scripts.prepare_loop_data import reference_comparison
    prepare(tmp_path / 'jev', 'jevk5')
    files = {split: rows(tmp_path / 'jev', split) for split in ('train', 'dev')}
    (tmp_path / 'jev' / 'dev.jsonl').write_text('tampered')
    with pytest.raises(ValueError, match='differs from its manifest'):
        reference_comparison(files, tmp_path / 'jev')


@pytest.fixture
def trained(tmp_path, monkeypatch):
    """One tiny S1 checkpoint per base model, trained through the CLI on that model's data."""
    from scripts import evaluate_loop, train_loop
    data = {'jevk5': tmp_path / 'jev', 'qwen3.5-4b': tmp_path / 'qwen'}
    for key, path in data.items():
        prepare(path, key)
    loaded = []

    def fake_load(config, option_ids, *, device, dtype, seed=20261019, base_model='jevk5'):
        loaded.append(base_model)
        return LoopedDecision(tiny(), option_ids, config)
    monkeypatch.setattr(train_loop, 'load_loop', fake_load)
    monkeypatch.setattr(evaluate_loop, 'load_loop', fake_load)
    runs = {}
    for key, path in data.items():
        out = tmp_path / f'run-{key}'
        train_loop.main(['--execute', '--base-model', key, '--data', str(path), '--arm', 'S1', '--region', 'L4',
                         '--lr', '3e-4', '--epochs', '1', '--effective-batch', '4', '--microbatch', '4',
                         '--device', 'cpu', '--dtype', 'float32', '--no-checkpointing', '--out', str(out)])
        runs[key] = out / 'checkpoint.pt'
    assert loaded == ['jevk5', 'qwen3.5-4b']
    return {'data': data, 'runs': runs, 'tmp': tmp_path, 'loaded': loaded, 'evaluate': evaluate_loop}


def test_trained_checkpoints_record_their_base_model(trained):
    for key, path in trained['runs'].items():
        recorded = read_checkpoint(path)['config']['provenance']
        assert (recorded['base_model'], recorded['revision']) == base_model_identity(key)
    jev, qwen = (read_checkpoint(trained['runs'][k])['config'] for k in ('jevk5', 'qwen3.5-4b'))
    assert jev['train_hash'] == qwen['train_hash'] and jev['dev_hash'] == qwen['dev_hash']
    assert jev['provenance']['dataset_manifest_sha256'] != qwen['provenance']['dataset_manifest_sha256']


def evaluate(trained, key, data_key, checkpoint_key, out):
    trained['evaluate'].main(['--execute', '--base-model', key, '--data', str(trained['data'][data_key]),
                              '--checkpoint', str(trained['runs'][checkpoint_key]), '--out',
                              str(trained['tmp'] / out), '--device', 'cpu', '--dtype', 'float32'])
    return json.loads((trained['tmp'] / out / 'evaluation.json').read_text())


def test_each_checkpoint_evaluates_on_its_own_model_and_data(trained):
    result = evaluate(trained, 'qwen3.5-4b', 'qwen3.5-4b', 'qwen3.5-4b', 'q')
    assert (result['run']['provenance']['base_model'], result['run']['provenance']['revision']) == QWEN
    assert trained['loaded'][-1] == 'qwen3.5-4b'
    result = evaluate(trained, 'jevk5', 'jevk5', 'jevk5', 'j')
    assert result['run']['provenance']['base_model'] == JEV[0] and trained['loaded'][-1] == 'jevk5'


@pytest.mark.parametrize('key,data_key,checkpoint_key,match', [
    ('qwen3.5-4b', 'qwen3.5-4b', 'jevk5', 'different base model'),  # JevK5 checkpoint on Qwen data
    ('jevk5', 'jevk5', 'qwen3.5-4b', 'different base model'),  # Qwen checkpoint on JevK5 data
    ('jevk5', 'qwen3.5-4b', 'qwen3.5-4b', 'different checkpoint'),  # Qwen data read as JevK5
    ('qwen3.5-4b', 'jevk5', 'jevk5', 'different checkpoint'),  # JevK5 data read as Qwen
])
def test_identity_checks_reject_cross_model_use(trained, key, data_key, checkpoint_key, match):
    before = len(trained['loaded'])
    with pytest.raises(ValueError, match=match):
        evaluate(trained, key, data_key, checkpoint_key, 'bad')
    assert len(trained['loaded']) == before  # refused before any model was loaded


def test_long_identity_path_uses_the_selected_model(trained):
    ev = trained['evaluate']
    saved = read_checkpoint(trained['runs']['qwen3.5-4b'])
    qwen_manifest = json.loads((trained['data']['qwen3.5-4b'] / 'manifest.json').read_text())
    identity = ev.check_identity(saved, qwen_manifest, trained['data']['qwen3.5-4b'], base_model='qwen3.5-4b')
    assert identity == qwen_manifest
    with pytest.raises(ValueError, match='different base model'):
        ev.check_identity(saved, qwen_manifest, trained['data']['qwen3.5-4b'])
    jev = read_checkpoint(trained['runs']['jevk5'])
    with pytest.raises(ValueError, match='different base model'):
        ev.check_identity(jev, qwen_manifest, trained['data']['qwen3.5-4b'], base_model='qwen3.5-4b')


def test_training_refuses_data_prepared_for_the_other_model(trained):
    from scripts import train_loop
    with pytest.raises(ValueError, match='different checkpoint'):
        train_loop.main(['--execute', '--data', str(trained['data']['qwen3.5-4b']), '--arm', 'S1',
                         '--region', 'L4', '--device', 'cpu', '--dtype', 'float32',
                         '--out', str(trained['tmp'] / 'cross')])


def cached_config(repo, revision):
    path = HUB / f"models--{repo.replace('/', '--')}" / 'snapshots' / revision / 'config.json'
    if not path.exists():
        pytest.skip(f'{repo} config is not cached locally')
    return path


@pytest.mark.parametrize('identity', [JEV, QWEN], ids=['jevk5', 'qwen'])
def test_real_text_decoder_satisfies_the_loop_without_weights(identity):
    """The pinned configs build the region-L4 loop on the meta device: no weights are read."""
    import transformers
    from jevprobe.hooks import find_text_decoder
    cached_config(*identity)
    config = transformers.AutoConfig.from_pretrained(identity[0], revision=identity[1], local_files_only=True)
    if config.model_type in {'qwen3_5', 'qwen3_5_text'}:  # the load_model rule
        config = config.get_text_config()
    assert config.model_type == 'qwen3_5_text'
    with torch.device('meta'):
        model = transformers.Qwen3_5ForCausalLM(config)
        loop = LoopedDecision(model, (32, 33), loop_config('UG4', 'L4', checkpointing=False))
    decoder = find_text_decoder(model)
    assert decoder is model.model and decoder.config.model_type == 'qwen3_5_text'
    assert len(decoder.layers) == 32 and decoder.config.hidden_size == 2560
    assert list(decoder.config.layer_types) == (['linear_attention'] * 3 + ['full_attention']) * 8
    assert loop.adapter_names[0] == 'layers.8.mlp.gate_proj' and loop.adapter_names[-1] == 'layers.11.self_attn.o_proj'


def test_base_checkpoint_weights_cover_the_text_model_after_prefix_mapping():
    """Weight names only (safetensors index): every text-model tensor exists once language_model is dropped,
    the rule transformers 5.18 applies to qwen3_5_text checkpoints. load_model also refuses missing keys."""
    import transformers
    path = cached_config(*QWEN)
    index = json.loads((path.parent / 'model.safetensors.index.json').read_text())['weight_map']
    mapped = {k.replace('model.language_model.', 'model.', 1) for k in index if k.startswith('model.language_model.')}
    config = transformers.AutoConfig.from_pretrained(QWEN[0], revision=QWEN[1], local_files_only=True)
    with torch.device('meta'):
        model = transformers.Qwen3_5ForCausalLM(config.get_text_config())
    expected = set(model.state_dict()) - {'lm_head.weight'}
    assert config.get_text_config().tie_word_embeddings
    assert expected <= mapped


@pytest.mark.parametrize('region, span', [('H2', (4, 8)), ('H4', (12, 16))])
def test_new_regions_are_one_hybrid_unit_on_jevk5(region, span):
    """Config only (no weights): H2 (blocks 5 to 8) and H4 (blocks 13 to 16) are each one hybrid unit."""
    import transformers
    from jevprobe.hooks import find_text_decoder
    repo, revision = base_model_identity('jevk5')
    try:
        config = transformers.AutoConfig.from_pretrained(repo, revision=revision, local_files_only=True)
    except OSError:
        pytest.skip(f'{repo} config not cached')
    config = config.get_text_config()
    with torch.device('meta'):
        model = transformers.Qwen3_5ForCausalLM(config)
        loop = LoopedDecision(model, (32, 33), loop_config('R2', region, checkpointing=False))
    decoder = find_text_decoder(model)
    assert len(decoder.layers) == 32 and decoder.config.hidden_size == 2560
    assert list(decoder.config.layer_types[span[0]:span[1]]) == ['linear_attention'] * 3 + ['full_attention']
    assert loop.adapter_names[0].startswith(f'layers.{span[0]}.')
    assert loop.adapter_names[-1].startswith(f'layers.{span[1] - 1}.')


@pytest.mark.parametrize('key, layers, hidden', [('jevk5-9b', 32, 4096), ('jevk5-2b', 24, 2048)])
def test_scale_models_put_l4_on_one_hybrid_unit(key, layers, hidden):
    """Config only (no weights): L4 (blocks 9 to 12) is three Gated DeltaNet blocks then one attention block."""
    import transformers
    from jevprobe.hooks import find_text_decoder
    repo, revision = base_model_identity(key)
    try:
        config = transformers.AutoConfig.from_pretrained(repo, revision=revision, local_files_only=True)
    except OSError:
        pytest.skip(f'{repo} config not cached')
    config = config.get_text_config()
    with torch.device('meta'):
        model = transformers.Qwen3_5ForCausalLM(config)
        loop = LoopedDecision(model, (32, 33), loop_config('R2', 'L4', checkpointing=False))
    decoder = find_text_decoder(model)
    assert len(decoder.layers) == layers and decoder.config.hidden_size == hidden
    assert list(decoder.config.layer_types[8:12]) == ['linear_attention'] * 3 + ['full_attention']
    assert loop.adapter_names[0].startswith('layers.8.') and loop.adapter_names[-1].startswith('layers.11.')
