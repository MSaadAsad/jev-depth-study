"""JevBench public items through the loop wrapper: prompt mapping, variable option counts, identity checks."""
import hashlib
import json

import pytest
import torch
from jevk5.prompt import LETTERS, decision_options, prompt_text

from jevprobe.data.transitive import build_dataset
from jevprobe.loop_data import prepare_records
from jevprobe.loop_runtime import MODEL, REVISION, loop_config, provenance
from jevprobe.loop_training import TrainSettings, fit, read_checkpoint
from jevprobe.looped import LoopConfig, LoopedDecision
from test_looped import tiny

OPTIONS = [10, 11]


class Tokenizer:
    """Letters A..P are single tokens 10..25; longer text maps to a sampled, text-dependent sequence."""
    def encode(self, text, add_special_tokens=False):
        if len(text) == 1 and text in LETTERS:
            return [10 + LETTERS.index(text)]
        step = max(1, len(text) // 24)
        return [1 + (ord(c) % 9) for c in text[::step]][:32]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        system, user = messages
        return prompt_text(json.loads(user['content'])['evidence'], json.loads(user['content'])['criterion'],
                           [o['description'] for o in json.loads(user['content'])['options']])


def item(uid, qtype, expected, *, criteria=None, labels=None, state='Some text.', group=None):
    question = {'type': qtype, 'instructions': f'Question {uid}?', 'criteria': criteria}
    if labels is None:
        labels = ['no', 'yes'] if qtype == 'noul' else (
            [str(i) for i in range(len(criteria))] if qtype == 'score' else sorted(criteria, reverse=True))
    return {'expected': expected, 'family': 'fam', 'group': group, 'id': uid, 'labels': labels,
            'provenance': {'exclude_reason': None}, 'question': question, 'split': 'public', 'state': state}


TIER_ITEMS = {
    'easy.jsonl': [item('easy-1', 'noul', 'yes', criteria={'false': 'Not so', 'true': 'So'}),
                   item('easy-2', 'choice', 'b', criteria={'a': 'First', 'b': 'Second', 'c': ''})],
    'original.jsonl': [item('std-1', 'score', 2, criteria=['low', 'mid', 'high'], group='g1'),
                       item('std-2', 'noul', 'no', group='g1')],
    'hard.jsonl': [item('hard-1', 'choice', 'd', criteria={k: k.upper() for k in 'abcdef'},
                        state={'policy': 'Rule 1', 'facts': ['x', 'y']}),
                   item('hard-2', 'choice', 'q', criteria={'p': 'P', 'q': 'Q', 'r': 'R', 's': 'S'})],
}


@pytest.fixture
def module():
    from scripts import evaluate_jevbench
    return evaluate_jevbench


@pytest.fixture
def items_dir(tmp_path, monkeypatch, module):
    path = tmp_path / 'public'
    path.mkdir()
    pins = {}
    for name, rows in TIER_ITEMS.items():
        data = ''.join(json.dumps(r) + '\n' for r in rows).encode()
        (path / name).write_bytes(data)
        pins[name] = (len(rows), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(module, 'PUBLIC_FILES', pins)
    return path


# Item mapping: JevK5's own option mapping and prompt; JevBench's label space.

def test_options_follow_jevk5_mapping_and_jevbench_labels(module):
    noul = item('n', 'noul', 'yes', criteria={'false': 'Not so', 'true': 'So'})['question']
    ids, labels, texts = module.options(noul)
    assert ids == ['true', 'false'] and labels == ['yes', 'no']
    assert texts == [t for _, t in decision_options(noul)] == ['true: So', 'false: Not so']
    bare = module.options({'type': 'noul', 'instructions': 'x', 'criteria': None})
    assert bare[2] == ['true: The proposition is true.', 'false: The proposition is false.']
    choice = {'type': 'choice', 'instructions': 'x', 'criteria': {'b': 'Bee', 'a': ''}}
    assert module.options(choice) == (['b', 'a'], ['b', 'a'], ['b: Bee', 'a: a'])
    score = {'type': 'score', 'instructions': 'x', 'criteria': ['low', 'high']}
    assert module.options(score) == (['0', '1'], ['0', '1'], ['0: low', '1: high'])


def test_load_items_renders_jevk5_prompts_by_tier(module, items_dir):
    items = module.load_items(items_dir)
    assert [i['id'] for i in items] == ['easy-1', 'easy-2', 'std-1', 'std-2', 'hard-1', 'hard-2']
    assert [i['tier'] for i in items] == ['easy', 'easy', 'standard', 'standard', 'hard', 'hard']
    assert [i['n_options'] for i in items] == [2, 3, 3, 2, 6, 4]
    hard = items[4]
    raw = TIER_ITEMS['hard.jsonl'][0]
    texts = [t for _, t in decision_options(raw['question'])]
    assert hard['prompt'] == prompt_text(raw['state'], raw['question']['instructions'], texts)
    assert '"evidence": {"policy": "Rule 1", "facts": ["x", "y"]}' in hard['prompt']
    assert '"letter": "F"' in hard['prompt'] and '"letter": "G"' not in hard['prompt']
    assert items[2]['expected'] == '2' and items[0]['expected'] == 'yes'
    assert items[0]['labels'] == ['yes', 'no'] and items[1]['labels'] == ['a', 'b', 'c']
    assert items[1]['group'] is None and items[2]['group'] == 'g1'


def test_load_items_rejects_changed_files_and_bad_records(module, items_dir, monkeypatch):
    (items_dir / 'easy.jsonl').write_bytes((items_dir / 'easy.jsonl').read_bytes() + b'\n')
    with pytest.raises(ValueError, match='hash'):
        module.load_items(items_dir)
    for broken, message in [(dict(item('x', 'choice', 'zz', criteria={'a': 'A', 'b': 'B'})), 'expected'),
                            (dict(item('x', 'choice', 'a', criteria={'a': 'A', 'b': 'B'}, labels=['a', 'c'])),
                             'label'),
                            (dict(item('x', 'noul', None)), 'expected'),
                            (dict(item('x', 'noul', 'yes'), split='private'), 'public'),
                            (dict(item('x', 'choice', 'a', criteria={c: c for c in 'abcdefghijklmnopq'})), '16')]:
        data = (json.dumps(broken) + '\n').encode()
        (items_dir / 'easy.jsonl').write_bytes(data)
        monkeypatch.setitem(module.PUBLIC_FILES, 'easy.jsonl', (1, hashlib.sha256(data).hexdigest()))
        with pytest.raises(ValueError, match=message):
            module.load_items(items_dir)
    data = (json.dumps(item('hard-1', 'noul', 'yes')) + '\n').encode()  # duplicate ID across tiers
    (items_dir / 'easy.jsonl').write_bytes(data)
    monkeypatch.setitem(module.PUBLIC_FILES, 'easy.jsonl', (1, hashlib.sha256(data).hexdigest()))
    with pytest.raises(ValueError, match='unique'):
        module.load_items(items_dir)


def test_choose_breaks_ties_like_jevbench_and_rejects_non_finite(module):
    assert module.choose(['b', 'a', 'c'], [1., 3., 2.]) == 'a'
    assert module.choose(['yes', 'no'], [2., 2.]) == 'no'  # JevBench: lexicographically smallest label
    with pytest.raises(ValueError, match='finite'):
        module.choose(['a', 'b'], [float('nan'), 1.])


def test_letter_ids_single_tokens(module):
    assert module.letter_token_ids(Tokenizer(), 6) == [10, 11, 12, 13, 14, 15]

    class Split(Tokenizer):
        def encode(self, text, add_special_tokens=False):
            return [3, 4] if text == 'C' else super().encode(text)
    with pytest.raises(ValueError, match='single token'):
        module.letter_token_ids(Split(), 3)


# Variable option counts without changing src: project the last state onto the question's letters.

CONFIGS = [LoopConfig('L4', applications=1, rank=0, gated=False),
           LoopConfig('L4', applications=1, rank=2, alpha=4., gated=False),
           LoopConfig('L4', applications=4, rank=2, alpha=4., gated=True),
           LoopConfig('L4', applications=2, rank=2, alpha=4., gated=True, independent=True)]


@pytest.mark.parametrize('config', CONFIGS)
def test_option_logits_match_loop_forward_for_two_letters(module, config):
    model = LoopedDecision(tiny(), OPTIONS, config)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(0, .3)
    ids = torch.randint(1, 64, (1, 11))
    for k in sorted({1, config.applications}) if not config.independent else [config.applications]:
        with torch.no_grad():
            expected = model(ids, applications=k)[0]
            actual = module.option_logits(model, ids, OPTIONS, applications=k)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        wide = module.option_logits(model, ids, list(range(10, 16)), applications=k)
        torch.testing.assert_close(wide[:2], expected, atol=1e-6, rtol=1e-6)  # matmul width may change rounding
        other = LoopedDecision(tiny(), [12, 13, 14], config)
        other.load_adapter_state(model.adapter_state())
        with torch.no_grad():
            torch.testing.assert_close(wide[2:5], other(ids, applications=k)[0], atol=1e-6, rtol=1e-6)


def test_b0_option_logits_equal_native_next_token_logits(module):
    model = tiny()
    ids = torch.randint(1, 64, (1, 9))
    with torch.no_grad():
        native = model(input_ids=ids, use_cache=False).logits[0, -1]
    loop = LoopedDecision(model, OPTIONS, loop_config('B0', 'L4', checkpointing=False))
    letters = list(range(10, 15))
    with torch.no_grad():
        torch.testing.assert_close(module.option_logits(loop, ids, letters), native[letters].float(),
                                   atol=1e-5, rtol=1e-5)


# Command line: plan only, B0, checkpoints and their identity checks.

def prepare(path):
    from scripts.prepare_loop_data import write_prepared
    files, audits = prepare_records(build_dataset(2, 'train', 55), Tokenizer(), dev_per_depth=2,
                                    final_per_depth=2, surface_audits=False)
    meta = {'model': MODEL, 'revision': REVISION, 'option_ids': OPTIONS, 'option_order': ['true', 'false'],
            'settings': {}, 'audits': audits}
    return write_prepared(path, files, meta)


@pytest.fixture
def cli(tmp_path, monkeypatch, module, items_dir):
    monkeypatch.setattr(module, 'load_loop', lambda config, option_ids, **kw: LoopedDecision(tiny(), option_ids, config))
    monkeypatch.setattr(module, 'load_tokenizer', lambda: Tokenizer())

    def run(out, *extra):
        module.main(['--items', str(items_dir), '--out', str(out), '--device', 'cpu', '--dtype', 'float32',
                     '--identity-data', str(tmp_path / 'pilot'), '--execute', *extra])
        return json.loads((out / 'evaluation.json').read_text())
    return run


@pytest.fixture
def checkpoint(tmp_path):
    manifest = prepare(tmp_path / 'pilot')
    rows = lambda split: [json.loads(x) for x in (tmp_path / 'pilot' / f'{split}.jsonl').read_text().splitlines()]
    torch.manual_seed(3)
    model = LoopedDecision(tiny(), OPTIONS, loop_config('S1', 'L4', rank=2, alpha=4., checkpointing=False))
    settings = TrainSettings(seed=5, epochs=1, learning_rate=1e-2, effective_batch=4, microbatch=2)
    fit(model, rows('train'), rows('dev'), tmp_path / 'run', settings, provenance=provenance(manifest))
    return tmp_path / 'run' / 'checkpoint.pt'


def test_plan_only_loads_nothing(module, capsys, monkeypatch):
    monkeypatch.setattr(module, 'load_loop', lambda *a, **k: pytest.fail('model loaded'))
    monkeypatch.setattr(module, 'load_items', lambda *a, **k: pytest.fail('items loaded'))
    module.main(['--applications', '4'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['action'].startswith('plan only') and plan['applications'] == 4 and plan['checkpoint'] is None


def test_b0_run_writes_predictions_and_tier_accuracy(cli, tmp_path, capsys):
    result = cli(tmp_path / 'b0')
    preds = result['predictions']
    assert [p['id'] for p in preds] == ['easy-1', 'easy-2', 'std-1', 'std-2', 'hard-1', 'hard-2']
    for p in preds:
        assert {'id', 'tier', 'family', 'type', 'correct', 'chosen', 'expected', 'n_options', 'labels',
                'logits', 'n_tokens', 'prompt_sha256', 'group'} <= set(p)
        assert len(p['logits']) == len(p['labels']) == p['n_options']
        assert p['chosen'] == max(zip(p['logits'], p['labels']), key=lambda t: (t[0], [-ord(c) for c in t[1]]))[1]
        assert p['correct'] == (p['chosen'] == p['expected'])
    m = result['metrics']
    assert m['easy']['n'] == m['standard']['n'] == m['hard']['n'] == 2 and m['all']['n'] == 6
    assert m['all']['correct'] == sum(p['correct'] for p in preds)
    assert m['hard']['accuracy'] == sum(p['correct'] for p in preds[4:]) / 2
    run = result['run']
    assert run['checkpoint_sha256'] is None and run['loop']['rank'] == 0 and run['applications'] == 1
    assert run['letter_token_ids'] == [10, 11, 12, 13, 14, 15]
    assert set(run['jevbench']['files']) == {'easy.jsonl', 'original.jsonl', 'hard.jsonl'}
    assert run['model'] == MODEL and run['revision'] == REVISION
    # Same run again is a no-op; a different configuration into the same directory is refused.
    capsys.readouterr()
    assert cli(tmp_path / 'b0') == result
    assert 'already complete' in capsys.readouterr().out
    with pytest.raises(ValueError, match='differs'):
        cli(tmp_path / 'b0', '--applications', '2')


def test_checkpoint_run_uses_trained_adapter(cli, checkpoint, tmp_path, module):
    result = cli(tmp_path / 's1', '--checkpoint', str(checkpoint))
    saved = read_checkpoint(checkpoint)
    run = result['run']
    assert run['checkpoint_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert run['training_config'] == saved['config'] and run['loop']['rank'] == 2
    model = LoopedDecision(tiny(), OPTIONS, LoopConfig(**saved['config']['loop']))
    model.load_adapter_state(saved['adapter'])
    first = result['predictions'][4]
    with torch.no_grad():
        logits = module.option_logits(model, torch.tensor([Tokenizer().encode(module.load_items(
            tmp_path / 'public')[4]['prompt'])]), list(range(10, 16)))
    assert first['logits'] == [float(v) for v in logits]
    base = cli(tmp_path / 'b0')
    assert base['predictions'][4]['logits'] != first['logits']


def tamper(checkpoint, path, edit):
    saved = read_checkpoint(checkpoint)
    edit(saved)
    torch.save(saved, path)
    return path


@pytest.mark.parametrize('edit,message', [
    (lambda s: s['config']['provenance'].update(source_sha256='0' * 64), 'source implementation changed'),
    (lambda s: s['config']['provenance'].update(revision='main'), 'different base model'),
    (lambda s: s['config']['provenance'].update(dataset_manifest_sha256='0' * 64), 'training dataset'),
    (lambda s: s['config'].update(option_ids=[11, 10]), 'option order'),
    (lambda s: s['config'].update(dev_hash='other'), 'development split'),
    (lambda s: s['config'].update(train_hash='other'), 'training split'),
    (lambda s: s.update(step=s['step'] - 1), 'unfinished'),
])
def test_checkpoint_identity_checks(cli, checkpoint, tmp_path, edit, message):
    bad = tamper(checkpoint, tmp_path / 'bad.pt', edit)
    with pytest.raises(ValueError, match=message):
        cli(tmp_path / 'bad', '--checkpoint', str(bad))
    assert not (tmp_path / 'bad' / 'evaluation.json').exists()


def test_independent_banks_refuse_other_application_counts(cli, checkpoint, tmp_path):
    def independent(saved):
        saved['config']['loop'].update(applications=2, gated=True, independent=True)
    bad = tamper(checkpoint, tmp_path / 'ind.pt', independent)
    with pytest.raises(ValueError, match='independent'):
        cli(tmp_path / 'ind', '--checkpoint', str(bad), '--applications', '3')


def test_tokenizer_check_reports_lengths_letters_and_template(module, items_dir):
    report = module.tokenizer_check(module.load_items(items_dir), Tokenizer())
    assert report['items'] == 6 and report['max_options'] == 6
    assert report['letters_single_token'] is True and report['letter_token_ids'] == [10, 11, 12, 13, 14, 15]
    assert report['chat_template_matches'] == 6
    assert set(report['tokens_by_tier']) == {'easy', 'standard', 'hard', 'all'}
    assert report['tokens_by_tier']['all']['min'] >= 1


@pytest.mark.model
def test_real_tokenizer_renders_every_public_item(module):
    """Cached JevK5 tokenizer only (no weights): `pytest -m model`; needs data/jevbench."""
    if not module.DEFAULT_ITEMS.exists():
        pytest.skip('JevBench public items not downloaded')
    report = module.tokenizer_check(module.load_items(module.DEFAULT_ITEMS), module.load_tokenizer())
    assert report['items'] == 231 and report['chat_template_matches'] == 231
    assert report['letter_token_ids'][:2] == [32, 33] and report['max_options'] == 6
    assert report['tokens_by_tier']['all']['max'] <= module.MAX_TOKENS


def test_evaluation_output_feeds_the_report(cli, tmp_path):
    from scripts import jevbench_report
    cli(tmp_path / 'b0')
    jevbench_report.main(['--evaluations', str(tmp_path / 'b0' / 'evaluation.json'), '--out', str(tmp_path / 'r'),
                          '--bootstrap', '50'])
    result = json.loads((tmp_path / 'r' / 'jevbench-report.json').read_text())
    assert result['items'] == {'easy': 2, 'standard': 2, 'hard': 2, 'all': 6}
    assert list(result['accuracy']) == ['B0'] and result['differences'] == []
