import importlib
import json
import random
import zlib
from dataclasses import replace

import pytest

from jevprobe.data.transitive import sample_example
from jevprobe.data.vocab import name_pool
from jevprobe.loop_data import decision_record, endpoint_cue, read_records, sha
from jevprobe.loop_runtime import MODEL, REVISION, read_prepared

long = importlib.import_module('scripts.prepare_long_chains')


class Tokenizer:
    """Deterministic word-level stand-in; the real tokenizer is only used by the CLI."""
    def encode(self, text, **kwargs):
        return [zlib.crc32(w.encode()) % 5000 + 1 for w in text.split()]


def test_generator_matches_pilot_generator_when_given_the_pilot_chain_length():
    for d in (1, 3, 6):
        for answer in (True, False):
            old = sample_example(d, answer, 'train', random.Random(7), 'u')
            new = long.sample_long(d, answer, 'train', random.Random(7), 'u', n_main=24)
            assert new == old


def test_long_example_shape_interior_query_and_depth_range():
    for d in range(1, 13):
        for answer in (True, False):
            ex = long.sample_long(d, answer, 'test', random.Random(d), f'u{d}')
            assert len(ex.chain) == 48 and len(ex.distractors) == 3 and len(ex.premises) == 49
            assert len(set(ex.chain + ex.distractors)) == 51
            assert set(ex.chain + ex.distractors) <= set(name_pool('test'))
            assert abs(ex.rank_x - ex.rank_y) == d
            assert min(min(r, 47 - r) for r in (ex.rank_x, ex.rank_y)) >= d + 1
            assert not endpoint_cue(ex)['available']
            long.audit_long(ex)
    with pytest.raises(ValueError):
        long.sample_long(13, True, 'train', random.Random(0), 'u')


def test_audit_rejects_wrong_label_vocabulary_cue_and_edge_set():
    ex = long.sample_long(5, True, 'train', random.Random(3), 'u')
    with pytest.raises(ValueError, match='gold label'):
        long.audit_long(replace(ex, answer=False))
    with pytest.raises(ValueError, match='vocabulary'):
        long.audit_long(replace(ex, split='test'))
    with pytest.raises(ValueError, match='edge set|cue'):
        long.audit_long(replace(ex, premises=ex.premises[1:]))
    endpoint = replace(ex, x=ex.chain[0])
    with pytest.raises(ValueError):
        long.audit_long(endpoint)


def test_record_is_identical_in_format_to_pilot_records_and_longer():
    ex = long.sample_long(4, False, 'train', random.Random(1), 'u')
    r = long.long_record(ex, 'dev', Tokenizer(), max_length=4096)
    assert set(r) == set(decision_record(sample_example(2, True, 'train', random.Random(1), 'p'), 'dev',
                                         Tokenizer()))
    assert r['n_premises'] == 49 and r['split'] == 'dev' and r['endpoint_cue']['available'] is False
    pilot = decision_record(sample_example(4, False, 'train', random.Random(1), 'p'), 'dev', Tokenizer())
    assert r['n_tokens'] > 1.5 * pilot['n_tokens']
    # The pilot tree's audit must be left untouched by the temporary substitution.
    from jevprobe import loop_data
    assert loop_data.audit_example.__module__ == 'jevprobe.loop_data'
    with pytest.raises(ValueError):
        loop_data.audit_example(ex)


def prepare(per_depth=10, **kw):
    return long.prepare_long(Tokenizer(), reference={}, dev_per_depth=per_depth, final_per_depth=per_depth,
                             max_length=4096, **kw)


def test_prepare_balanced_cells_one_question_per_graph_vocab_and_audits():
    files, audits = prepare(surface=True)
    assert set(files) == {'dev-long', 'final-long'}
    for name, vocab, role in (('dev-long', 'train', 'dev'), ('final-long', 'test', 'final')):
        rows = files[name]
        assert len(rows) == 120 and len({r['graph_id'] for r in rows}) == 120
        assert {r['split'] for r in rows} == {role} and {r['vocabulary_split'] for r in rows} == {vocab}
        for d in range(1, 13):
            cell = [r for r in rows if r['d'] == d]
            assert len(cell) == 10 and sum(r['answer'] for r in cell) == 5
        a = audits[name]
        assert a['endpoint_cue_available'] == 0 and a['n'] == 120
        assert set(a['tokens_by_depth']) == {str(d) for d in range(1, 13)}
        assert all(v['min'] <= v['max'] for v in a['tokens_by_depth'].values())
        assert set(a['surface']['rank_x_auroc']) == {str(d) for d in range(1, 13)}
        assert a['surface']['endpoint_cover'] == {str(d): 0.0 for d in range(1, 13)}
    assert audits['overlap']['dev-long_vs_final-long'] == 0
    keys = lambda n: {r['graph_id'] for r in files[n]}
    assert not keys('dev-long') & keys('final-long')


def test_overlap_with_reference_is_refused_for_graph_prompt_and_tokens():
    files, _ = prepare()
    row = files['dev-long'][0]
    for kind in ('graph_id', 'prompt_sha256', 'tokens_sha256'):
        with pytest.raises(ValueError, match='overlap'):
            long.prepare_long(Tokenizer(), reference={'pilot': {kind: {row[kind]}}}, dev_per_depth=10,
                              final_per_depth=10, max_length=4096)


def test_odd_or_tiny_sizes_refused_and_length_limit_enforced():
    with pytest.raises(ValueError, match='balanced'):
        long.prepare_long(Tokenizer(), reference={}, dev_per_depth=3, final_per_depth=4)
    with pytest.raises(ValueError, match='prompt length'):
        long.prepare_long(Tokenizer(), reference={}, dev_per_depth=2, final_per_depth=2, max_length=50)


def test_write_freezes_and_files_load_through_read_prepared(tmp_path):
    files, audits = prepare()
    meta = {'model': MODEL, 'revision': REVISION, 'option_ids': [32, 33], 'audits': audits}
    manifest = long.write_prepared(tmp_path / 'long', files, meta)
    assert set(manifest['files']) == {'dev-long.jsonl', 'final-long.jsonl'}
    rows, m = read_prepared(tmp_path / 'long', 'dev-long')
    assert len(rows) == 120 and m == json.loads((tmp_path / 'long' / 'manifest.json').read_text())
    with pytest.raises(ValueError, match='sealed'):
        read_prepared(tmp_path / 'long', 'final-long')
    assert len(read_prepared(tmp_path / 'long', 'final-long', allow_final=True)[0]) == 120
    assert long.write_prepared(tmp_path / 'long', files, meta) == manifest


def test_generation_is_deterministic_in_seed():
    a, _ = prepare(surface=False)
    b, _ = prepare(surface=False)
    c, _ = long.prepare_long(Tokenizer(), reference={}, dev_per_depth=10, final_per_depth=10, max_length=4096,
                             dev_seed=1, final_seed=2, surface=False)
    assert a == b and a['dev-long'] != c['dev-long']


def test_plan_only_loads_nothing(capsys):
    long.main([])
    out = json.loads(capsys.readouterr().out)
    assert out['n_main'] == 48 and out['depths'] == list(range(1, 13)) and 'plan only' in out['action']
    assert sha(out) and out['per_depth'] == 100


def test_reference_never_opens_sealed_final_and_regenerates_its_graphs(tmp_path):
    from jevprobe.data.transitive import build_dataset
    from jevprobe.loop_data import graph_id
    train = tmp_path / 'train.jsonl'
    train.write_text(json.dumps({'graph_id': 'g', 'prompt_sha256': 'p', 'tokens_sha256': 't', 'id': 'i'}) + '\n')
    manifest = {'files': {'train.jsonl': sha(train.read_bytes()), 'final.jsonl': 'x', 'final-context.jsonl': 'y'},
                'settings': {'final_per_depth': 2, 'final_seed': 5}}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    keys, digest = long.reference_keys(tmp_path)  # final files do not exist: they must not be needed
    assert keys['pilot-train']['graph_id'] == {'g'}
    regenerated = [v for k, v in keys.items() if k.startswith('pilot-final')][0]['graph_id']
    assert regenerated == {graph_id(e) for e in build_dataset(2, 'test', 5)}
    train.write_text('tampered')
    with pytest.raises(ValueError, match='hash changed'):
        long.reference_keys(tmp_path)
