from copy import deepcopy
from dataclasses import replace
import json

import pytest

from jevprobe.data.context import context_variant
from jevprobe.data.transitive import build_dataset
from jevprobe.data.vocab import name_pool
from jevprobe.loop_data import audit_example, decision_record, endpoint_cue, graph_id, prepare_records, read_records


class Tokenizer:
    def encode(self, text, **kwargs):
        return [1, 2, 3, 4] if len(text) > 10 else [10 if text == 'A' else 11]


def test_split_aware_fillers_do_not_import_test_names_and_cue_audit():
    for split in ('train', 'test'):
        ex = build_dataset(2, split, 94, ds=[4])[0]
        full, layout = context_variant(ex, 24)
        assert all({p.greater, p.lesser} <= set(name_pool(split)) for p in full.premises)
        assert layout['disconnected_single_fact'] == 3
        assert not endpoint_cue(full)['available']
        clean, _ = context_variant(ex, 0)
        assert endpoint_cue(clean)['available']
        assert endpoint_cue(clean)['prediction'] == ex.answer
        audit_example(clean, full_context=False)
        assert graph_id(clean) == graph_id(ex)


def test_exact_labels_inverse_templates_and_prompt_only_inputs():
    ex = build_dataset(2, 'train', 21, ds=[2])[0]
    ex = replace(ex, premises=[replace(p, template_id=1) for p in ex.premises])
    r = decision_record(ex, 'train', Tokenizer())
    assert 'shorter' in r['state'] or ex.inv in r['state']
    assert r['expected'] == str(ex.answer).lower()
    assert r['label'] == (0 if ex.answer else 1)
    assert set(r['question']) == {'type', 'instructions'}
    with pytest.raises(ValueError, match='gold label'):
        audit_example(replace(ex, answer=not ex.answer))
    with pytest.raises(ValueError, match='vocabulary split'):
        audit_example(replace(ex, split='test'))
    with pytest.raises(ValueError, match='prompt length'):
        decision_record(ex, 'train', Tokenizer(), max_length=2)


def test_preparation_depth_holdout_pairing_and_graph_overlap():
    source = build_dataset(2, 'train', 55)
    files, audits = prepare_records(source, Tokenizer(), dev_per_depth=2, final_per_depth=2,
                                   surface_audits=False, include_context=True)
    assert len(files['train']) == 6
    assert {r['d'] for r in files['train']} == {1, 2, 3}
    assert len(files['dev']) == len(files['final']) == 12
    assert len(files['dev-context']) == len(files['final-context']) == 32
    sets = [{r['graph_id'] for r in files[key]} for key in ('train', 'dev', 'final')]
    assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    for role in ('dev', 'final'):
        full = {r['id']: r for r in files[role]}
        for r in files[role + '-context']:
            assert r['family_id'] == full[r['base_id']]['family_id']
            assert r['n_premises'] == r['d'] + r['off_path']
    with pytest.raises(ValueError, match='graph overlap'):
        prepare_records(source, Tokenizer(), dev_per_depth=2, final_per_depth=2,
                        historical=[source[0]], surface_audits=False)


def test_target_depth_tampering_and_final_seal(tmp_path):
    ex = build_dataset(2, 'train', 8, ds=[1])[0]
    r = decision_record(ex, 'train', Tokenizer())
    path = tmp_path / 'train.jsonl'
    path.write_text(json.dumps(r) + '\n')
    assert read_records(path, train=True) == [r]
    r['d'] = 4; path.write_text(json.dumps(r) + '\n')
    with pytest.raises(ValueError, match='depths 1..3'):
        read_records(path, train=True)
    final = tmp_path / 'final.jsonl'
    final.write_text('not even parsed')
    with pytest.raises(ValueError, match='sealed'):
        read_records(final)


def test_freeze_refuses_partial_or_changed_preparation(tmp_path):
    from scripts.prepare_loop_data import write_prepared
    target = tmp_path / 'prepared'
    meta = {'model': 'test', 'revision': 'immutable'}
    assert write_prepared(target, {'train': [{'id': 'a'}]}, meta) == write_prepared(
        target, {'train': [{'id': 'a'}]}, meta)
    with pytest.raises(ValueError, match='differs'):
        write_prepared(target, {'train': [{'id': 'b'}]}, meta)
    (target / 'train.jsonl').write_text('tampered')
    with pytest.raises(ValueError, match='changed'):
        write_prepared(target, {'train': [{'id': 'a'}]}, meta)
