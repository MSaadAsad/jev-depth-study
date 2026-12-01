"""Audited decision records for loop training. Does not load model weights."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from jevk5.prompt import decision_options, prompt_text

from jevprobe.data.transitive import Example, build_dataset, valid_ranks
from jevprobe.data.vocab import PREMISE_TEMPLATES, RELATIONS, name_pool
from jevprobe.prompts import _render_state, fill


def sha(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(value).hexdigest()


def graph_id(ex):
    # Whole named graph, independent of query, shuffle, wording and context dose.
    edges = list(zip(ex.chain, ex.chain[1:])) + list(zip(ex.distractors, ex.distractors[1:]))
    return sha(sorted(edges))


def reachable(premises, start, end):
    edges = {}
    for p in premises:
        edges.setdefault(p.greater, set()).add(p.lesser)
    seen, queue = {start}, deque([(start, 0)])
    while queue:
        node, distance = queue.popleft()
        for other in edges.get(node, ()):
            if other == end:
                return distance + 1
            if other not in seen:
                seen.add(other)
                queue.append((other, distance + 1))
    return None


def endpoint_cue(ex):
    votes = []
    for name, is_x in ((ex.x, True), (ex.y, False)):
        g = any(p.greater == name for p in ex.premises)
        l = any(p.lesser == name for p in ex.premises)
        if g != l:
            votes.append(g if is_x else l)
    prediction = votes[0] if votes and all(v == votes[0] for v in votes) else None
    return {'available': prediction is not None, 'prediction': prediction}


def audit_example(ex, full_context=True):
    names = ex.chain + ex.distractors
    if len(names) != 27 or len(set(names)) != 27:
        raise ValueError('expected 27 unique graph entities')
    if ex.split not in ('train', 'test') or not set(names) <= set(name_pool(ex.split)):
        raise ValueError('graph uses the wrong vocabulary split')
    if (ex.rel, ex.inv) not in {(r.rel, r.inv) for r in RELATIONS[ex.split]}:
        raise ValueError('relation does not belong to the vocabulary split')
    if not valid_ranks(ex.rank_x, ex.rank_y) or abs(ex.rank_x - ex.rank_y) != ex.d:
        raise ValueError('invalid query distance or endpoint guard')
    if any(p.template_id not in range(len(PREMISE_TEMPLATES[ex.split])) for p in ex.premises):
        raise ValueError('invalid premise template')
    forward = reachable(ex.premises, ex.x, ex.y)
    backward = reachable(ex.premises, ex.y, ex.x)
    if (forward is None) == (backward is None):
        raise ValueError('query is disconnected or contradictory')
    if (forward is not None) != ex.answer or (forward or backward) != ex.d:
        raise ValueError('graph reachability disagrees with gold label/depth')
    if full_context:
        expected = set(zip(ex.chain, ex.chain[1:])) | set(zip(ex.distractors, ex.distractors[1:]))
        actual = [(p.greater, p.lesser) for p in ex.premises]
        if len(actual) != 25 or set(actual) != expected or endpoint_cue(ex)['available']:
            raise ValueError('invalid full-context edge set or exposed endpoint cue')
    return {'graph_id': graph_id(ex), 'endpoint_cue': endpoint_cue(ex)}


def decision_record(ex, role, tokenizer, *, max_length=2048, full_context=True, base_uid=None):
    audit = audit_example(ex, full_context)
    state, _, _ = _render_state(ex)
    criterion, _ = fill('Is {x} {rel} than {y}?', {'x': ex.x, 'rel': ex.rel, 'y': ex.y})
    question = {'type': 'noul', 'instructions': criterion}
    prompt = prompt_text(state, criterion, [t for _, t in decision_options(question)])
    ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if not ids or len(ids) > max_length:
        raise ValueError(f'{ex.uid}: prompt length {len(ids)} exceeds the accepted range')
    return {'id': ex.uid, 'base_id': base_uid or ex.uid, 'split': role, 'source': 'synthetic_transitive',
            'vocabulary_split': ex.split, 'd': ex.d, 'answer': ex.answer,
            'graph_id': audit['graph_id'], 'family_id': audit['graph_id'],
            'state': state, 'question': question, 'expected': 'true' if ex.answer else 'false',
            'label': 0 if ex.answer else 1, 'input_ids': ids, 'n_tokens': len(ids),
            'prompt_sha256': sha(prompt.encode()), 'tokens_sha256': sha(ids),
            'n_premises': len(ex.premises), 'endpoint_cue': audit['endpoint_cue']}


def read_records(path, *, allow_final=False, train=False):
    path = Path(path)
    # Guard before reading labels, not merely after parsing every record.
    if ('final' in path.stem.lower()) and not allow_final:
        raise ValueError('final test is sealed; explicit allow_final is required')
    rows = [json.loads(x) for x in path.read_text().splitlines() if x]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('empty dataset or duplicate decision IDs')
    for r in rows:
        if r['split'] == 'final' and not allow_final:
            raise ValueError('final test is sealed')
        if train and (r['split'] != 'train' or r['d'] not in (1, 2, 3)):
            raise ValueError('training is restricted to train-role depths 1..3')
        prompt = prompt_text(r['state'], r['question']['instructions'],
                             [t for _, t in decision_options(r['question'])])
        if sha(prompt.encode()) != r['prompt_sha256'] or sha(r['input_ids']) != r['tokens_sha256']:
            raise ValueError('decision prompt or token hash changed')
        if r['label'] != (0 if r['answer'] else 1) or r['expected'] != ('true' if r['answer'] else 'false'):
            raise ValueError('inconsistent target')
        if not r['input_ids'] or len(r['input_ids']) != r['n_tokens']:
            raise ValueError('invalid token length')
    return rows


def historical_examples(paths):
    """Read explicit JSON/JSONL paths containing Examples or patch-plan cases."""
    def walk(obj):
        if isinstance(obj, dict):
            if {'chain', 'distractors', 'premises', 'x', 'y', 'split'} <= obj.keys():
                yield Example.from_dict(obj)
            else:
                for value in obj.values():
                    yield from walk(value)
        elif isinstance(obj, list):
            for value in obj:
                yield from walk(value)
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise ValueError(f'missing historical input: {path}')
        if path.suffix == '.jsonl':
            for line in path.read_text().splitlines():
                yield from walk(json.loads(line))
        else:
            yield from walk(json.loads(path.read_text()))


def prepare_records(source, tokenizer, *, dev_per_depth=200, final_per_depth=300,
                    dev_seed=2026101901, final_seed=2026101902, max_length=2048,
                    historical=(), include_context=False, surface_audits=True):
    """Pure preparation; callers explicitly decide whether/where to write files."""
    if dev_per_depth < 2 or final_per_depth < 2 or dev_per_depth % 2 or final_per_depth % 2:
        raise ValueError('split sizes must be positive and answer-balanced')
    train = [e for e in source if e.d <= 3]
    if not train or any(e.split != 'train' for e in train):
        raise ValueError('training source must use training vocabulary')
    groups = {'train': train,
              'dev': [replace(e, uid=f'loop-dev-{dev_seed}-{e.uid}')
                      for e in build_dataset(dev_per_depth, 'train', dev_seed)],
              'final': [replace(e, uid=f'loop-final-{final_seed}-{e.uid}')
                        for e in build_dataset(final_per_depth, 'test', final_seed)]}
    seen_graphs = {graph_id(e): 'historical' for e in historical}
    seen_prompts, seen_ids, files, audits = set(), set(), {}, {}
    for role, examples in groups.items():
        counts = Counter((e.d, e.answer) for e in examples)
        depths = (1, 2, 3) if role == 'train' else range(1, 7)
        if set(counts) != {(d, a) for d in depths for a in (False, True)}:
            raise ValueError(f'{role}: missing depth/answer cells')
        if len(set(counts.values())) != 1:
            raise ValueError(f'{role}: cells must have equal size and answer balance')
        records = []
        for ex in examples:
            record = decision_record(ex, role, tokenizer, max_length=max_length)
            gid = record['graph_id']
            if gid in seen_graphs:
                raise ValueError(f'{role}: graph overlap with {seen_graphs[gid]}')
            if record['prompt_sha256'] in seen_prompts or ex.uid in seen_ids:
                raise ValueError('duplicate prompt or ID')
            seen_graphs[gid] = role
            seen_prompts.add(record['prompt_sha256'])
            seen_ids.add(ex.uid)
            records.append(record)
        files[role] = records
        audits[role] = {'n': len(records), 'cells': {f'{d}/{a}': n for (d, a), n in sorted(counts.items())},
                        'min_tokens': min(r['n_tokens'] for r in records),
                        'max_tokens': max(r['n_tokens'] for r in records)}
        if surface_audits:
            from jevprobe.data.shortcuts import shortcut_report, gate
            n = len(examples) // len(tuple(depths))
            if n < 10:
                raise ValueError('surface audit needs at least 10 balanced examples per depth')
            report = shortcut_report(examples)
            failures = gate(report, n)
            if failures:
                raise ValueError(f'{role}: shortcut audit requires review: {failures}')
            audits[role]['surface'] = report
    if include_context:
        from jevprobe.data.context import context_variant
        for role in ('dev', 'final'):
            records = []
            for ex in groups[role]:
                if ex.d > 4:
                    continue
                for q in (0, 4, 12, 24):
                    variant, layout = context_variant(ex, q)
                    r = decision_record(variant, role, tokenizer, max_length=max_length,
                                        full_context=False, base_uid=ex.uid)
                    r['off_path'] = q
                    r['premise_types'] = layout['premise_categories']
                    r['distractor_counts'] = {key: layout[key] for key in
                                             ('off_path_main_chain', 'separate_distractor_chain',
                                              'disconnected_single_fact')}
                    records.append(r)
            files[f'{role}-context'] = records
    return files, audits
