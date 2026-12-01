"""Prepare longer-chain dev/final splits (48-entity main chain) only with --write; defaults to a plan.

Same prompt builder, templates, answer format and interior-query rule as data/loop-pilot; the only changes are
the main-chain length (48 instead of 24) and depths 1 to 12. Existing training checkpoints are evaluated on
these splits; nothing here is used for training or selection.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import json
import random
from pathlib import Path

from jevprobe.data.transitive import Example, Premise
from jevprobe.data.vocab import PREMISE_TEMPLATES, RELATIONS, name_pool
from jevprobe.evaluate import source_digest
from jevprobe import loop_data
from jevprobe.loop_data import (decision_record, endpoint_cue, graph_id, historical_examples, reachable,
                                sha)

try:  # run as a script: the sibling module is on sys.path
    from prepare_loop_data import HISTORICAL, MODEL, REVISION, write_prepared
except ImportError:  # imported as scripts.prepare_long_chains
    from scripts.prepare_loop_data import HISTORICAL, MODEL, REVISION, write_prepared

N_MAIN = 48
N_DISTRACT = 3
DEPTHS = tuple(range(1, 13))
MAX_D = 12
PILOT_FILES = ('train', 'dev', 'final', 'dev-context', 'final-context')
SPLITS = {'dev-long': ('dev', 'train'), 'final-long': ('final', 'test')}


def valid_long_ranks(rank_x, rank_y, n_main=N_MAIN):
    """Same rule as the pilot data: both query entities lie >= d+1 hops from either main-chain endpoint."""
    d = abs(rank_x - rank_y)
    return d >= 1 and min(min(r, n_main - 1 - r) for r in (rank_x, rank_y)) >= d + 1


def sample_long(d, answer, split, rng, uid, n_main=N_MAIN, n_distract=N_DISTRACT, max_d=MAX_D):
    """Mirrors jevprobe.data.transitive.sample_example (same RNG call order) with a longer main chain."""
    if not 1 <= d <= max_d:
        raise ValueError(f'd must be in 1..{max_d}, got {d}')
    names = rng.sample(name_pool(split), n_main + n_distract)
    chain, distractors = names[:n_main], names[n_main:]
    i = rng.randint(d + 1, n_main - 2 - 2 * d)
    x, y = (chain[i], chain[i + d]) if answer else (chain[i + d], chain[i])
    relation = rng.choice(RELATIONS[split])
    pairs = [(chain[k], chain[k + 1]) for k in range(n_main - 1)]
    pairs += [(distractors[k], distractors[k + 1]) for k in range(n_distract - 1)]
    rng.shuffle(pairs)
    n_templates = len(PREMISE_TEMPLATES[split])
    premises = [Premise(g, l, rng.randrange(n_templates)) for g, l in pairs]
    return Example(uid, split, d, answer, relation.rel, relation.inv, chain, distractors, x, y, premises)


def build_long(n_per_d, split, seed, ds=DEPTHS):
    if n_per_d % 2:
        raise ValueError('n_per_d must be even for exact answer balance')
    rng = random.Random(f'{seed}-{split}-long')
    out = []
    for d in ds:
        answers = [True] * (n_per_d // 2) + [False] * (n_per_d // 2)
        rng.shuffle(answers)
        out += [sample_long(d, a, split, rng, f'{split}-long-d{d}-{k}') for k, a in enumerate(answers)]
    rng.shuffle(out)
    return out


def audit_long(ex, n_main=N_MAIN, n_distract=N_DISTRACT):
    """The checks of loop_data.audit_example, for a longer chain."""
    names = ex.chain + ex.distractors
    if len(ex.chain) != n_main or len(ex.distractors) != n_distract or len(set(names)) != n_main + n_distract:
        raise ValueError(f'expected {n_main + n_distract} unique graph entities')
    if ex.split not in ('train', 'test') or not set(names) <= set(name_pool(ex.split)):
        raise ValueError('graph uses the wrong vocabulary split')
    if (ex.rel, ex.inv) not in {(r.rel, r.inv) for r in RELATIONS[ex.split]}:
        raise ValueError('relation does not belong to the vocabulary split')
    if not valid_long_ranks(ex.rank_x, ex.rank_y, n_main) or abs(ex.rank_x - ex.rank_y) != ex.d:
        raise ValueError('invalid query distance or endpoint guard')
    if any(p.template_id not in range(len(PREMISE_TEMPLATES[ex.split])) for p in ex.premises):
        raise ValueError('invalid premise template')
    forward = reachable(ex.premises, ex.x, ex.y)
    backward = reachable(ex.premises, ex.y, ex.x)
    if (forward is None) == (backward is None):
        raise ValueError('query is disconnected or contradictory')
    if (forward is not None) != ex.answer or (forward or backward) != ex.d:
        raise ValueError('graph reachability disagrees with gold label/depth')
    expected = set(zip(ex.chain, ex.chain[1:])) | set(zip(ex.distractors, ex.distractors[1:]))
    actual = [(p.greater, p.lesser) for p in ex.premises]
    if len(actual) != n_main + n_distract - 2 or set(actual) != expected or endpoint_cue(ex)['available']:
        raise ValueError('invalid full-context edge set or exposed endpoint cue')
    return {'graph_id': graph_id(ex), 'endpoint_cue': endpoint_cue(ex)}


@contextmanager
def _long_audit():
    original = loop_data.audit_example
    loop_data.audit_example = lambda ex, full_context=True: audit_long(ex)
    try:
        yield
    finally:
        loop_data.audit_example = original


def long_record(ex, role, tokenizer, *, max_length=2048):
    """decision_record itself (identical prompt, hashes and fields), with the 24-chain audit swapped for ours."""
    with _long_audit():
        return decision_record(ex, role, tokenizer, max_length=max_length)


def reference_keys(directory):
    """graph/prompt/token/id keys of the pilot splits.

    train, dev and dev-context are read after hash verification. The sealed final and final-context files are
    never opened: their graphs are regenerated from the seed and size frozen in the pilot manifest (final-context
    reuses the final graphs, and any prompt or token overlap implies a graph overlap).
    """
    from jevprobe.data.transitive import build_dataset
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    keys = {}
    for name in ('train', 'dev', 'dev-context'):
        path = directory / f'{name}.jsonl'
        if path.name not in manifest['files']:
            continue
        data = path.read_bytes()
        if sha(data) != manifest['files'][path.name]:
            raise ValueError(f'{path}: pilot data hash changed')
        rows = [json.loads(x) for x in data.decode().splitlines() if x]
        keys[f'pilot-{name}'] = {k: {r[k] for r in rows} for k in ('graph_id', 'prompt_sha256', 'tokens_sha256', 'id')}
    settings = manifest['settings']
    final = build_dataset(settings['final_per_depth'], 'test', settings['final_seed'])
    keys['pilot-final (graphs regenerated from seed; file not opened)'] = {'graph_id': {graph_id(e) for e in final}}
    return keys, sha(manifest)


def _check_overlap(name, records, reference):
    for ref_name, ref in reference.items():
        for kind in ('graph_id', 'prompt_sha256', 'tokens_sha256', 'id'):
            shared = {r[kind] for r in records} & ref.get(kind, set())
            if shared:
                raise ValueError(f'{name}: {kind} overlap with {ref_name} ({len(shared)} shared)')


def _endpoint_cover(examples, n_main=N_MAIN):
    near = [min(min(r, n_main - 1 - r) for r in (e.rank_x, e.rank_y)) <= e.d for e in examples]
    return sum(near) / len(examples)


def surface_report(examples):
    from jevprobe.data.shortcuts import (bow_cv_acc, mention_order_acc, name_frequency_acc, rank_x_auroc)
    by_d = {}
    for e in examples:
        by_d.setdefault(e.d, []).append(e)
    metrics = {'mention_order': mention_order_acc, 'name_frequency': name_frequency_acc, 'bow_cv': bow_cv_acc,
               'endpoint_cover': _endpoint_cover, 'rank_x_auroc': rank_x_auroc}
    return {name: {str(d): fn(by_d[d]) for d in sorted(by_d)} for name, fn in metrics.items()}


def prepare_long(tokenizer, *, reference, dev_per_depth=100, final_per_depth=100, dev_seed=2026120101,
                 final_seed=2026120102, max_length=2048, surface=True):
    """Pure preparation. `reference` maps a name to {graph_id|prompt_sha256|tokens_sha256|id: set}."""
    for n in (dev_per_depth, final_per_depth):
        if n < 2 or n % 2:
            raise ValueError('split sizes must be positive and answer-balanced')
    groups = {'dev-long': ('dev', 'train', dev_per_depth, dev_seed, 'loop-long-dev'),
              'final-long': ('final', 'test', final_per_depth, final_seed, 'loop-long-final')}
    reference = dict(reference)
    files, audits = {}, {}
    for name, (role, vocab, n, seed, prefix) in groups.items():
        examples = [replace(e, uid=f'{prefix}-{seed}-{e.uid}') for e in build_long(n, vocab, seed)]
        records = [long_record(e, role, tokenizer, max_length=max_length) for e in examples]
        ids = [r['id'] for r in records]
        if len(set(ids)) != len(ids) or len({r['graph_id'] for r in records}) != len(records) \
                or len({r['prompt_sha256'] for r in records}) != len(records):
            raise ValueError(f'{name}: duplicate ID, graph or prompt (one question per graph is required)')
        _check_overlap(name, records, reference)  # earlier-prepared splits are in `reference`
        reference[name] = {k: {r[k] for r in records} for k in ('graph_id', 'prompt_sha256', 'tokens_sha256', 'id')}
        files[name] = records
        counts = Counter((r['d'], r['answer']) for r in records)
        if set(counts) != {(d, a) for d in DEPTHS for a in (False, True)} or len(set(counts.values())) != 1:
            raise ValueError(f'{name}: depth/answer cells must be complete and equal')
        tokens = {str(d): {'min': min(r['n_tokens'] for r in records if r['d'] == d),
                           'max': max(r['n_tokens'] for r in records if r['d'] == d)} for d in DEPTHS}
        audits[name] = {'n': len(records), 'seed': seed, 'vocabulary_split': vocab, 'role': role,
                        'per_depth': n, 'n_main': N_MAIN, 'n_distractor': N_DISTRACT,
                        'cells': {f'{d}/{a}': c for (d, a), c in sorted(counts.items())},
                        'n_premises': sorted({r['n_premises'] for r in records}),
                        'min_tokens': min(r['n_tokens'] for r in records),
                        'max_tokens': max(r['n_tokens'] for r in records), 'tokens_by_depth': tokens,
                        'endpoint_cue_available': sum(r['endpoint_cue']['available'] for r in records),
                        'one_question_per_graph': True, 'reachability_checked': True}
        if surface:
            from jevprobe.data.shortcuts import gate
            report = surface_report(examples)
            failures = gate(report, n)
            if failures:
                raise ValueError(f'{name}: shortcut audit requires review: {failures}')
            audits[name]['surface'] = report
            audits[name]['surface_note'] = ('rank_x_auroc is informational and rises with depth because the '
                                            'interior rule narrows the allowed start ranks, as in loop-pilot')
    audits['overlap'] = {'dev-long_vs_final-long': 0,
                         'checked_against': sorted(k for k in reference if not k.endswith('-long')),
                         'keys': ['graph_id', 'prompt_sha256', 'tokens_sha256', 'id']}
    return files, audits


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', type=Path, default=Path('data/loop-pilot'))
    p.add_argument('--out', type=Path, default=Path('data/loop-long'))
    p.add_argument('--write', action='store_true')
    p.add_argument('--per-depth', type=int, default=100)
    p.add_argument('--dev-seed', type=int, default=2026120101)
    p.add_argument('--final-seed', type=int, default=2026120102)
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--historical', type=Path, action='append', help='additional prior Example/patch-plan file')
    args = p.parse_args(argv)
    known = [Path(x) for x in HISTORICAL if Path(x).exists()]
    paths = list(dict.fromkeys(known + (args.historical or [])))
    if not args.write:
        print(json.dumps({'action': 'plan only; no tokenizer, model or datasets loaded', 'n_main': N_MAIN,
                          'n_distractor': N_DISTRACT, 'depths': list(DEPTHS), 'per_depth': args.per_depth,
                          'splits': {k: v[1] + ' vocabulary' for k, v in SPLITS.items()},
                          'pilot': str(args.pilot), 'out': str(args.out),
                          'historical_files': [str(x) for x in paths]}, indent=2))
        return
    from transformers import AutoTokenizer
    from jevprobe.readout import letter_ids
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    ids = letter_ids(tokenizer)
    reference, pilot_manifest_sha = reference_keys(args.pilot)
    reference['historical'] = {'graph_id': {graph_id(e) for e in historical_examples(paths)}}
    files, audits = prepare_long(tokenizer, reference=reference, dev_per_depth=args.per_depth,
                                 final_per_depth=args.per_depth, dev_seed=args.dev_seed,
                                 final_seed=args.final_seed, max_length=args.max_length)
    metadata = {'model': MODEL, 'revision': REVISION, 'option_ids': ids, 'option_order': ['true', 'false'],
                'kind': 'long-chains', 'source_sha256': source_digest(),
                'preparation_script_sha256': sha(Path(__file__).read_bytes()),
                'pilot_manifest_sha256': pilot_manifest_sha,
                'historical_files': {str(x): sha(x.read_bytes()) for x in paths},
                'settings': {'n_main': N_MAIN, 'n_distractor': N_DISTRACT, 'depths': list(DEPTHS),
                             'per_depth': args.per_depth, 'dev_seed': args.dev_seed,
                             'final_seed': args.final_seed, 'max_length': args.max_length},
                'audits': audits}
    write_prepared(args.out, files, json.loads(json.dumps(metadata)))
    print(f'Prepared and froze {args.out}; weights not loaded. final-long is sealed: never scored here.')


if __name__ == '__main__':
    main()
