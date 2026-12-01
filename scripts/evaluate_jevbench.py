"""General decision ability: B0 and loop checkpoints on JevBench's 231 public items (easy, standard, hard).

Each item is rendered exactly as JevK5 renders a typed question (`jevk5.prompt.decision_options` for the
options, `jevk5.prompt.prompt_text` for the prompt) and read out as JevK5 reads it: the next-token logits
of the option letters A, B, ... at the last prompt token, one forward pass. The loop wrapper projects onto
the two letters it was built with, so this script takes the wrapper's final normalized last-token state and
projects it onto the letters of each question's own option count; src is unchanged. The chosen option is
the argmax (JevBench's tie rule: lexicographically smallest label); temperature calibration is omitted
because it never changes the argmax.

Without --execute this only prints the plan. The same file runs under the old tree (S1 checkpoints) with
PYTHONPATH pointing at that tree's src; the source digest check then compares against the old src.
"""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import torch
from jevk5.prompt import LETTERS, decision_options, messages, prompt_text

from jevprobe.evaluate import atomic_json, run_lock, source_digest
from jevprobe.loop_data import sha
from jevprobe.loop_runtime import MODEL, REVISION, load_loop, loop_config, read_prepared
from jevprobe.loop_training import amp, read_checkpoint, synchronize
from jevprobe.looped import LoopConfig
from jevprobe.readout import letter_ids

JEVBENCH_REPOSITORY = 'https://github.com/fstandhartinger/jevbench'
JEVBENCH_COMMIT = '609a664e81f46e03731600bd7bd9f1b7a61257c5'
TIERS = (('easy', 'easy.jsonl'), ('standard', 'original.jsonl'), ('hard', 'hard.jsonl'))
# The public v1.2 files; these hashes equal the ones in JevBench's datasets/manifest.json.
PUBLIC_FILES = {
    'easy.jsonl': (48, '231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b'),
    'original.jsonl': (72, '5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180'),
    'hard.jsonl': (111, '89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb'),
}
NOUL_LABELS = {'true': 'yes', 'false': 'no'}  # JevBench scores noul answers as yes/no
DEFAULT_ITEMS = Path('data/jevbench/repo/datasets/public')
MAX_TOKENS = 16384  # JevK5 refuses longer inputs


def options(question):
    """(option ids, JevBench labels, option texts) in JevK5's order; letter i answers option i."""
    pairs = decision_options(question)
    ids = [k for k, _ in pairs]
    labels = [NOUL_LABELS[k] for k in ids] if question['type'] == 'noul' else ids
    return ids, labels, [text for _, text in pairs]


def load_items(directory):
    items = []
    for tier, name in TIERS:
        data = (Path(directory) / name).read_bytes()
        count, digest = PUBLIC_FILES[name]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'{name}: file hash differs from the pinned JevBench public release')
        rows = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
        if len(rows) != count:
            raise ValueError(f'{name}: expected {count} items, found {len(rows)}')
        for r in rows:
            q = r['question']
            if r['split'] != 'public' or (r.get('provenance') or {}).get('exclude_reason'):
                raise ValueError(f"{r['id']}: only scored public items are evaluated")
            if q['type'] not in ('noul', 'choice', 'score'):
                raise ValueError(f"{r['id']}: unknown question type")
            ids, labels, texts = options(q)
            if len(texts) > len(LETTERS):
                raise ValueError(f"{r['id']}: more than 16 options needs JevK5's multi-pass readout")
            if len(set(labels)) != len(labels) or sorted(labels) != sorted(str(x) for x in r['labels']):
                raise ValueError(f"{r['id']}: option labels differ from the item's label set")
            if r.get('expected') is None or str(r['expected']) not in labels:
                raise ValueError(f"{r['id']}: expected answer missing or not an option")
            prompt = prompt_text(r['state'], q['instructions'], texts)
            items.append({'id': r['id'], 'tier': tier, 'family': r['family'], 'group': r.get('group'),
                          'type': q['type'], 'option_ids': ids, 'labels': labels, 'n_options': len(labels),
                          'expected': str(r['expected']), 'prompt': prompt, 'state': r['state'],
                          'instructions': q['instructions'], 'option_texts': texts})
    if len({i['id'] for i in items}) != len(items):
        raise ValueError('item IDs must be unique across tiers')
    return items


def letter_token_ids(tokenizer, count):
    ids = []
    for letter in LETTERS[:count]:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f'option letter {letter!r} is not a single token: {tokens}')
        ids.append(int(tokens[0]))
    if len(set(ids)) != len(ids):
        raise ValueError('option letters share a token')
    return ids


def tokenize(items, tokenizer, max_tokens=MAX_TOKENS):
    for i in items:
        ids = [int(t) for t in tokenizer.encode(i['prompt'], add_special_tokens=False)]
        if not ids or len(ids) > max_tokens:
            raise ValueError(f"{i['id']}: prompt length {len(ids)} is outside 1..{max_tokens}")
        i['input_ids'] = ids
    return items


def option_logits(model, input_ids, ids, applications=None):
    """LoopedDecision.forward for one unpadded sequence, projected onto arbitrary letter token IDs."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError('score one unpadded question at a time')
    h = model.hidden_states(input_ids, applications=applications)[0, -1].float()
    head = model.model.get_output_embeddings()
    with torch.autocast(device_type=h.device.type, enabled=False):
        logits = h @ head.weight[list(ids)].float().T
        if head.bias is not None:
            logits = logits + head.bias[list(ids)].float()
    return logits


def choose(labels, logits):
    """Argmax label; ties go to the lexicographically smallest label (jevbench.scoring.argmax_label)."""
    if len(labels) != len(logits) or not all(math.isfinite(v) for v in logits):
        raise ValueError('non-finite or misaligned option logits')
    best, best_value = None, -math.inf
    for label, value in sorted(zip(labels, logits)):
        if value > best_value:
            best, best_value = label, value
    return best


@torch.no_grad()
def score_items(model, items, letters, applications=None):
    device = next(model.parameters()).device
    dtype = model.decoder.embed_tokens.weight.dtype
    model.eval()
    predictions = []
    for i in items:
        ids = torch.tensor([i['input_ids']], device=device)
        synchronize(device)
        begin = time.perf_counter()
        with amp(device, dtype):
            logits = option_logits(model, ids, letters[:i['n_options']], applications)
        values = [float(v) for v in logits.cpu()]
        synchronize(device)
        seconds = time.perf_counter() - begin
        chosen = choose(i['labels'], values)
        predictions.append({'id': i['id'], 'tier': i['tier'], 'family': i['family'], 'group': i['group'],
                            'type': i['type'], 'n_options': i['n_options'], 'labels': i['labels'],
                            'expected': i['expected'], 'chosen': chosen, 'correct': chosen == i['expected'],
                            'logits': values, 'n_tokens': len(i['input_ids']),
                            'prompt_sha256': sha(i['prompt'].encode()), 'seconds': seconds})
    return predictions


def metrics(predictions):
    result = {}
    for tier in [t for t, _ in TIERS] + ['all']:
        cell = [p for p in predictions if tier in ('all', p['tier'])]
        if cell:
            correct = sum(bool(p['correct']) for p in cell)
            result[tier] = {'n': len(cell), 'correct': correct, 'accuracy': correct / len(cell)}
    return result


def check_checkpoint(saved, identity_dir, option_ids):
    """The checks of evaluate_loop.py: model, revision, option order, source digest and training data."""
    config = saved['config']
    previous = config['provenance']
    if (previous['base_model'], previous['revision']) != (MODEL, REVISION):
        raise ValueError('checkpoint belongs to a different base model')
    if list(config['option_ids']) != list(option_ids):
        raise ValueError('checkpoint option order differs from the tokenizer letters A, B')
    if previous['source_sha256'] != source_digest():
        raise ValueError('source implementation changed since training; use the frozen source checkout')
    if saved['step'] != saved['total_updates']:
        raise ValueError('checkpoint is from an unfinished training run')
    identity = json.loads((Path(identity_dir) / 'manifest.json').read_text())
    if (identity['model'], identity['revision']) != (MODEL, REVISION):
        raise ValueError('training dataset was prepared for a different checkpoint')
    if previous['dataset_manifest_sha256'] != sha(identity):
        raise ValueError('checkpoint and training dataset manifests differ')
    if list(identity['option_ids']) != list(config['option_ids']):
        raise ValueError('checkpoint option order differs from its training dataset')
    train, _ = read_prepared(identity_dir, 'train')
    dev, _ = read_prepared(identity_dir, 'dev')
    if config.get('train_hash') != sha(train):
        raise ValueError('checkpoint was not trained on this training split')
    if config.get('dev_hash') != sha(dev):
        raise ValueError('checkpoint was not trained against this development split')
    return sha(identity)


def load_tokenizer():
    import transformers
    return transformers.AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def tokenizer_check(items, tokenizer):
    """Lengths, single-token letters and agreement of the pinned prompt with the tokenizer's chat template."""
    tokenize(items, tokenizer)
    letters = letter_token_ids(tokenizer, max(i['n_options'] for i in items))
    matches = sum(tokenizer.apply_chat_template(messages(i['state'], i['instructions'], i['option_texts']),
                                                tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False) == i['prompt'] for i in items)
    lengths = {}
    for tier in [t for t, _ in TIERS] + ['all']:
        n = sorted(len(i['input_ids']) for i in items if tier in ('all', i['tier']))
        if n:
            lengths[tier] = {'n': len(n), 'min': n[0], 'median': n[len(n) // 2], 'max': n[-1], 'total': sum(n)}
    counts = {}
    for i in items:
        counts[str(i['n_options'])] = counts.get(str(i['n_options']), 0) + 1
    return {'items': len(items), 'max_options': max(i['n_options'] for i in items),
            'option_count_histogram': dict(sorted(counts.items())), 'letters_single_token': True,
            'letter_token_ids': letters, 'chat_template_matches': matches, 'tokens_by_tier': lengths}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--items', type=Path, default=DEFAULT_ITEMS, help='JevBench datasets/public directory')
    p.add_argument('--checkpoint', type=Path, help='loop checkpoint; omit for the untouched base (B0)')
    p.add_argument('--identity-data', type=Path, default=Path('data/loop-pilot'),
                   help='prepared dataset the checkpoint was trained on (identity check only; no final split read)')
    p.add_argument('--region', choices=('L1', 'L4'), default='L4', help='region of the B0 wrapper')
    p.add_argument('--applications', type=int, choices=range(1, 17), metavar='K')
    p.add_argument('--out', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    p.add_argument('--max-tokens', type=int, default=MAX_TOKENS)
    p.add_argument('--check-tokenizer', action='store_true',
                   help='render every item with the cached tokenizer and print lengths and letter checks (no weights)')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if args.check_tokenizer:
        print(json.dumps(tokenizer_check(load_items(args.items), load_tokenizer()), indent=2))
        return
    if not args.execute:
        print(json.dumps({'action': 'plan only; no items, tokenizer or weights loaded',
                          'items': str(args.items), 'checkpoint': str(args.checkpoint) if args.checkpoint else None,
                          'applications': args.applications, 'out': str(args.out) if args.out else None}, indent=2))
        return
    if args.out is None:
        p.error('--out is required for an executed evaluation')
    items = load_items(args.items)
    saved = read_checkpoint(args.checkpoint) if args.checkpoint else None
    config = LoopConfig(**saved['config']['loop']) if saved else loop_config('B0', args.region)
    k = args.applications or config.applications
    if config.independent and k != config.applications:
        raise ValueError('independent adapter banks are evaluated only at their trained application count')
    tokenizer = load_tokenizer()
    letters = letter_token_ids(tokenizer, max(i['n_options'] for i in items))
    if tuple(letters[:2]) != tuple(letter_ids(tokenizer)):
        raise ValueError('letters A, B differ from the readout option IDs')
    identity = check_checkpoint(saved, args.identity_data, letters[:2]) if saved else None
    tokenize(items, tokenizer, args.max_tokens)
    run = {'evaluation': 'jevbench-public', 'loop': asdict(config), 'applications': k,
           'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if saved else None,
           'model': MODEL, 'revision': REVISION, 'source_sha256': source_digest(),
           'jevbench': {'repository': JEVBENCH_REPOSITORY, 'commit': JEVBENCH_COMMIT,
                        'files': {name: digest for name, (_, digest) in PUBLIC_FILES.items()}},
           'prompt': 'jevk5.prompt.prompt_text with jevk5.prompt.decision_options; tokenizer.encode, no special tokens',
           'readout': 'argmax of last-token letter logits in fp32; ties to the smallest label',
           'letter_token_ids': letters, 'tokens_sha256': sha([i['input_ids'] for i in items]),
           'dtype': args.dtype, 'device': args.device,
           'versions': {name: version(name) for name in ('torch', 'transformers', 'jevk5')}}
    if saved:
        run['training_config'] = saved['config']
        run['identity_manifest_sha256'] = identity
    with run_lock(args.out):
        result_path = args.out / 'evaluation.json'
        if result_path.exists():
            if json.loads(result_path.read_text())['run'] != run:
                raise ValueError('existing evaluation differs; choose a new output directory')
            print('Evaluation already complete; no model loaded.')
            return
        model = load_loop(config, letters[:2], device=args.device, dtype=args.dtype)
        if saved:
            model.load_adapter_state(saved['adapter'])
        predictions = score_items(model, items, letters, applications=k)
        result = {'metrics': metrics(predictions), 'predictions': predictions, 'run': run}
        atomic_json(result_path, result)
        print(json.dumps(result['metrics']))


if __name__ == '__main__':
    main()
