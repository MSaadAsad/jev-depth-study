"""What does each loop pass compute? Dev-split probes, steering and bank ablation for one checkpoint.

Without --execute this prints the plan only. --check-ranks parses every dev row and checks that the
entity chain positions recovered from the premise text agree with the gold answers (no model needed).

With --execute (GPU pod), for one finished training checkpoint:
1. recover each entity's main-chain position from the premises (distractor-chain entities are marked
   and excluded), and map entity mentions, the two question names and the decision token to tokens;
2. capture the mixed residual state after every pass p = 0..K (p = 0 is the state entering the
   region; p >= 1 is the state leaving pass p) with forward pre-hooks on block 9 and block 13, and
   a one-pass layer profile (every decoder block's output, pass 1 only);
3. fit graph-grouped 5-fold cross-validated ridge probes (lambda chosen by inner 3-fold CV) trained
   on depth 1-3 rows and scored on held-out graphs of every depth: entity rank, question-name rank,
   pair order and answer;
4. steer the question-name X state along the fold-0 rank-probe direction (and a random direction of
   the same norm) after pass p, and, for independent-bank arms, skip bank j = 2..K.
Only metrics and small per-row summaries are written; activations stay in memory.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from jevprobe.data.transitive import N_DISTRACT, N_MAIN, Example, Premise
from jevprobe.data.vocab import PREMISE_TEMPLATES, QUESTION_TEMPLATE, RELATIONS
from jevprobe.evaluate import atomic_json, run_lock
from jevprobe.loop_data import audit_example, sha
from jevprobe.loop_runtime import MODEL, REVISION, load_loop, provenance, read_prepared
from jevprobe.loop_training import amp, read_checkpoint, synchronize
from jevprobe.looped import LoopConfig
from jevprobe.prompts import _render_state, render
from jevprobe.tokens import last_token_index, positions

SITES = N_MAIN + 3                      # 24 main-chain entities (by rank), question X, question Y, decision
QX, QY, DEC = N_MAIN, N_MAIN + 1, N_MAIN + 2
HEIGHTS = 1 - np.arange(N_MAIN) / (N_MAIN - 1)   # normalized chain position: 1 = greatest end, 0 = least end
TRAIN_DEPTHS = (1, 2, 3)
OUTER_FOLDS, INNER_FOLDS = 5, 3
LAMBDAS = (1e-3, 1e-2, 1e-1, 1., 10., 100.)
STEER_GRID = (-.25, -.1, .1, .25)       # change in probe-predicted height of X; + moves X toward the greater end
STEER_SEED = 20261201
RANDOM_DIRECTIONS = 8                   # random control directions per steered direction and pass
BOOTSTRAP = 2000
MAX_APPLICATIONS = 16


# ---------------------------------------------------------------- entity ranks from the premise text

def _pattern(template, fields):
    parts = re.split(r'(\{\w+\})', template)
    out = []
    for part in parts:
        key = part[1:-1] if part.startswith('{') else None
        out.append(fields[key] if key in fields else re.escape(part))
    return re.compile(''.join(out))


NAME = r'[A-Z][a-z]+'
QUESTION = _pattern(QUESTION_TEMPLATE, {'x': rf'(?P<x>{NAME})', 'y': rf'(?P<y>{NAME})', 'rel': r'(?P<rel>[a-z]+)'})


def parse_premises(state, split, rel, inv):
    """Premises in displayed order, each matched by exactly one template of the vocabulary split."""
    patterns = [_pattern(t, {'g': rf'(?P<g>{NAME})', 'l': rf'(?P<l>{NAME})',
                             'rel': re.escape(rel), 'inv': re.escape(inv)}) for t in PREMISE_TEMPLATES[split]]
    premises, pos = [], 0
    while pos < len(state):
        if premises:
            if state[pos] != ' ':
                raise ValueError(f'expected a space between premises at character {pos}')
            pos += 1
        hits = [(i, m) for i, pat in enumerate(patterns) if (m := pat.match(state, pos))]
        if len(hits) != 1:
            raise ValueError(f'premise at character {pos} matches {len(hits)} templates')
        template_id, match = hits[0]
        premises.append(Premise(match['g'], match['l'], template_id))
        pos = match.end()
    return premises


def chains(premises):
    """Greatest-first entity chains implied by greater-than-lesser edges; each must be a simple path."""
    succ, pred = {}, {}
    for p in premises:
        if p.greater == p.lesser or p.greater in succ or p.lesser in pred:
            raise ValueError('premises do not form simple chains')
        succ[p.greater], pred[p.lesser] = p.lesser, p.greater
    paths = []
    for head in sorted(n for n in succ if n not in pred):
        path = [head]
        while path[-1] in succ:
            path.append(succ[path[-1]])
        paths.append(path)
    if sum(map(len, paths)) != len(set(succ) | set(pred)):
        raise ValueError('premises contain a cycle')
    return paths


def entity_ranks(row):
    """Main-chain order (rank 0 = greatest), distractor chain, and the query ranks of one decision row."""
    q = QUESTION.fullmatch(row['question']['instructions'])
    if q is None:
        raise ValueError('question does not match the question template')
    split = row['vocabulary_split']
    inverse = {r.rel: r.inv for r in RELATIONS[split]}
    if q['rel'] not in inverse:
        raise ValueError(f"unknown relation {q['rel']!r} for vocabulary split {split!r}")
    rel, inv = q['rel'], inverse[q['rel']]
    premises = parse_premises(row['state'], split, rel, inv)
    paths = chains(premises)
    main = [p for p in paths if len(p) == N_MAIN]
    other = [p for p in paths if len(p) != N_MAIN]
    if len(main) != 1 or len(other) != 1 or len(other[0]) != N_DISTRACT:
        raise ValueError(f'expected one {N_MAIN}-entity chain and one {N_DISTRACT}-entity distractor chain')
    chain, distractors = main[0], other[0]
    x, y = q['x'], q['y']
    if x not in chain or y not in chain:
        raise ValueError('a query entity is not on the main chain')
    example = Example(row['id'], split, row['d'], row['answer'], rel, inv, chain, distractors, x, y, premises)
    return {'chain': chain, 'distractors': distractors, 'x': x, 'y': y,
            'rank_x': chain.index(x), 'rank_y': chain.index(y), 'example': example}


def end_bucket(rank):
    distance = min(rank, N_MAIN - 1 - rank)
    return min(distance, 3)


def bucket_label(bucket):
    return '3+' if bucket == 3 else str(bucket)


def rank_check(rows):
    """Answer agreement (X rel Y iff rank X < rank Y) and structural round trips on every row."""
    n, answer_agree, depth_agree, failures = len(rows), 0, 0, []
    for row in rows:
        try:
            r = entity_ranks(row)
            implied = replace(r['example'], answer=r['rank_x'] < r['rank_y'], d=abs(r['rank_x'] - r['rank_y']))
            answer_agree += implied.answer == row['answer']
            depth_agree += implied.d == row['d']
            audit = audit_example(implied)
            if _render_state(implied)[0] != row['state']:
                raise ValueError('re-rendered premises differ from the row state')
            if audit['graph_id'] != row['graph_id'] or audit['endpoint_cue'] != row['endpoint_cue']:
                raise ValueError('graph id or endpoint-cue audit differs from the prepared row')
            if sha(render(implied).text.encode()) != row['prompt_sha256']:
                raise ValueError('rendered prompt differs from the prepared prompt')
        except ValueError as exc:
            failures.append({'id': row['id'], 'error': str(exc)})
    return {'n': n, 'answer_agree': answer_agree, 'answer_agreement': answer_agree / n,
            'depth_agree': depth_agree, 'depth_agreement': depth_agree / n,
            'structural_failures': len(failures), 'failures': failures[:5],
            'distractor_entities_per_row': N_DISTRACT, 'main_chain_entities_per_row': N_MAIN}


def row_layout(row, tokenizer):
    """Token positions: last token of every main-chain entity mention, question names, decision."""
    ranks = entity_ranks(row)
    rendered = render(ranks['example'])
    if sha(rendered.text.encode()) != row['prompt_sha256']:
        raise ValueError(f"{row['id']}: rendered prompt differs from the prepared prompt")
    encoded = tokenizer(rendered.text, return_offsets_mapping=True, add_special_tokens=False)
    if list(encoded['input_ids']) != list(row['input_ids']):
        raise ValueError(f"{row['id']}: tokenizer does not reproduce the prepared token ids")
    offsets = [tuple(o) for o in encoded['offset_mapping']]
    pos = positions(rendered, offsets, ranks['chain'])
    return {'id': row['id'], 'graph_id': row['graph_id'], 'd': row['d'], 'label': row['label'],
            'answer': row['answer'], 'ids': list(row['input_ids']), 'mentions': pos.entities,
            'qx': last_token_index(offsets, *rendered.question_spans['x']),
            'qy': last_token_index(offsets, *rendered.question_spans['y']),
            'decision': pos.decision, 'rank_x': ranks['rank_x'], 'rank_y': ranks['rank_y']}


# ---------------------------------------------------------------- hooks (src is not modified)

def _device(model):
    return next(model.parameters()).device


def _collate(chunk, device):
    length = max(len(c['ids']) for c in chunk)
    ids = torch.zeros(len(chunk), length, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, c in enumerate(chunk):
        ids[i, :len(c['ids'])] = torch.tensor(c['ids'], device=device)
        mask[i, :len(c['ids'])] = 1
    return ids, mask


def _site_index(chunk, device):
    width = max(sum(map(len, c['mentions'])) + 3 for c in chunk)
    index = torch.zeros(len(chunk), width, dtype=torch.long)
    weight = torch.zeros(len(chunk), SITES, width)
    for b, c in enumerate(chunk):
        j = 0
        for site, mentions in enumerate(c['mentions']):
            for t in mentions:
                index[b, j], weight[b, site, j] = t, 1 / len(mentions)
                j += 1
        for site, key in ((QX, 'qx'), (QY, 'qy'), (DEC, 'decision')):
            index[b, j], weight[b, site, j] = c[key], 1.
            j += 1
    return index.to(device), weight.to(device)


def _gather(hidden, index, weight):
    picked = torch.gather(hidden.float(), 1, index[..., None].expand(-1, -1, hidden.shape[-1]))
    return weight @ picked


class PassStates:
    """Call fn(p, hidden) on each mixed state h_p as it enters the region (p < K) or the tail (p = K).

    The callback sees the very tensor the loop keeps as its residual, so an in-place edit at p
    changes h_p itself (including the gated mix of pass p + 1).
    """
    def __init__(self, model, fn):
        layers = model.decoder.layers
        self.entry, self.tail, self.fn, self.calls = layers[model.start - 1], layers[model.end], fn, 0

    def _hook(self, module, args):
        self.fn(self.calls, args[0])
        self.calls += 1

    def __enter__(self):
        self.handles = [self.entry.register_forward_pre_hook(self._hook),
                        self.tail.register_forward_pre_hook(self._hook)]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def hooks_clean(model):
    return all(not layer._forward_hooks and not layer._forward_pre_hooks for layer in model.decoder.layers)


def _forward(model, ids, mask, applications):
    device, dtype = _device(model), model.decoder.embed_tokens.weight.dtype
    with amp(device, dtype):
        logits = model(ids, mask, applications=applications)
    return (logits[:, 0] - logits[:, 1]).float().cpu()


@torch.no_grad()
def capture(model, layouts, *, applications, microbatch, store_dtype=torch.bfloat16):
    """Site states [rows, SITES, hidden] after every pass 0..K and the answer margin at K."""
    device, hidden = _device(model), model.decoder.config.hidden_size
    states = {p: torch.empty(len(layouts), SITES, hidden, dtype=store_dtype) for p in range(applications + 1)}
    scores = torch.empty(len(layouts))
    for start in range(0, len(layouts), microbatch):
        chunk = layouts[start:start + microbatch]
        ids, mask = _collate(chunk, device)
        index, weight = _site_index(chunk, device)

        def save(p, h):
            states[p][start:start + len(chunk)] = _gather(h, index, weight).to('cpu', store_dtype)
        with PassStates(model, save) as hooks:
            scores[start:start + len(chunk)] = _forward(model, ids, mask, applications)
        if hooks.calls != applications + 1:
            raise RuntimeError('unexpected number of loop passes')
    return {'states': states, 'scores': scores}


@contextmanager
def _one_pass(model):
    """Applications that run pass 1 only: K=1 for shared loops; for independent banks, zero the gate."""
    if not model.loop_config.independent:
        yield 1
        return
    saved = model.gate.detach().clone()
    with torch.no_grad():
        model.gate.zero_()
    try:
        yield model.loop_config.applications
    finally:
        with torch.no_grad():
            model.gate.copy_(saved)


@torch.no_grad()
def capture_profile(model, layouts, *, microbatch, store_dtype=torch.bfloat16):
    """Every decoder block's output (1-based block number) at the sites, pass 1 only."""
    device, hidden = _device(model), model.decoder.config.hidden_size
    layers = model.decoder.layers
    states = {b: torch.empty(len(layouts), SITES, hidden, dtype=store_dtype) for b in range(1, len(layers) + 1)}
    scores = torch.empty(len(layouts))
    with _one_pass(model) as applications:
        for start in range(0, len(layouts), microbatch):
            chunk = layouts[start:start + microbatch]
            ids, mask = _collate(chunk, device)
            index, weight = _site_index(chunk, device)
            seen = set()

            def hook(block):
                def save(module, args, output):
                    if block not in seen:
                        seen.add(block)
                        h = output[0] if isinstance(output, tuple) else output
                        states[block][start:start + len(chunk)] = _gather(h, index, weight).to('cpu', store_dtype)
                return save
            handles = [layer.register_forward_hook(hook(i + 1)) for i, layer in enumerate(layers)]
            try:
                scores[start:start + len(chunk)] = _forward(model, ids, mask, applications)
            finally:
                for h in handles:
                    h.remove()
            if len(seen) != len(layers):
                raise RuntimeError('a decoder block was not captured')
    return {'states': states, 'scores': scores}


@torch.no_grad()
def steered_scores(model, layouts, *, applications, pass_index, vectors, microbatch, fidelity=None):
    """Answer margins [rows, conditions] after adding vectors[c] to the question-X state h_p, p = pass_index.

    If `fidelity` is a list, one entry per condition is appended from the first batch: the change actually
    achieved at the X site (after minus before, in the model dtype) against the intended vector.
    """
    if not 1 <= pass_index <= applications:
        raise ValueError('steering pass must lie in 1..K')
    device = _device(model)
    vectors = vectors.to(device)
    scores = torch.empty(len(layouts), len(vectors))
    for start in range(0, len(layouts), microbatch):
        chunk = layouts[start:start + microbatch]
        ids, mask = _collate(chunk, device)
        for c, vector in enumerate(vectors):
            achieved = []

            def push(p, h):
                if p == pass_index:
                    for b, layout in enumerate(chunk):
                        before = h[b, layout['qx']].float().clone()
                        h[b, layout['qx']] += vector.to(h.dtype)
                        achieved.append(h[b, layout['qx']].float() - before)
            with PassStates(model, push):
                scores[start:start + len(chunk), c] = _forward(model, ids, mask, applications)
            if fidelity is not None and start == 0:
                fidelity.append(_fidelity(vector.float(), achieved))
    return scores


def _fidelity(vector, achieved):
    intended = float(vector.norm())
    if intended == 0:
        return None
    norm_difference = max(abs(float(a.norm()) - intended) / intended for a in achieved)
    vector_error = max(float((a - vector).norm()) / intended for a in achieved)
    return {'intended_norm': intended, 'norm_difference': norm_difference, 'vector_error': vector_error,
            'flag': norm_difference > .1}


@torch.no_grad()
def ablated_scores(model, layouts, *, bank, microbatch, applications=None):
    """Answer margins with pass `bank` (2..K) skipped: its region output is replaced by its input."""
    k = applications or model.loop_config.applications
    if not 2 <= bank <= k:
        raise ValueError('bank ablation applies to passes 2..K')
    device = _device(model)
    last = model.decoder.layers[model.end - 1]
    scores = torch.empty(len(layouts))
    for start in range(0, len(layouts), microbatch):
        chunk = layouts[start:start + microbatch]
        ids, mask = _collate(chunk, device)
        stash, calls = {}, [0]

        def keep(p, h):
            if p == bank - 1:
                stash['h'] = h.clone()

        def replace_output(module, args, output):
            calls[0] += 1
            if calls[0] == bank:
                return (stash['h'],) + tuple(output[1:]) if isinstance(output, tuple) else stash['h']
        handle = last.register_forward_hook(replace_output)
        try:
            with PassStates(model, keep):
                scores[start:start + len(chunk)] = _forward(model, ids, mask, k)
        finally:
            handle.remove()
    return scores


# ---------------------------------------------------------------- probes

def assign_folds(graphs, depths, k, salt):
    """Graph-grouped folds, depth-stratified by round robin over a salted hash order."""
    groups = {}
    for g, d in zip(graphs, depths):
        groups.setdefault(g, []).append(d)
    order = sorted(groups, key=lambda g: (min(groups[g]), sha(f'{salt}:{g}'.encode())))
    fold = {g: i % k for i, g in enumerate(order)}
    return [fold[g] for g in graphs]


def _fit(X, y, lambdas):
    mean = X.mean(0)
    scale = X.std(0, unbiased=False)
    scale = torch.where(scale > 1e-12 * max(1., float(scale.max())), scale, torch.ones_like(scale))
    Z = (X - mean) / scale
    intercept = y.mean()
    target = y - intercept
    n, p = Z.shape
    eye = torch.eye(min(n, p), dtype=Z.dtype, device=Z.device)
    if p <= n:
        gram, rhs = Z.T @ Z, Z.T @ target
        weights = [torch.linalg.solve(gram + n * lam * eye, rhs) for lam in lambdas]
    else:
        kernel = Z @ Z.T
        weights = [Z.T @ torch.linalg.solve(kernel + n * lam * eye, target) for lam in lambdas]
    return [{'mean': mean, 'scale': scale, 'w': w, 'b': intercept, 'gradient': w / scale, 'lambda': lam}
            for w, lam in zip(weights, lambdas)]


def predict(model, X):
    X = X.to(model['w'].device, torch.float64)
    return (((X - model['mean']) / model['scale']) @ model['w'] + model['b']).cpu().numpy()


def _select(X, y, rows, graphs, depths, lambdas):
    unique = sorted(set(rows.tolist()))
    inner = dict(zip(unique, assign_folds([graphs[r] for r in unique], [depths[r] for r in unique],
                                          INNER_FOLDS, 'inner')))
    sample_fold = np.array([inner[r] for r in rows.tolist()])
    sse = np.zeros(len(lambdas))
    for f in range(INNER_FOLDS):
        test, train = sample_fold == f, sample_fold != f
        if test.sum() == 0 or train.sum() < 2:
            continue
        for i, m in enumerate(_fit(X[train], y[train], lambdas)):
            sse[i] += float(((predict(m, X[test]) - y[test].cpu().numpy()) ** 2).sum())
    best = len(lambdas) - 1
    for i in range(len(lambdas) - 1, -1, -1):      # ties go to the stronger penalty
        if sse[i] < sse[best]:
            best = i
    return lambdas[best]


def cross_fit(X, y, rows, folds, depths, graphs, *, device, lambdas=LAMBDAS, train_depths=TRAIN_DEPTHS):
    """Out-of-fold predictions: fold f's probe is trained on other folds' depth 1-3 rows only."""
    X = X.to(device, torch.float64)
    y = y.to(device, torch.float64)
    rows = np.asarray(rows)
    sample_fold = np.asarray(folds)[rows]
    sample_depth = np.asarray(depths)[rows]
    oof = np.full(len(rows), np.nan)
    chosen, fold0 = [], None
    for f in range(max(folds) + 1):
        test = sample_fold == f
        train = (sample_fold != f) & np.isin(sample_depth, train_depths)
        if not test.any():
            continue
        if train.sum() < 2:
            raise ValueError('a probe fold has too few training samples')
        tr = torch.as_tensor(np.flatnonzero(train), device=device)
        lam = _select(X[tr], y[tr], rows[train], graphs, depths, lambdas)
        model = _fit(X[tr], y[tr], [lam])[0]
        oof[test] = predict(model, X[torch.as_tensor(np.flatnonzero(test), device=device)])
        chosen.append(lam)
        if f == 0:
            fold0 = model
    return {'oof': oof, 'lambdas': chosen, 'fold0': fold0}


def r2(pred, y):
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    if len(y) == 0:
        return None
    total = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / total) if total > 0 else None


def _spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b)[0])


def rank_metrics(pred, target, depth, rows):
    """Rank-probe metrics. Errors are in chain steps (rank units). Per end-distance bucket, R^2 is given
    against the pooled target variance; the within-bucket R^2 only compares passes within one bucket,
    because buckets 0-2 hold two extreme ranks each while bucket 3+ spans ranks 3..20."""
    pred, target, depth, rows = map(np.asarray, (pred, target, depth, rows))
    rank = np.rint((1 - target) * (N_MAIN - 1)).astype(int)
    buckets = np.array([end_bucket(r) for r in rank])
    steps = (pred - target) * (N_MAIN - 1)
    pooled = float(target.var()) if len(target) else 0.

    def errors(mask):
        if not mask.any():
            return {'mae_steps': None, 'rmse_steps': None}
        e = steps[mask]
        return {'mae_steps': float(np.abs(e).mean()), 'rmse_steps': float(np.sqrt((e ** 2).mean()))}

    def block(mask):
        out = {'n': int(mask.sum()), 'r2': r2(pred[mask], target[mask]),
               'spearman': _spearman(pred[mask], target[mask]), **errors(mask)}
        values = [_spearman(pred[mask & (rows == r)], target[mask & (rows == r)]) for r in np.unique(rows[mask])]
        values = [v for v in values if v is not None]
        out['within_graph_spearman'] = float(np.mean(values)) if values else None
        return out

    def bucket(mask):
        mse = float(((pred[mask] - target[mask]) ** 2).mean()) if mask.any() else None
        return {'n': int(mask.sum()), **errors(mask),
                'r2_pooled_variance': 1 - mse / pooled if mse is not None and pooled > 0 else None,
                'r2_within_bucket': r2(pred[mask], target[mask]),
                'spearman': _spearman(pred[mask], target[mask])}
    return {'all': block(np.ones(len(pred), bool)), 'trained': block(depth <= 3), 'extrapolation': block(depth >= 4),
            'by_end_distance': {bucket_label(b): bucket(buckets == b) for b in range(4)}}


def class_metrics(score, target, depth):
    score, target, depth = map(np.asarray, (score, target, depth))
    correct = (score > 0) == (target > 0)
    out = {'by_depth': {str(d): float(correct[depth == d].mean()) for d in sorted(set(depth.tolist()))}}
    for label, mask in (('trained', depth <= 3), ('extrapolation', depth >= 4), ('all', np.ones(len(depth), bool))):
        if mask.any():
            out[label] = float(correct[mask].mean())
    return out


def number_line(query_oof, order, depth):
    """Order X and Y by their out-of-fold question-name rank predictions (rows interleave X, Y)."""
    query_oof = np.asarray(query_oof)
    return class_metrics(query_oof[0::2] - query_oof[1::2], order, depth)


def probe_state(states, meta, *, device):
    """All four probes on one state tensor [rows, SITES, hidden]; returns metrics and fold-0 rank probes."""
    n, hidden = states.shape[0], states.shape[-1]
    rows_e = np.repeat(np.arange(n), N_MAIN)
    heights = torch.tensor(np.tile(HEIGHTS, n))
    common = dict(folds=meta['folds'], depths=meta['depths'], graphs=meta['graphs'], device=device)
    rank = cross_fit(states[:, :N_MAIN].reshape(n * N_MAIN, hidden), heights, rows_e, **common)
    q_heights = torch.tensor(HEIGHTS[np.stack([meta['rank_x'], meta['rank_y']], 1).reshape(-1)])
    rows_q = np.repeat(np.arange(n), 2)
    query = cross_fit(states[:, [QX, QY]].reshape(n * 2, hidden), q_heights, rows_q, **common)
    order = torch.tensor(np.where(np.asarray(meta['rank_x']) < np.asarray(meta['rank_y']), 1., -1.))
    pair = cross_fit(torch.cat([states[:, QX], states[:, QY]], 1), order, np.arange(n), **common)
    answer_target = torch.tensor(np.where(np.asarray(meta['answers']), 1., -1.))
    answer = cross_fit(states[:, DEC], answer_target, np.arange(n), **common)
    depth = np.asarray(meta['depths'])
    norms = states.float().norm(dim=-1)
    result = {
        'rank': {**rank_metrics(rank['oof'], heights.numpy(), depth[rows_e], rows_e), 'lambdas': rank['lambdas']},
        'query_rank': {**rank_metrics(query['oof'], q_heights.numpy(), depth[rows_q], rows_q),
                       'lambdas': query['lambdas']},
        'pair': {**class_metrics(pair['oof'], order.numpy(), depth), 'lambdas': pair['lambdas']},
        'number_line': number_line(query['oof'], order.numpy(), depth),
        'answer': {**class_metrics(answer['oof'], answer_target.numpy(), depth), 'lambdas': answer['lambdas']},
        'mean_norm': {'entity': float(norms[:, :N_MAIN].mean()), 'query_x': float(norms[:, QX].mean()),
                      'query_y': float(norms[:, QY].mean()), 'decision': float(norms[:, DEC].mean())}}
    return result, {'rank': rank['fold0'], 'query_rank': query['fold0']}


# ---------------------------------------------------------------- steering and ablation summaries

def default_steer_passes(k):
    return sorted({p for p in (1, 2, 3, 4, k) if p <= k})


def _summary(delta, base, steered, push_up, depth):
    flipped = (base > 0) != (steered > 0)
    toward = flipped & ((steered > 0) == push_up)
    sign = np.sign(delta) == (1 if push_up else -1)
    return {'mean_delta_margin': float(delta.mean()),
            'se_delta_margin': float(delta.std(ddof=1) / math.sqrt(len(delta))) if len(delta) > 1 else None,
            'predicted_sign_rate': float(sign.mean()), 'flip_rate': float(flipped.mean()),
            'flip_toward_push_rate': float(toward.mean()),
            'mean_delta_margin_trained': float(delta[depth <= 3].mean()) if (depth <= 3).any() else None,
            'mean_delta_margin_extrapolation': float(delta[depth >= 4].mean()) if (depth >= 4).any() else None}


def random_directions(scale, n, norm, seed):
    """n random directions drawn isotropically in a probe's standardized space (unit vector times 1/scale),
    mapped to raw residual units and renormalized to the given raw norm."""
    generator = torch.Generator().manual_seed(seed)
    scale = scale.detach().cpu().double()
    r = torch.randn(n, len(scale), generator=generator, dtype=torch.float64)
    raw = (r / r.norm(dim=1, keepdim=True)) / scale
    return raw / raw.norm(dim=1, keepdim=True) * norm


def bootstrap_ci(values, n_boot=BOOTSTRAP, seed=0):
    """Percentile 95% interval of the mean, resampling rows."""
    values = np.asarray(values, float)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _depth_effects(delta, depth):
    return {str(d): {'n': int((depth == d).sum()), 'mean': float(delta[depth == d].mean()),
                     'ci95': bootstrap_ci(delta[depth == d])} for d in sorted(set(depth.tolist()))}


STEERED = ('rank', 'query_rank')


def steering(model, layouts, steer_rows, probes, states, *, applications, microbatch, grid=STEER_GRID,
             n_random=RANDOM_DIRECTIONS):
    """Edit the mixed state h_p at the question-X token along each fold-0 rank-probe gradient (mention
    site and question-name site), plus random directions with the norm of the largest step."""
    subset = [layouts[i] for i in steer_rows]
    depth = np.array([l['d'] for l in subset])
    hidden = model.decoder.config.hidden_size
    base = steered_scores(model, subset, applications=applications, pass_index=applications,
                          vectors=torch.zeros(1, hidden), microbatch=microbatch)[:, 0].numpy()
    labels = np.array([l['label'] for l in subset])
    step = max(abs(d) for d in grid)
    out = {'row_ids': [l['id'] for l in subset], 'grid': list(grid), 'random_step': step, 'baseline_margin': base.tolist(),
           'baseline_accuracy': float(((base > 0) == (labels == 0)).mean()), 'passes': {}}
    for p in default_steer_passes(applications):
        g = {name: probes[p][name]['gradient'].detach().double().cpu() for name in STEERED}
        norms = {name: float(v.norm()) for name, v in g.items()}
        vectors = [d * g[name] / norms[name] ** 2 for name in STEERED for d in grid]
        randoms = {name: random_directions(probes[p][name]['scale'], n_random, step / norms[name], STEER_SEED + p)
                   for name in STEERED}
        vectors += [v for name in STEERED for v in randoms[name]]
        vectors = torch.stack(vectors).float()
        fidelity = []
        scores = steered_scores(model, subset, applications=applications, pass_index=p, vectors=vectors,
                                microbatch=microbatch, fidelity=fidelity).numpy()
        x_norm = float(states[p][steer_rows, QX].float().norm(dim=-1).mean())

        def predicted(v):
            return {name: float(g[name] @ v.double()) for name in STEERED}
        checked = [f for f in fidelity if f]
        entry = {'probe_gradient_norm': norms, 'query_x_state_mean_norm': x_norm,
                 'cosine_rank_query_rank': float(g['rank'] @ g['query_rank'] / (norms['rank'] * norms['query_rank'])),
                 'rounding': {'max_norm_difference': max(f['norm_difference'] for f in checked),
                              'max_vector_error': max(f['vector_error'] for f in checked),
                              'flag': any(f['flag'] for f in checked)},
                 'directions': {}, 'random': {'n_directions': n_random, 'step': step, 'matched_to': {}}}
        col = 0
        for name in STEERED:
            entry['directions'][name] = {}
            for d in grid:
                steered = scores[:, col]
                delta = steered - base
                entry['directions'][name][f'{d:+g}'] = {
                    **_summary(delta, base, steered, d > 0, depth),
                    'vector_norm': abs(d) / norms[name],
                    'relative_norm': abs(d) / norms[name] / x_norm if x_norm else None,
                    'predicted_change': predicted(vectors[col]), 'by_depth': _depth_effects(delta, depth),
                    'delta_margin': [round(float(v), 5) for v in delta]}
                col += 1
        for name in STEERED:
            block = scores[:, col:col + n_random]
            deltas = block - base[:, None]
            per_direction = deltas.mean(0)
            flips = ((base[:, None] > 0) != (block > 0)).mean(0)
            entry['random']['matched_to'][name] = {
                'vector_norm': step / norms[name], 'mean_delta_margin_per_direction': per_direction.tolist(),
                'mean': float(per_direction.mean()),
                'sd': float(per_direction.std(ddof=1)) if n_random > 1 else None,
                'min': float(per_direction.min()), 'max': float(per_direction.max()),
                'mean_abs': float(np.abs(per_direction).mean()),
                'flip_rate_per_direction': flips.tolist(), 'flip_rate_mean': float(flips.mean()),
                'predicted_change_mean': {k: float(np.mean([predicted(v)[k] for v in vectors[col:col + n_random]]))
                                          for k in STEERED},
                'by_depth': _depth_effects(deltas.mean(1), depth)}
            col += n_random
        out['passes'][str(p)] = entry
    return out


def accuracy_block(scores, layouts):
    scores = np.asarray(scores)
    labels = np.array([l['label'] for l in layouts])
    depth = np.array([l['d'] for l in layouts])
    correct = (np.where(scores >= 0, 0, 1) == labels)
    out = {'by_depth': {str(d): float(correct[depth == d].mean()) for d in sorted(set(depth.tolist()))}}
    for label, mask in (('trained', depth <= 3), ('extrapolation', depth >= 4)):
        if mask.any():
            out[label] = float(correct[mask].mean())
    return out, correct


# ---------------------------------------------------------------- command line

def arm_name(config):
    loop, settings = config['loop'], config['settings']
    if loop['applications'] == 1 and not loop['gated']:
        return 'S1'
    if loop['independent']:
        return f"{'UP' if loop['rank'] == 4 else 'UG'}{loop['applications']}"
    if settings.get('sample_applications'):
        return 'RK'
    if loop['applications'] == 4:
        return 'RT4'
    return 'RG' if settings.get('gate_learning_rate') else 'R2'


def resolve_applications(config, requested):
    if not config.gated:
        if requested not in (None, config.applications):
            raise ValueError('an ungated checkpoint is evaluated at its trained applications only')
        return config.applications
    if config.independent:
        if requested not in (None, config.applications):
            raise ValueError('independent banks are evaluated at their trained applications only')
        return config.applications
    k = 8 if requested is None else requested
    if not 1 <= k <= MAX_APPLICATIONS:
        raise ValueError(f'applications must be 1..{MAX_APPLICATIONS}')
    return k


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def check_identity(saved, manifest):
    if saved['step'] != saved['total_updates']:
        raise ValueError('refusing an unfinished training checkpoint')
    previous = saved['config']['provenance']
    if (previous['base_model'], previous['revision']) != (MODEL, REVISION):
        raise ValueError('checkpoint belongs to a different base model')
    if previous['dataset_manifest_sha256'] != sha(manifest):
        raise ValueError('checkpoint and evaluation dataset manifests differ')
    if list(manifest['option_ids']) != saved['config']['option_ids']:
        raise ValueError('checkpoint option order differs')
    if previous['source_sha256'] != provenance(manifest)['source_sha256']:
        raise ValueError('source implementation changed since training; use the frozen source checkout')


def timed(device, timings, name):
    @contextmanager
    def block():
        synchronize(device)
        started = time.perf_counter()
        yield
        synchronize(device)
        timings[name] = round(time.perf_counter() - started, 3)
    return block()


def analyse(model, layouts, check, *, applications, microbatch, probe_device, store_dtype, steer_per_depth,
            on_stage=None):
    device = _device(model)
    timings = {}
    meta = {'folds': assign_folds([l['graph_id'] for l in layouts], [l['d'] for l in layouts], OUTER_FOLDS, 'outer'),
            'depths': [l['d'] for l in layouts], 'graphs': [l['graph_id'] for l in layouts],
            'rank_x': [l['rank_x'] for l in layouts], 'rank_y': [l['rank_y'] for l in layouts],
            'answers': [bool(l['answer']) for l in layouts]}
    with timed(device, timings, 'capture_passes'):
        main = capture(model, layouts, applications=applications, microbatch=microbatch, store_dtype=store_dtype)
    with timed(device, timings, 'capture_layer_profile'):
        profile = capture_profile(model, layouts, microbatch=microbatch, store_dtype=store_dtype)
    model_accuracy, _ = accuracy_block(main['scores'], layouts)
    one_pass_accuracy, _ = accuracy_block(profile['scores'], layouts)
    passes, layers, probes = {}, {}, {}
    with timed(device, timings, 'probes'):
        for p, states in main['states'].items():
            passes[str(p)], probes[p] = probe_state(states, meta, device=probe_device)
        for block, states in profile['states'].items():
            layers[str(block)], _ = probe_state(states, meta, device=probe_device)
    del profile
    partial = {'rank_check': check, 'row_ids': [l['id'] for l in layouts], 'outer_folds': meta['folds'],
               'model_accuracy': model_accuracy, 'one_pass_accuracy': one_pass_accuracy,
               'passes': passes, 'layers': layers, 'timings_seconds_measured': timings}
    if on_stage:
        on_stage('probes', partial)
    steer_rows = []
    for d in sorted(set(meta['depths'])):
        cell = sorted((l['id'], i) for i, l in enumerate(layouts) if l['d'] == d and meta['folds'][i] == 0)
        steer_rows += [i for _, i in cell[:steer_per_depth]]
    with timed(device, timings, 'steering'):
        steer = steering(model, layouts, steer_rows, probes, main['states'], applications=applications,
                         microbatch=microbatch)
    if on_stage:
        on_stage('steering', dict(partial, steering=steer))
    ablation = None
    if model.loop_config.independent:
        with timed(device, timings, 'bank_ablation'):
            full, full_correct = accuracy_block(main['scores'], layouts)
            ablation = {'full': {**full, 'correct': full_correct.astype(int).tolist()}, 'skipped': {}}
            for bank in range(2, applications + 1):
                block, correct = accuracy_block(ablated_scores(model, layouts, bank=bank, microbatch=microbatch),
                                                layouts)
                ablation['skipped'][str(bank)] = {**block, 'correct': correct.astype(int).tolist()}
    return {'rank_check': check, 'row_ids': [l['id'] for l in layouts], 'outer_folds': meta['folds'],
            'model_accuracy': model_accuracy, 'one_pass_accuracy': one_pass_accuracy,
            'passes': passes, 'layers': layers, 'steering': steer, 'bank_ablation': ablation,
            'timings_seconds_measured': timings}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/loop-pilot'))
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--applications', type=int, help='K for shared gated loops (default 8); others use their trained K')
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    p.add_argument('--probe-device', help='device for probe fitting (default: --device)')
    p.add_argument('--store-dtype', choices=('float32', 'bfloat16'), default='bfloat16',
                   help='in-memory dtype of captured site states')
    p.add_argument('--microbatch', type=int, default=16)
    p.add_argument('--steer-per-depth', type=int,
                   help='held-out fold-0 rows per depth used for steering (default: all fold-0 rows, about 40)')
    p.add_argument('--check-ranks', action='store_true', help='parse every dev row and report rank agreement only')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if args.check_ranks:
        rows, _ = read_prepared(args.data, 'dev')
        print(json.dumps(rank_check(rows), indent=2))
        return
    if not args.execute:
        print(json.dumps({'action': 'plan only; no datasets or weights loaded', 'split': 'dev',
                          'checkpoint': str(args.checkpoint) if args.checkpoint else None,
                          'applications': args.applications, 'outer_folds': OUTER_FOLDS, 'inner_folds': INNER_FOLDS,
                          'lambdas': LAMBDAS, 'train_depths': TRAIN_DEPTHS, 'steer_grid': STEER_GRID,
                          'steer_per_depth': args.steer_per_depth}, indent=2))
        return
    if args.checkpoint is None or args.out is None:
        p.error('--checkpoint and --out are required with --execute')
    if args.microbatch < 1 or (args.steer_per_depth is not None and args.steer_per_depth < 1):
        p.error('--microbatch and --steer-per-depth must be positive')
    rows, manifest = read_prepared(args.data, 'dev')
    check = rank_check(rows)
    if check['answer_agreement'] != 1 or check['depth_agreement'] != 1 or check['structural_failures']:
        raise ValueError(f'entity-rank recovery failed on dev rows: {check}')
    saved = read_checkpoint(args.checkpoint)
    check_identity(saved, manifest)
    config = LoopConfig(**saved['config']['loop'])
    applications = resolve_applications(config, args.applications)
    run = {'arm': arm_name(saved['config']), 'seed': saved['config']['settings'].get('seed'),
           'loop': asdict(config), 'applications': applications, 'split': 'dev',
           'checkpoint_sha256': sha(args.checkpoint.read_bytes()),
           'training_config': {k: saved['config'][k] for k in ('loop', 'settings', 'option_ids', 'provenance')},
           'provenance': provenance(manifest), 'data_sha256': manifest['files']['dev.jsonl'],
           'analysis_script_sha256': sha(Path(__file__).read_bytes()), 'dtype': args.dtype, 'device': args.device,
           'store_dtype': args.store_dtype, 'microbatch': args.microbatch, 'steer_per_depth': args.steer_per_depth,
           'outer_folds': OUTER_FOLDS, 'inner_folds': INNER_FOLDS, 'lambdas': list(LAMBDAS),
           'train_depths': list(TRAIN_DEPTHS), 'steer_grid': list(STEER_GRID), 'steer_seed': STEER_SEED,
           'random_directions': RANDOM_DIRECTIONS, 'bootstrap': BOOTSTRAP}
    with run_lock(args.out):
        path = args.out / 'mechanism.json'
        if path.exists():
            if json.loads(path.read_text())['run'] != run:
                raise ValueError('existing analysis differs; choose a new output directory')
            print('Analysis already complete; no model loaded.')
            return
        tokenizer = load_tokenizer()
        layouts = [row_layout(r, tokenizer) for r in rows]
        started = time.perf_counter()
        model = load_loop(config, manifest['option_ids'], device=args.device, dtype=args.dtype)
        model.load_adapter_state(saved['adapter'])
        load_seconds = time.perf_counter() - started
        partial_path = args.out / 'mechanism.partial.json'

        def save_partial(stage, partial):
            atomic_json(partial_path, dict(partial, run=run, stage=stage))
        result = analyse(model, layouts, check, applications=applications, microbatch=args.microbatch,
                         probe_device=args.probe_device or args.device,
                         store_dtype=getattr(torch, args.store_dtype), steer_per_depth=args.steer_per_depth,
                         on_stage=save_partial)
        result['timings_seconds_measured']['model_load'] = round(load_seconds, 3)
        if not hooks_clean(model):
            raise RuntimeError('analysis hooks were left registered')
        atomic_json(path, dict(result, run=run))
        partial_path.unlink(missing_ok=True)
        print(json.dumps({'arm': run['arm'], 'applications': applications, 'model_accuracy': result['model_accuracy'],
                          'timings_seconds_measured': result['timings_seconds_measured']}))


if __name__ == '__main__':
    main()
