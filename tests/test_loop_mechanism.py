"""CPU tests for the loop mechanism analysis (tiny random Qwen3.5 models, no pretrained weights)."""
from copy import deepcopy
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from jevprobe.data.transitive import build_dataset
from jevprobe.loop_data import decision_record, sha
from jevprobe.loop_runtime import MODEL, REVISION
from jevprobe.loop_training import TrainSettings, atomic_torch
from jevprobe.looped import LoopConfig, LoopedDecision
from test_looped import tiny

mech = importlib.import_module('scripts.loop_mechanism')
ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    """Word-level tokenizer with offsets and ids inside the tiny vocabulary."""
    pattern = re.compile(r'\s*\w+|\s*[^\w\s]|\s+')

    def _pieces(self, text):
        return [(m.start(), m.end()) for m in self.pattern.finditer(text)]

    def _id(self, piece):
        return 12 + sum(map(ord, piece)) % 50

    def encode(self, text, add_special_tokens=False):
        return [self._id(text[s:e]) for s, e in self._pieces(text)]

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        pieces = self._pieces(text)
        out = {'input_ids': [self._id(text[s:e]) for s, e in pieces]}
        if return_offsets_mapping:
            out['offset_mapping'] = pieces
        return out


def dev_rows(n_per_depth=2, split='train', seed=5):
    tok = FakeTokenizer()
    examples = build_dataset(n_per_depth, split, seed)
    return [decision_record(ex, 'dev', tok) for ex in examples], examples


# ---------------------------------------------------------------- entity ranks

@pytest.mark.parametrize('split', ['train', 'test'])
def test_parser_recovers_chain_distractors_and_query_ranks(split):
    rows, examples = dev_rows(2, split)
    for row, ex in zip(rows, examples):
        ranks = mech.entity_ranks(row)
        assert ranks['chain'] == ex.chain
        assert ranks['distractors'] == ex.distractors
        assert (ranks['x'], ranks['y']) == (ex.x, ex.y)
        assert (ranks['rank_x'], ranks['rank_y']) == (ex.rank_x, ex.rank_y)
        assert ranks['example'] == replace(ex, uid=row['id'])


def test_rank_check_reports_full_agreement_and_counts_disagreements():
    rows, _ = dev_rows(2)
    check = mech.rank_check(rows)
    assert check['n'] == len(rows) and check['answer_agreement'] == 1.0 and check['structural_failures'] == 0
    flipped = deepcopy(rows)
    flipped[0]['answer'] = not flipped[0]['answer']
    check = mech.rank_check(flipped)
    assert check['answer_agree'] == len(rows) - 1 and check['answer_agreement'] < 1


def test_parser_rejects_unparseable_or_ambiguous_states():
    rows, _ = dev_rows(2)
    bad = dict(rows[0], state=rows[0]['state'].replace(' is ', ' was ', 1))
    with pytest.raises(ValueError):
        mech.entity_ranks(bad)
    bad = dict(rows[0], question={'type': 'noul', 'instructions': 'Is A taller?'})
    with pytest.raises(ValueError):
        mech.entity_ranks(bad)


def test_distance_buckets():
    assert [mech.end_bucket(r) for r in (0, 1, 2, 3, 11, 20, 21, 22, 23)] == [0, 1, 2, 3, 3, 3, 2, 1, 0]


def test_real_dev_ranks_agree_with_every_answer():
    path = ROOT / 'data/loop-pilot/dev.jsonl'
    if not path.exists():
        pytest.skip('prepared dev split not present')
    from jevprobe.loop_runtime import read_prepared
    rows, _ = read_prepared(ROOT / 'data/loop-pilot', 'dev')
    check = mech.rank_check(rows)
    assert check['n'] == 1200
    assert check['answer_agreement'] == 1.0 and check['depth_agreement'] == 1.0
    assert check['structural_failures'] == 0


# ---------------------------------------------------------------- token layout

def test_layout_points_at_last_token_of_each_name_and_decision():
    rows, examples = dev_rows(2)
    tok = FakeTokenizer()
    for row, ex in zip(rows, examples):
        layout = mech.row_layout(row, tok)
        text = mech.render(mech.entity_ranks(row)['example']).text
        offsets = tok(text, return_offsets_mapping=True)['offset_mapping']
        assert layout['ids'] == row['input_ids']
        assert len(layout['mentions']) == 24
        for name, positions in zip(ex.chain, layout['mentions']):
            assert 1 <= len(positions) <= 2
            for t in positions:
                assert text[offsets[t][0]:offsets[t][1]].strip() == name
        for key, name in (('qx', ex.x), ('qy', ex.y)):
            s, e = offsets[layout[key]]
            assert text[s:e].strip() == name and layout[key] > max(max(p) for p in layout['mentions'])
        assert layout['decision'] == len(row['input_ids']) - 1


def test_layout_refuses_token_mismatch():
    rows, _ = dev_rows(2)
    row = dict(rows[0], input_ids=[13] + rows[0]['input_ids'][1:])
    with pytest.raises(ValueError, match='token'):
        mech.row_layout(row, FakeTokenizer())


def test_real_tokenizer_layout_matches_prepared_tokens():
    path = ROOT / 'data/loop-pilot/dev.jsonl'
    if not path.exists():
        pytest.skip('prepared dev split not present')
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    except OSError:
        pytest.skip('pinned tokenizer is not cached')
    from jevprobe.loop_runtime import read_prepared
    rows, _ = read_prepared(ROOT / 'data/loop-pilot', 'dev')
    for row in rows:
        layout = mech.row_layout(row, tok)
        ranks = mech.entity_ranks(row)
        for key, name in (('qx', ranks['x']), ('qy', ranks['y'])):
            assert name.endswith(tok.decode([row['input_ids'][layout[key]]]).strip())


# ---------------------------------------------------------------- capture, steering, ablation

def randomized(config, seed=3):
    loop = LoopedDecision(tiny(), (10, 11), config)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in loop.named_parameters():
            if p.requires_grad and 'lora_B' in name:
                p.copy_(torch.randn(p.shape, generator=g) * .2)
        if loop.gate is not None:
            loop.gate.copy_(torch.rand(loop.gate.shape, generator=g) * .8 + .1)
    return loop


def manual(loop, ids, k, *, steer=None, skip=None):
    """Independent mirror of LoopedDecision.hidden_states, with explicit steering and pass skipping."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import create_causal_mask, create_recurrent_attention_mask
    dec = loop.decoder
    hidden = dec.embed_tokens(ids)
    pos = torch.arange(ids.shape[1]).expand(1, -1)
    args = dict(config=dec.config, inputs_embeds=hidden, attention_mask=torch.ones_like(ids),
                past_key_values=None, position_ids=pos)
    masks = {'full_attention': create_causal_mask(**args), 'linear_attention': create_recurrent_attention_mask(**args)}
    rotary = dec.rotary_emb(hidden, pos[None].expand(3, -1, -1))

    def run(h, indices, bank=0):
        for i in indices:
            block = dec.layers[i]
            h = loop._block(block, h, dict(position_embeddings=rotary, attention_mask=masks[block.block_type],
                                           position_ids=pos, past_key_values=None, use_cache=False), bank)
        return h
    states = []
    hidden = run(hidden, range(loop.start - 1))
    states.append(hidden.clone())
    hidden = run(hidden, range(loop.start - 1, loop.end))
    if skip == 1:
        hidden = states[0].clone()
    for p in range(1, k + 1):
        if p > 1:
            updated = run(hidden, range(loop.start - 1, loop.end), p - 1 if loop.loop_config.independent else 0)
            hidden = hidden + loop.gate * (updated - hidden)
            if skip == p:
                hidden = states[-1].clone()
        if steer and steer[0] == p:
            hidden = hidden.clone()
            hidden[0, steer[1]] += steer[2]
        states.append(hidden.clone())
    hidden = dec.norm(run(hidden, range(loop.end, len(dec.layers))))
    head = loop.model.get_output_embeddings().weight[list(loop.option_ids)]
    return states, hidden[0, -1] @ head.T


def toy_layouts(n=3, length=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        t = length - i
        ids = torch.randint(12, 64, (t,), generator=g).tolist()
        mentions = [[j % (t - 3)] if j % 3 else [j % (t - 3), (j + 1) % (t - 3)] for j in range(24)]
        out.append({'ids': ids, 'label': i % 2, 'd': 1 + i, 'mentions': mentions,
                    'qx': t - 3, 'qy': t - 2, 'decision': t - 1})
    return out


def sites_from(state, layout):
    h = state[0]
    ent = torch.stack([h[m].mean(0) for m in layout['mentions']])
    return torch.cat([ent, h[[layout['qx'], layout['qy'], layout['decision']]]])


SHARED = LoopConfig('L4', applications=4, rank=2, alpha=4)
INDEPENDENT = LoopConfig('L4', applications=4, rank=2, alpha=4, independent=True)


@pytest.mark.parametrize('config,k', [(SHARED, 4), (SHARED, 6), (INDEPENDENT, 4),
                                      (LoopConfig('L4', applications=1, rank=2, alpha=4, gated=False), 1)])
def test_capture_matches_independent_mirror_with_padding(config, k):
    loop = randomized(config)
    layouts = toy_layouts()
    captured = mech.capture(loop, layouts, applications=k, microbatch=2, store_dtype=torch.float32)
    assert sorted(captured['states']) == list(range(k + 1))
    for i, layout in enumerate(layouts):
        with torch.no_grad():
            states, logits = manual(loop, torch.tensor([layout['ids']]), k)
        for p in range(k + 1):
            torch.testing.assert_close(captured['states'][p][i], sites_from(states[p], layout), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(captured['scores'][i], logits[0] - logits[1], atol=1e-5, rtol=1e-4)
    assert mech.hooks_clean(loop)


def test_layer_profile_is_one_pass_for_shared_and_independent_loops():
    for config in (SHARED, INDEPENDENT):
        loop = randomized(config)
        gate = loop.gate.detach().clone()
        layouts = toy_layouts()
        profile = mech.capture_profile(loop, layouts, microbatch=2, store_dtype=torch.float32)
        main = mech.capture(loop, layouts, applications=4, microbatch=2, store_dtype=torch.float32)
        assert sorted(profile['states']) == list(range(1, 17))
        torch.testing.assert_close(profile['states'][8], main['states'][0])
        torch.testing.assert_close(profile['states'][12], main['states'][1])
        torch.testing.assert_close(loop.gate, gate, atol=0, rtol=0)
        with torch.no_grad():
            for i, layout in enumerate(layouts):
                one = manual(loop, torch.tensor([layout['ids']]), 1)[1]
                torch.testing.assert_close(profile['scores'][i], one[0] - one[1], atol=1e-5, rtol=1e-4)
        assert mech.hooks_clean(loop)


@pytest.mark.parametrize('config,k,p', [(SHARED, 4, 1), (SHARED, 4, 3), (SHARED, 4, 4), (INDEPENDENT, 4, 2),
                                        (LoopConfig('L4', applications=1, rank=2, alpha=4, gated=False), 1, 1)])
def test_steering_adds_vector_to_query_x_state_after_pass(config, k, p):
    loop = randomized(config)
    layouts = toy_layouts(2)
    g = torch.Generator().manual_seed(9)
    vectors = torch.cat([torch.zeros(1, 16), torch.randn(2, 16, generator=g)])
    scores = mech.steered_scores(loop, layouts, applications=k, pass_index=p, vectors=vectors, microbatch=2)
    assert scores.shape == (2, 3)
    for i, layout in enumerate(layouts):
        for c in range(3):
            with torch.no_grad():
                _, logits = manual(loop, torch.tensor([layout['ids']]), k, steer=(p, layout['qx'], vectors[c]))
            torch.testing.assert_close(scores[i, c], logits[0] - logits[1], atol=1e-5, rtol=1e-4)
    base = mech.capture(loop, layouts, applications=k, microbatch=2, store_dtype=torch.float32)['scores']
    torch.testing.assert_close(scores[:, 0], base, atol=1e-6, rtol=1e-5)


def test_bank_ablation_uses_pre_pass_state_and_shared_skip_equals_fewer_passes():
    loop = randomized(INDEPENDENT)
    layouts = toy_layouts(2)
    for j in (2, 3, 4):
        scores = mech.ablated_scores(loop, layouts, bank=j, microbatch=2)
        for i, layout in enumerate(layouts):
            with torch.no_grad():
                _, logits = manual(loop, torch.tensor([layout['ids']]), 4, skip=j)
            torch.testing.assert_close(scores[i], logits[0] - logits[1], atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError):
        mech.ablated_scores(loop, layouts, bank=1, microbatch=2)
    shared = randomized(SHARED)
    skipped = mech.ablated_scores(shared, layouts, bank=3, microbatch=2, applications=4)
    fewer = mech.capture(shared, layouts, applications=3, microbatch=2, store_dtype=torch.float32)['scores']
    torch.testing.assert_close(skipped, fewer, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- probes

def test_folds_are_graph_grouped_deterministic_and_depth_stratified():
    graphs = [f'g{i // 2}' for i in range(60)]
    depths = [1 + (i // 2) % 6 for i in range(60)]
    folds = mech.assign_folds(graphs, depths, 5, 'outer')
    assert folds == mech.assign_folds(graphs, depths, 5, 'outer')
    for g in set(graphs):
        assert len({f for f, gg in zip(folds, graphs) if gg == g}) == 1
    for f in range(5):
        assert {d for d, ff in zip(depths, folds) if ff == f} == set(range(1, 7))


def test_ridge_probe_recovers_linear_signal_and_trains_only_on_allowed_depths():
    rng = np.random.default_rng(0)
    n_rows, per_row, p = 60, 5, 12
    w = rng.normal(size=p)
    X = rng.normal(size=(n_rows * per_row, p)) * rng.uniform(.1, 30, size=p) + 50
    y = X @ (w / 30) + rng.normal(scale=1e-3, size=n_rows * per_row)
    rows = np.repeat(np.arange(n_rows), per_row)
    depths = [1 + r % 6 for r in range(n_rows)]
    folds = mech.assign_folds([f'g{r}' for r in range(n_rows)], depths, 5, 'outer')
    fit = mech.cross_fit(torch.tensor(X), torch.tensor(y), rows, folds, depths, [f'g{r}' for r in range(n_rows)],
                         device='cpu')
    assert fit['oof'].shape == (n_rows * per_row,)
    assert mech.r2(fit['oof'], y) > .99
    assert set(fit['lambdas']) <= set(mech.LAMBDAS)
    # a probe trained on depths 1..3 only never sees depth 4..6 targets: corrupt them and nothing changes
    y2 = y.copy()
    y2[np.isin(rows, [r for r in range(n_rows) if depths[r] > 3])] = 1e6
    fit2 = mech.cross_fit(torch.tensor(X), torch.tensor(y2), rows, folds, depths, [f'g{r}' for r in range(n_rows)],
                          device='cpu')
    np.testing.assert_allclose(fit2['oof'], fit['oof'])
    direction = fit['fold0']['gradient']
    assert direction.shape == (p,)
    x0 = torch.tensor(X[:1])
    moved = x0 + .5 * direction / direction.norm() ** 2
    np.testing.assert_allclose(mech.predict(fit['fold0'], moved) - mech.predict(fit['fold0'], x0), [.5], rtol=1e-6)


def test_ridge_prefers_more_regularization_for_noise():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(300, 40)), rng.normal(size=300)
    rows = np.arange(300)
    depths = [1 + r % 3 for r in rows]
    graphs = [f'g{r}' for r in rows]
    fit = mech.cross_fit(torch.tensor(X), torch.tensor(y), rows, mech.assign_folds(graphs, depths, 5, 'o'),
                         depths, graphs, device='cpu')
    assert min(fit['lambdas']) >= 1.


def test_rank_metrics_split_by_bucket_and_depth_group():
    target = np.tile(1 - np.arange(24) / 23, 4)
    pred = target + np.random.default_rng(0).normal(scale=.01, size=target.size)
    depth = np.repeat([1, 2, 4, 6], 24)
    rows = np.repeat(np.arange(4), 24)
    m = mech.rank_metrics(pred, target, depth, rows)
    assert m['all']['r2'] > .99 and m['all']['spearman'] > .99 and m['all']['within_graph_spearman'] > .99
    assert set(m['by_end_distance']) == {'0', '1', '2', '3+'}
    assert m['by_end_distance']['0']['n'] == 8
    assert m['trained']['n'] == 48 and m['extrapolation']['n'] == 48


def test_bucket_errors_are_in_chain_steps_and_r2_uses_pooled_variance():
    target = np.tile(1 - np.arange(24) / 23, 3)
    pred = target + np.where(np.arange(target.size) % 2, 1, -1) / 23       # exactly one chain step off
    m = mech.rank_metrics(pred, target, np.repeat([1, 2, 5], 24), np.repeat(np.arange(3), 24))
    pooled = target.var()
    for bucket in ('0', '1', '2', '3+'):
        b = m['by_end_distance'][bucket]
        assert b['mae_steps'] == pytest.approx(1) and b['rmse_steps'] == pytest.approx(1)
        assert b['r2_pooled_variance'] == pytest.approx(1 - (1 / 23) ** 2 / pooled)
        assert 'r2_within_bucket' in b and 'r2' not in b
    # within-bucket R2 of the two-rank end buckets differs from the pooled one
    assert m['by_end_distance']['0']['r2_within_bucket'] != pytest.approx(m['by_end_distance']['0']['r2_pooled_variance'])
    assert m['all']['mae_steps'] == pytest.approx(1)


def test_number_line_readout_compares_query_rank_predictions():
    oof = np.array([.9, .1, .2, .8, .5, .5])          # rows: X above Y, X below Y, tie
    order = np.array([1., -1., 1.])
    out = mech.number_line(oof, order, np.array([1, 4, 4]))
    assert out['by_depth'] == {'1': 1.0, '4': .5}


def test_random_directions_are_drawn_in_standardized_space_with_matched_norm():
    scale = torch.tensor([1., 1000., 1., 1000.], dtype=torch.float64)
    a = mech.random_directions(scale, 8, 3., 7)
    assert a.shape == (8, 4)
    torch.testing.assert_close(a.norm(dim=1), torch.full((8,), 3., dtype=a.dtype))
    torch.testing.assert_close(a, mech.random_directions(scale, 8, 3., 7))
    assert not torch.allclose(a, mech.random_directions(scale, 8, 3., 8))
    assert (a[:, [1, 3]].abs().max() / a[:, [0, 2]].abs().max()) < .05


def test_bootstrap_interval():
    assert mech.bootstrap_ci(np.full(10, 2.)) == [2., 2.]
    values = np.arange(100.)
    lo, hi = mech.bootstrap_ci(values)
    assert lo < values.mean() < hi and mech.bootstrap_ci(values) == [lo, hi]


def test_steering_records_achieved_change_and_flags_rounding():
    loop = randomized(SHARED)
    layouts = toy_layouts(2)
    fidelity = []
    vectors = torch.cat([torch.zeros(1, 16), torch.ones(1, 16)])
    mech.steered_scores(loop, layouts, applications=4, pass_index=2, vectors=vectors, microbatch=2,
                        fidelity=fidelity)
    assert len(fidelity) == 2 and fidelity[0] is None
    assert fidelity[1]['norm_difference'] < 1e-6 and not fidelity[1]['flag']
    low = randomized(SHARED).to(torch.bfloat16)
    fidelity = []
    mech.steered_scores(low, layouts, applications=4, pass_index=2, vectors=torch.full((1, 16), 1e-4),
                        microbatch=2, fidelity=fidelity)
    assert fidelity[0]['flag']


# ---------------------------------------------------------------- end to end

def write_checkpoint(path, loop, provenance, *, step=2, total=2):
    config = {'loop': asdict(loop.loop_config), 'settings': asdict(TrainSettings(learning_rate=3e-4)),
              'option_ids': [10, 11], 'provenance': provenance}
    atomic_torch(path, {'schema': 1, 'kind': 'jevprobe-loop-training', 'config': config, 'step': step,
                        'total_updates': total, 'adapter': loop.adapter_state()})


def setup_e2e(tmp_path, monkeypatch, config, *, source='src-digest'):
    rows, _ = dev_rows(4)
    manifest = {'model': MODEL, 'revision': REVISION, 'option_ids': [10, 11], 'files': {'dev.jsonl': 'data-sha'}}
    prov = {'base_model': MODEL, 'revision': REVISION, 'dataset_manifest_sha256': sha(manifest),
            'source_sha256': 'src-digest'}
    trained = randomized(config)
    write_checkpoint(tmp_path / 'checkpoint.pt', trained, prov)
    calls = []
    monkeypatch.setattr(mech, 'read_prepared', lambda path, split: (calls.append(split) or rows, manifest))
    monkeypatch.setattr(mech, 'provenance', lambda m: dict(prov, source_sha256=source))
    monkeypatch.setattr(mech, 'load_loop', lambda cfg, option_ids, **kw: LoopedDecision(tiny(), option_ids, cfg))
    monkeypatch.setattr(mech, 'load_tokenizer', lambda: FakeTokenizer())
    return rows, calls, trained


@pytest.mark.parametrize('config,label,k', [(SHARED, 'RT4', 5), (INDEPENDENT, 'UG4', 4),
                                            (LoopConfig('L4', applications=1, rank=2, alpha=4, gated=False), 'S1', 1)])
def test_execute_end_to_end_on_tiny_model(tmp_path, monkeypatch, config, label, k):
    rows, calls, trained = setup_e2e(tmp_path, monkeypatch, config)
    out = tmp_path / 'out'
    args = ['--execute', '--checkpoint', str(tmp_path / 'checkpoint.pt'), '--out', str(out), '--device', 'cpu',
            '--dtype', 'float32', '--microbatch', '5']
    if label == 'RT4':
        args += ['--applications', str(k)]
    mech.main(args)
    assert calls == ['dev']
    result = json.loads((out / 'mechanism.json').read_text())
    assert result['run']['arm'] == label and result['run']['applications'] == k
    assert result['rank_check']['answer_agreement'] == 1.0
    assert sorted(result['passes'], key=int) == [str(p) for p in range(k + 1)]
    assert sorted(result['layers'], key=int) == [str(l) for l in range(1, 17)]
    for block in list(result['passes'].values()) + list(result['layers'].values()):
        assert {'rank', 'query_rank', 'pair', 'number_line', 'answer'} <= set(block)
        assert set(block['pair']['by_depth']) == {str(d) for d in range(1, 7)}
        assert set(block['number_line']['by_depth']) == {str(d) for d in range(1, 7)}
    assert set(result['model_accuracy']['by_depth']) == {str(d) for d in range(1, 7)}
    steer = result['steering']
    assert sorted(steer['passes'], key=int) == [str(p) for p in mech.default_steer_passes(k)]
    assert len(steer['row_ids']) == result['outer_folds'].count(0)          # default: every fold-0 row
    some = steer['passes'][str(k)]
    assert {'rank', 'query_rank'} == set(some['directions'])
    assert -1 <= some['cosine_rank_query_rank'] <= 1 and not some['rounding']['flag']
    for name in ('rank', 'query_rank'):
        assert set(some['directions'][name]) == {f'{d:+g}' for d in mech.STEER_GRID}
        top = some['directions'][name]['+0.25']
        assert top['predicted_change'][name] == pytest.approx(.25, rel=1e-4)
        assert set(top['predicted_change']) == {'rank', 'query_rank'}
        assert set(top['by_depth']) == {re.search(r'-d(\d)-', i)[1] for i in steer['row_ids']}
        assert len(top['by_depth']['1']['ci95']) == 2
        control = some['random']['matched_to'][name]
        assert len(control['mean_delta_margin_per_direction']) == mech.RANDOM_DIRECTIONS == 8
        assert control['vector_norm'] == pytest.approx(top['vector_norm'])
        assert {'mean', 'sd', 'min', 'max', 'by_depth'} <= set(control)
    assert (result['bank_ablation'] is not None) == (label == 'UG4')
    if label == 'UG4':
        assert set(result['bank_ablation']['skipped']) == {'2', '3', '4'}
    # rerun with identical settings loads nothing
    monkeypatch.setattr(mech, 'load_loop', lambda *a, **kw: pytest.fail('reloaded a completed analysis'))
    mech.main(args)


def test_partial_results_survive_a_later_failure(tmp_path, monkeypatch):
    setup_e2e(tmp_path, monkeypatch, SHARED)
    monkeypatch.setattr(mech, 'steering', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('boom')))
    out = tmp_path / 'out'
    with pytest.raises(RuntimeError, match='boom'):
        mech.main(['--execute', '--checkpoint', str(tmp_path / 'checkpoint.pt'), '--out', str(out),
                   '--device', 'cpu', '--dtype', 'float32', '--applications', '2'])
    partial = json.loads((out / 'mechanism.partial.json').read_text())
    assert partial['stage'] == 'probes' and set(partial['passes']) == {'0', '1', '2'} and partial['run']['applications'] == 2
    assert not (out / 'mechanism.json').exists()


def test_execute_refuses_changed_source_and_unfinished_checkpoints(tmp_path, monkeypatch):
    setup_e2e(tmp_path, monkeypatch, SHARED, source='other-digest')
    args = ['--execute', '--checkpoint', str(tmp_path / 'checkpoint.pt'), '--out', str(tmp_path / 'o'),
            '--device', 'cpu', '--dtype', 'float32']
    with pytest.raises(ValueError, match='source'):
        mech.main(args)
    setup_e2e(tmp_path, monkeypatch, SHARED)
    saved = torch.load(tmp_path / 'checkpoint.pt', weights_only=True)
    saved['step'] = 1
    atomic_torch(tmp_path / 'checkpoint.pt', saved)
    with pytest.raises(ValueError, match='unfinished'):
        mech.main(args)


def test_execute_refuses_k_not_supported_by_arm(tmp_path, monkeypatch):
    setup_e2e(tmp_path, monkeypatch, INDEPENDENT)
    with pytest.raises(ValueError, match='applications'):
        mech.main(['--execute', '--checkpoint', str(tmp_path / 'checkpoint.pt'), '--out', str(tmp_path / 'o'),
                   '--device', 'cpu', '--dtype', 'float32', '--applications', '8'])


def test_plan_only_without_execute_loads_nothing(monkeypatch, capsys):
    monkeypatch.setattr(mech, 'load_loop', lambda *a, **kw: pytest.fail('loaded weights'))
    monkeypatch.setattr(mech, 'read_prepared', lambda *a, **kw: pytest.fail('read data'))
    mech.main(['--checkpoint', 'x.pt'])
    plan = json.loads(capsys.readouterr().out)
    assert 'plan only' in plan['action'] and plan['split'] == 'dev'


def test_check_ranks_mode_needs_no_model(monkeypatch, capsys):
    rows, _ = dev_rows(2)
    monkeypatch.setattr(mech, 'read_prepared', lambda path, split: (rows, {}))
    monkeypatch.setattr(mech, 'load_loop', lambda *a, **kw: pytest.fail('loaded weights'))
    mech.main(['--check-ranks'])
    assert json.loads(capsys.readouterr().out)['answer_agreement'] == 1.0


def test_mechanism_report_renders_tables(tmp_path, monkeypatch):
    setup_e2e(tmp_path, monkeypatch, INDEPENDENT)
    out = tmp_path / 'out'
    mech.main(['--execute', '--checkpoint', str(tmp_path / 'checkpoint.pt'), '--out', str(out), '--device', 'cpu',
               '--dtype', 'float32', '--microbatch', '6', '--steer-per-depth', '1'])
    ids = json.loads((out / 'mechanism.json').read_text())['steering']['row_ids']
    depths = [re.search(r'-d(\d)-', i)[1] for i in ids]
    assert len(depths) == len(set(depths)) <= 6                       # at most one row per depth
    report = importlib.import_module('scripts.loop_mechanism_report')
    report.main([str(out / 'mechanism.json'), '--out', str(tmp_path / 'report')])
    assert (tmp_path / 'report' / 'rank-error-by-pass.png').exists()
    text = (tmp_path / 'report' / 'REPORT.md').read_text()
    assert 'rank-error-by-layer.png' in text
    for heading in ('Rank probe', 'Pair probe', 'Number-line readout', 'Answer probe', 'Layer profile', 'Steering',
                    'Bank ablation', 'chain steps', 'mixed state h_p', 'not an extrapolation test'):
        assert heading in text
    assert '—' not in text
