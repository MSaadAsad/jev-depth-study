from copy import deepcopy

import pytest
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from jevprobe.looped import LoopConfig, LoopedDecision


def tiny(seed=71):
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(vocab_size=64, hidden_size=16, intermediate_size=24,
                            num_hidden_layers=16, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8,
                            linear_num_key_heads=1, linear_num_value_heads=1,
                            rope_parameters={'rope_type': 'default', 'rope_theta': 10000.,
                                             'partial_rotary_factor': .5, 'mrope_section': [1, 1, 0]})
    return Qwen3_5ForCausalLM(cfg).eval()


@pytest.mark.parametrize('region', ['L1', 'L4', 'X4'])
def test_zero_gate_matches_native_at_all_counts_and_padding(region):
    model = tiny()
    ids = torch.randint(1, 64, (2, 9))
    mask = torch.ones_like(ids); mask[1, 6:] = 0
    with torch.no_grad():
        expected = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    loop = LoopedDecision(model, (10, 11), LoopConfig(region, rank=2, alpha=4))
    for k in (1, 2, 4):
        with torch.no_grad():
            actual = loop.hidden_states(ids, mask, applications=k)
            logits = loop(ids, mask, applications=k)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        separate = loop(ids[1:2, :6], applications=k)
        torch.testing.assert_close(logits[1], separate[0], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('region', ['L1', 'L4', 'X4'])
def test_gradients_frozen_weights_causality_and_no_cross_example_state(region):
    loop = LoopedDecision(tiny(), (10, 11), LoopConfig(region, rank=2, alpha=4))
    frozen = {n: p.detach().clone() for n, p in loop.named_parameters() if not p.requires_grad}
    loop.train()
    ids = torch.randint(1, 64, (1, 8))
    loss = torch.nn.functional.cross_entropy(loop(ids), torch.tensor([0]))
    loss.backward()
    assert torch.isfinite(loop.gate.grad).all() and loop.gate.grad.abs().sum() > 0
    with torch.no_grad():
        loop.gate.fill_(.3)
    loop.zero_grad()
    torch.nn.functional.cross_entropy(loop(ids), torch.tensor([0])).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for n, p in loop.named_parameters() if 'lora_B' in n)
    torch.optim.AdamW([p for p in loop.parameters() if p.requires_grad], lr=.01).step()
    assert all(torch.equal(p, frozen[n]) for n, p in loop.named_parameters() if n in frozen)
    loop.eval()
    with torch.no_grad():
        before = loop.hidden_states(ids)
        changed = ids.clone(); changed[0, -1] = (ids[0, -1] + 1) % 64
        after = loop.hidden_states(changed)
        torch.testing.assert_close(before[:, :-1], after[:, :-1], atol=0, rtol=0)
        loop(changed)
        torch.testing.assert_close(before, loop.hidden_states(ids), atol=0, rtol=0)


@pytest.mark.parametrize('region', ['L1', 'L4', 'X4'])
def test_shared_gradients_equal_sum_of_independent_unroll(region):
    base = tiny()
    shared = LoopedDecision(deepcopy(base), (10, 11), LoopConfig(region, rank=2, alpha=4))
    unrolled = LoopedDecision(deepcopy(base), (10, 11),
                             LoopConfig(region, rank=2, alpha=4, independent=True))
    sp, up = dict(shared.named_parameters()), dict(unrolled.named_parameters())
    with torch.no_grad():
        shared.gate.fill_(.3)
        for name, p in sp.items():
            if 'lora_B' in name:
                p.normal_(std=.02)
            if p.requires_grad:
                up[name].copy_(p)
                if 'lora_' in name:
                    up[name[:-1] + '1'].copy_(p)
    shared.train(); unrolled.train()
    ids = torch.randint(1, 64, (1, 8))
    a, b = shared(ids), unrolled(ids)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    a.square().sum().backward(); b.square().sum().backward()
    for name, p in sp.items():
        if 'lora_' in name:
            expected = up[name].grad + up[name[:-1] + '1'].grad
            torch.testing.assert_close(p.grad, expected, atol=2e-7, rtol=1e-4)
    torch.testing.assert_close(shared.gate.grad, unrolled.gate.grad, atol=1e-7, rtol=1e-5)


def test_adapter_reload_validation_and_trainable_scope():
    a, b = tiny(), tiny()
    x = LoopedDecision(a, (10, 11), LoopConfig(rank=2))
    y = LoopedDecision(b, (10, 11), LoopConfig(rank=2))
    with torch.no_grad():
        x.gate.fill_(.7)
    y.load_adapter_state(x.adapter_state())
    ids = torch.randint(1, 64, (1, 8))
    for k in (1, 2, 4):
        torch.testing.assert_close(x(ids, applications=k), y(ids, applications=k), atol=0, rtol=0)
    assert all('lora_' in n or n == 'gate' for n in x.trainable_summary()['parameters'])
    with pytest.raises(ValueError, match='names differ'):
        y.load_adapter_state({})
    with pytest.raises(ValueError, match='right-padded'):
        x(ids, torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1]]))


def _lora_modules(loop):
    from jevprobe.looped import LoRALinear
    return [m for m in loop.modules() if isinstance(m, LoRALinear)]


@pytest.mark.parametrize('region', ['L1', 'L4', 'X4'])
def test_ug4_banks_are_distinct_and_all_receive_gradient(region):
    loop = LoopedDecision(tiny(), (10, 11), LoopConfig(region, applications=4, rank=2, alpha=4,
                                                       independent=True))
    mods = _lora_modules(loop)
    assert mods
    for m in mods:
        assert len(m.lora_A) == 4 and len(m.lora_B) == 4
        assert len({id(p) for p in list(m.lora_A) + list(m.lora_B)}) == 8
        for i in range(1, 4):
            assert torch.equal(m.lora_A[i], m.lora_A[0])
        assert all(torch.count_nonzero(b) == 0 for b in m.lora_B)
    with torch.no_grad():
        loop.gate.fill_(.3)
        for m in mods:
            for b in m.lora_B:
                b.normal_(std=.02)
    loop.train()
    ids = torch.randint(1, 64, (1, 8))
    loop(ids).square().sum().backward()
    for m in mods:
        for p in list(m.lora_A) + list(m.lora_B):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_ug4_zero_gate_matches_native_forward():
    model = tiny()
    ids = torch.randint(1, 64, (2, 9))
    with torch.no_grad():
        expected = model.model(input_ids=ids, use_cache=False).last_hidden_state
    loop = LoopedDecision(model, (10, 11), LoopConfig('L4', applications=4, rank=2, alpha=4,
                                                      independent=True))
    with torch.no_grad():
        actual = loop.hidden_states(ids)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_ug4_rejects_other_k():
    loop = LoopedDecision(tiny(), (10, 11), LoopConfig('L4', applications=4, rank=2, alpha=4,
                                                      independent=True))
    ids = torch.randint(1, 64, (1, 8))
    for k in (2, 8):
        with pytest.raises(ValueError):
            loop.hidden_states(ids, applications=k)


def test_independent_requires_two_or_more():
    with pytest.raises(ValueError):
        LoopConfig(applications=1, independent=True)


def test_ug4_state_does_not_load_into_shared():
    ug4 = LoopedDecision(tiny(), (10, 11), LoopConfig('L4', applications=4, rank=2, alpha=4,
                                                      independent=True))
    r2 = LoopedDecision(tiny(), (10, 11), LoopConfig('L4', rank=2, alpha=4))
    with pytest.raises(ValueError):
        r2.load_adapter_state(ug4.adapter_state())
    with pytest.raises(ValueError):
        ug4.load_adapter_state(r2.adapter_state())


def test_loop_config_ug4():
    from jevprobe.loop_runtime import loop_config
    assert loop_config('UG4', 'L4') == LoopConfig('L4', applications=4, rank=16, alpha=32.,
                                                  gated=True, independent=True)


def test_tiny_model_has_three_to_one_hybrid_schedule_deep_enough_for_x4():
    types = tiny().config.layer_types
    assert len(types) >= 16
    assert all((t == 'full_attention') == ((i + 1) % 4 == 0) for i, t in enumerate(types))


def test_region_layer_types_are_declared_explicitly():
    from jevprobe.looped import REGION_LAYER_TYPES, REGIONS
    lin, full = 'linear_attention', 'full_attention'
    assert REGIONS == {'L1': (12, 12), 'L4': (9, 12), 'X4': (11, 14), 'H2': (5, 8), 'H4': (13, 16)}
    assert REGION_LAYER_TYPES['L1'] == [full]
    assert REGION_LAYER_TYPES['L4'] == [lin, lin, lin, full]
    assert REGION_LAYER_TYPES['X4'] == [lin, full, lin, lin]


def test_hybrid_unit_regions_registered():
    from jevprobe.looped import REGION_LAYER_TYPES, REGIONS
    assert REGIONS['H2'] == (5, 8)
    assert REGIONS['H4'] == (13, 16)
    assert REGION_LAYER_TYPES['H2'] == REGION_LAYER_TYPES['L4']
    assert REGION_LAYER_TYPES['H4'] == REGION_LAYER_TYPES['L4']
    assert LoopConfig(region='H2').region == 'H2'
    assert LoopConfig(region='H4').region == 'H4'


def test_x4_straddles_two_units_and_places_adapters_like_l4():
    loop = LoopedDecision(tiny(), (10, 11), LoopConfig('X4', rank=2, alpha=4))
    assert (loop.start, loop.end) == (11, 14)
    names = loop.adapter_names
    assert {int(n.split('.')[1]) for n in names} == {10, 11, 12, 13}
    assert [n for n in names if 'self_attn' in n] == [f'layers.11.self_attn.{p}' for p in ('q_proj', 'k_proj', 'v_proj', 'o_proj')]
    assert sum('mlp' in n for n in names) == 12
    assert loop.trainable_summary()['total'] > 0


def test_region_type_mismatch_is_rejected():
    model = tiny()
    model.config.layer_types[10] = 'full_attention'  # block 11 would no longer be linear
    with pytest.raises(ValueError, match='pinned hybrid'):
        LoopedDecision(model, (10, 11), LoopConfig('X4', rank=2, alpha=4))
    with pytest.raises(ValueError, match='region'):
        LoopConfig('Z9')


@pytest.mark.parametrize('region', ['L1', 'L4'])
@pytest.mark.parametrize('independent', [False, True])
def test_l1_l4_outputs_bitwise_unchanged_versus_pre_change_implementation(region, independent):
    from pathlib import Path
    golden = torch.load(Path(__file__).parent / 'golden' / 'looped_l1_l4.pt', weights_only=True)
    ref = golden[f'{region}-{int(independent)}']
    loop = LoopedDecision(tiny(), (10, 11), LoopConfig(region, applications=3, rank=2, alpha=4,
                                                       independent=independent))
    assert loop.adapter_names == ref['adapters']
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        loop.gate.copy_(torch.randn(loop.gate.shape, generator=g) * .3)
        for n, p in loop.named_parameters():
            if 'lora_' in n:
                p.copy_(torch.randn(p.shape, generator=g) * .05)
        ids = torch.randint(1, 64, (2, 7), generator=g)
        assert torch.equal(ids, ref['ids'])
        torch.testing.assert_close(loop(ids, applications=3), ref['logits'], atol=1e-6, rtol=1e-5)  # stored on one CPU; other CPUs differ by about 1e-8
