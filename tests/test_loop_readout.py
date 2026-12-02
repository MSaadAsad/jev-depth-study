"""CPU tests for the per-block answer readout probe (no pretrained weights)."""
import importlib

import numpy as np
import torch

from jevprobe.looped import LoopConfig, LoopedDecision
from test_loop_mechanism import randomized, toy_layouts

readout = importlib.import_module('scripts.loop_readout')
mech = importlib.import_module('scripts.loop_mechanism')


def test_first_readable_block():
    blocks = {1: {'trained': .5}, 2: {'trained': .74}, 3: {'trained': .8}, 4: {'trained': .9}}
    assert readout.first_readable_block(blocks) == 3
    assert readout.first_readable_block({1: {'trained': .5}, 2: {'trained': .74}}) is None
    assert readout.first_readable_block(blocks, threshold=.5) == 1


def test_probe_on_synthetic_states():
    rng = np.random.default_rng(0)
    n, hidden = 240, 12
    depths = [1 + i % 6 for i in range(n)]
    graphs = [f'g{i // 2}' for i in range(n)]
    answers = rng.random(n) < .5
    sign = np.where(answers, 1., -1.)
    direction = rng.normal(size=hidden)
    states = {}
    for b in range(1, 6):
        noise = torch.tensor(rng.normal(size=(n, hidden)), dtype=torch.float32)
        if b >= 3:
            noise = noise + torch.tensor(np.outer(sign * 6, direction), dtype=torch.float32)
        states[b] = noise
    blocks = readout.probe_blocks(states, answers, depths, graphs, device='cpu')
    assert sorted(blocks) == [1, 2, 3, 4, 5]
    assert set(blocks[3]) == {'by_depth', 'trained', 'extrapolation'}
    assert readout.first_readable_block(blocks) == 3


def test_plan_only_loads_nothing(monkeypatch, capsys, tmp_path):
    def boom(*a, **k):
        raise AssertionError('must not load')
    monkeypatch.setattr(readout, 'load_loop', boom)
    monkeypatch.setattr(readout, 'read_prepared', boom)
    readout.main(['--data', str(tmp_path), '--split', 'dev', '--out', str(tmp_path / 'o')])
    assert 'plan' in capsys.readouterr().out.lower()
    assert not (tmp_path / 'o').exists()


def test_capture_is_last_real_token_per_block():
    loop = randomized(LoopConfig('L4', applications=4, rank=2, alpha=4))
    layouts = toy_layouts()
    rows = [{'input_ids': l['ids']} for l in layouts]
    got = readout.capture_last_token(loop, rows, microbatch=2, store_dtype=torch.float32)
    ref = mech.capture_profile(loop, layouts, microbatch=2, store_dtype=torch.float32)
    assert sorted(got['states']) == list(range(1, 17))
    for b in got['states']:
        torch.testing.assert_close(got['states'][b], ref['states'][b][:, mech.DEC])
    assert mech.hooks_clean(loop)


def test_readout_records_checkpoint_settings_in_source():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / 'scripts' / 'loop_readout.py').read_text()
    assert "'checkpoint_settings': saved['config'].get('settings') if saved else None" in src
