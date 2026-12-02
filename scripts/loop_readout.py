"""First decoder block at which the gold answer is linearly readable at the last prompt token.

Without --execute this prints the plan only and loads nothing.

With --execute (GPU pod): load untrained JevK5 (B0, region L4) or a trained checkpoint at one
application, capture every decoder block's output at the last real prompt token in one pass, fit
graph-grouped 5-fold ridge probes for the answer (trained on depth 1-3 rows, penalty by inner 3-fold
CV, as in the mechanism report's layer profile) and write readout.json. "Readable" means out-of-fold
accuracy at depths 1-3 of at least 0.75. The source digest is not checked, because the comparison
checkpoint predates this branch; the checkpoint's dataset manifest hash is checked.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from jevprobe.evaluate import atomic_json, run_lock
from jevprobe.loop_data import sha
from jevprobe.loop_runtime import load_loop, loop_config, read_prepared
from jevprobe.loop_training import read_checkpoint
from jevprobe.looped import LoopConfig

try:  # run as a script: the sibling module is on sys.path
    from loop_mechanism import (OUTER_FOLDS, _collate, _device, _forward, _one_pass, assign_folds,
                                class_metrics, cross_fit)
except ImportError:  # imported as scripts.loop_readout
    from scripts.loop_mechanism import (OUTER_FOLDS, _collate, _device, _forward, _one_pass, assign_folds,
                                        class_metrics, cross_fit)

THRESHOLD = .75


@torch.no_grad()
def capture_last_token(model, rows, *, microbatch, store_dtype=torch.bfloat16):
    """Every decoder block's output (1-based block number) at the last real prompt token, pass 1 only."""
    device, hidden = _device(model), model.decoder.config.hidden_size
    layers = model.decoder.layers
    states = {b: torch.empty(len(rows), hidden, dtype=store_dtype) for b in range(1, len(layers) + 1)}
    with _one_pass(model) as applications:
        for start in range(0, len(rows), microbatch):
            chunk = [{'ids': list(r['input_ids'])} for r in rows[start:start + microbatch]]
            ids, mask = _collate(chunk, device)
            last = torch.tensor([len(c['ids']) - 1 for c in chunk], device=device)
            seen = set()

            def hook(block):
                def save(module, args, output):
                    if block not in seen:
                        seen.add(block)
                        h = output[0] if isinstance(output, tuple) else output
                        picked = h[torch.arange(len(chunk), device=device), last]
                        states[block][start:start + len(chunk)] = picked.to('cpu', store_dtype)
                return save
            handles = [layer.register_forward_hook(hook(i + 1)) for i, layer in enumerate(layers)]
            try:
                _forward(model, ids, mask, applications)
            finally:
                for h in handles:
                    h.remove()
            if len(seen) != len(layers):
                raise RuntimeError('a decoder block was not captured')
    return {'states': states}


def probe_blocks(states, answers, depths, graphs, *, device='cpu'):
    """Out-of-fold answer probe per block: {block: {'by_depth', 'trained', 'extrapolation'}}."""
    folds = assign_folds(list(graphs), list(depths), OUTER_FOLDS, 'outer')
    target = torch.tensor(np.where(np.asarray(answers, bool), 1., -1.))
    depth = np.asarray(depths)
    out = {}
    for block in sorted(states):
        fit = cross_fit(states[block].float(), target, np.arange(len(depth)), folds, list(depths),
                        list(graphs), device=device)
        metrics = class_metrics(fit['oof'], target.numpy(), depth)
        out[block] = {k: metrics.get(k) for k in ('by_depth', 'trained', 'extrapolation')}
    return out


def first_readable_block(blocks, threshold=THRESHOLD):
    """First block (lowest number) whose depth 1-3 out-of-fold accuracy reaches the threshold, else None."""
    for block in sorted(blocks):
        accuracy = blocks[block].get('trained')
        if accuracy is not None and accuracy >= threshold:
            return block
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True, help='prepared dataset directory')
    p.add_argument('--split', default='dev', choices=['dev'])
    p.add_argument('--checkpoint', type=Path, help='trained checkpoint; omit for untrained JevK5 (B0)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--execute', action='store_true', help='load the model and run (GPU pod only)')
    p.add_argument('--microbatch', type=int, default=16)
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)
    if not args.execute:
        print(json.dumps({'plan': 'per-block answer readout, nothing loaded',
                          'model': 'checkpoint at one application' if args.checkpoint else 'B0 (L4, untrained)',
                          'data': str(args.data), 'split': args.split, 'out': str(args.out),
                          'folds': OUTER_FOLDS, 'threshold': THRESHOLD, 'microbatch': args.microbatch,
                          'dtype': args.dtype}, indent=2))
        return
    rows, manifest = read_prepared(args.data, args.split, base_model='jevk5')
    manifest_sha = sha(json.loads((args.data / 'manifest.json').read_text()))
    saved = read_checkpoint(args.checkpoint) if args.checkpoint else None
    if saved:
        if saved['config']['provenance']['dataset_manifest_sha256'] != manifest_sha:
            raise ValueError('checkpoint and readout dataset manifests differ')
        if list(manifest['option_ids']) != list(saved['config']['option_ids']):
            raise ValueError('checkpoint option order differs')
        config = LoopConfig(**saved['config']['loop'])
    else:
        config = loop_config('B0', 'L4')
    with run_lock(args.out):
        result_path = args.out / 'readout.json'
        if result_path.exists():
            print('Readout already complete; no model loaded.')
            return
        model = load_loop(config, manifest['option_ids'], device=args.device, dtype=args.dtype,
                          base_model='jevk5')
        if saved:
            model.load_adapter_state(saved['adapter'])
        captured = capture_last_token(model, rows, microbatch=args.microbatch)
        blocks = probe_blocks(captured['states'], [bool(r['answer']) for r in rows],
                              [r['d'] for r in rows], [r['graph_id'] for r in rows], device=args.device)
        atomic_json(result_path, {
            'data_manifest_sha256': manifest_sha,
            'checkpoint_sha256': sha(args.checkpoint.read_bytes()) if saved else None,
            'checkpoint_settings': saved['config'].get('settings') if saved else None,
            'loop': asdict(config), 'split': args.split, 'threshold': THRESHOLD,
            'blocks': {str(b): v for b, v in blocks.items()},
            'first_readable_block': first_readable_block(blocks)})
        print(json.dumps({'first_readable_block': first_readable_block(blocks)}))


if __name__ == '__main__':
    main()
