"""Train a single loop-pilot arm. Without --execute, print the plan only."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from jevprobe.loop_analysis import EXTENDED_RATES
from jevprobe.loop_runtime import (BASE_MODELS, DEFAULT_BASE_MODEL, base_model_entry, describe_base_model,
                                   load_loop, loop_config, provenance, read_prepared)
from jevprobe.loop_training import RG_GATE_LEARNING_RATE, TrainSettings, fit, read_checkpoint, training_config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', choices=tuple(BASE_MODELS), default=DEFAULT_BASE_MODEL,
                   help='checkpoint to retrofit; data, provenance and weights must all belong to it')
    p.add_argument('--data', type=Path, help='default: the selected base model\'s data directory')
    p.add_argument('--out', type=Path)
    p.add_argument('--arm', choices=('S1', 'R2', 'U2', 'RG', 'UG4', 'RK', 'RT4', 'UP4', 'S1R64'), default='R2')
    p.add_argument('--region', choices=('L1', 'L4', 'X4', 'H2', 'H4'), default='L1')
    p.add_argument('--lr', type=float, choices=EXTENDED_RATES, default=3e-5)
    p.add_argument('--out-root', type=Path, help='default: the selected base model\'s run directory')
    p.add_argument('--seed', type=int, default=20261019)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--microbatch', type=int, default=1)
    p.add_argument('--effective-batch', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    p.add_argument('--no-checkpointing', action='store_true')
    p.add_argument('--stop-after-updates', type=int, help='pause at an optimizer boundary; rerun without this to resume')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--matrix', action='store_true', help='print all pilot configurations (12, or 16 with --followup); never launch them')
    p.add_argument('--followup', action='store_true', help='with --matrix: print the S1/RG extended-grid follow-up')
    args = p.parse_args(argv)
    entry = base_model_entry(args.base_model)
    args.data, args.out_root = args.data or entry.data, args.out_root or entry.runs
    if args.matrix:
        if args.execute:
            p.error('--matrix only prints configurations; launch each arm explicitly')
        arms, rates = (('S1', 'RG'), EXTENDED_RATES) if args.followup else (('S1', 'R2'), (3e-5, 1e-4, 3e-4))
        print(json.dumps([{'arm': arm, 'region': region, 'lr': lr, 'seed': args.seed}
                          for region in ('L1', 'L4') for arm in arms for lr in rates], indent=2))
        return
    if args.followup:
        p.error('--followup applies only with --matrix')
    if args.arm == 'UP4':  # UG4 with rank-4 banks: same adapter parameter count as one rank-16 shared adapter
        config = loop_config('UG4', args.region, rank=4, alpha=8., checkpointing=not args.no_checkpointing)
    elif args.arm == 'S1R64':  # one-pass S1 at rank 64: same LoRA parameter count as UG4's four rank-16 banks
        config = loop_config('S1', args.region, rank=64, alpha=128., checkpointing=not args.no_checkpointing)
    else:
        config = loop_config('R2' if args.arm in ('RG', 'RK', 'RT4') else args.arm, args.region,
                             checkpointing=not args.no_checkpointing)
    if args.arm == 'RT4':  # RG trained with four shared applications
        config = replace(config, applications=4)
    settings = TrainSettings(args.seed, args.epochs, args.lr, args.effective_batch, args.microbatch,
                             gate_learning_rate=RG_GATE_LEARNING_RATE if args.arm in ('RG', 'UG4', 'RK', 'RT4', 'UP4') else None,
                             sample_applications=(1, 2, 3, 4) if args.arm == 'RK' else None)
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        p.error('--stop-after-updates must be positive')
    out = args.out or args.out_root / f'{args.arm}-{args.region}-lr{args.lr:g}-seed{args.seed}'
    if not args.execute:
        print(json.dumps({'action': 'plan only; no datasets or weights loaded',
                          'base_model': describe_base_model(args.base_model), 'data': str(args.data),
                          'out': str(out), 'loop': asdict(config), 'training': asdict(settings)}, indent=2))
        return
    train, manifest = read_prepared(args.data, 'train', base_model=args.base_model)
    dev, dev_manifest = read_prepared(args.data, 'dev', base_model=args.base_model)
    assert dev_manifest == manifest
    device = 'cuda:0' if args.device == 'cuda' else args.device
    recorded = provenance(manifest, base_model=args.base_model)
    expected = training_config(config, manifest['option_ids'], train, dev, settings,
                               recorded, torch.device(device), getattr(torch, args.dtype))
    if (out / 'checkpoint.pt').exists():
        saved = read_checkpoint(out / 'checkpoint.pt')
        if saved['config'] != expected:
            raise ValueError('training resume provenance/configuration changed')
        if saved['step'] == saved['total_updates'] and (out / 'after.json').exists():
            print('Training already complete; no weights loaded.')
            return
    model = load_loop(config, manifest['option_ids'], device=device, dtype=args.dtype, seed=args.seed,
                      base_model=args.base_model)
    result = fit(model, train, dev, out, settings, provenance=recorded,
                 stop_after_updates=args.stop_after_updates)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
