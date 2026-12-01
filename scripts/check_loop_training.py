"""Plan or explicitly run one disposable longest-batch training resource check."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json
from jevprobe.loop_runtime import load_loop, loop_config, provenance, read_prepared
from jevprobe.loop_training import check_training_step


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/loop-pilot'))
    p.add_argument('--arm', choices=('S1', 'R2', 'U2'), default='R2')
    p.add_argument('--region', choices=('L1', 'L4'), default='L4')
    p.add_argument('--microbatch', type=int, default=1)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    p.add_argument('--out', type=Path)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if args.microbatch < 1:
        p.error('microbatch must be positive')
    config = loop_config(args.arm, args.region)
    if not args.execute:
        print(json.dumps({'action': 'plan only; no training or weights loaded', 'loop': asdict(config),
                          'microbatch': args.microbatch, 'device': args.device}, indent=2))
        return
    if args.out is None:
        p.error('--out is required; this is a separate resource record, not a pilot checkpoint')
    if args.out.exists():
        raise ValueError('resource record exists; choose a fresh output path')
    rows, manifest = read_prepared(args.data, 'train')
    if args.microbatch > len(rows):
        p.error('microbatch exceeds training dataset')
    longest = sorted(rows, key=lambda r: (-r['n_tokens'], r['id']))[:args.microbatch]
    model = load_loop(config, manifest['option_ids'], device=args.device, dtype=args.dtype)
    result = check_training_step(model, longest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, dict(result, provenance=provenance(manifest), loop=asdict(config),
                               temporary_update_discarded=True))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
