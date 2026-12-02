"""Explicit inference entry point for Stage 0 and trained loop checkpoints."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from jevprobe.evaluate import atomic_json, run_lock
from jevprobe.loop_data import sha
from jevprobe.loop_runtime import (BASE_MODELS, DEFAULT_BASE_MODEL, base_model_entry, base_model_identity,
                                   describe_base_model, load_loop, loop_config, provenance, read_prepared)
from jevprobe.loop_training import TrainSettings, batch_plan, evaluate, read_checkpoint
from jevprobe.looped import LoopConfig

LONG_SPLITS = ('dev-long', 'final-long')


def check_identity(saved, manifest, identity_dir, base_model=DEFAULT_BASE_MODEL):
    """Tie a checkpoint to the data it was trained on, independently of the data it is evaluated on.

    The training-data manifest (identity_dir) must hash to the value recorded in the checkpoint; when the
    evaluation data are a different dataset (long chains), the training dev split is also re-read and
    compared with the checkpoint's recorded dev hash. Every identity is that of the selected base model.
    Returns the identity manifest.
    """
    expected = base_model_identity(base_model)
    separate = identity_dir is not None
    identity = json.loads((Path(identity_dir) / 'manifest.json').read_text()) if separate else manifest
    previous = saved['config']['provenance']
    if (previous['base_model'], previous['revision']) != expected:
        raise ValueError('checkpoint belongs to a different base model')
    if separate and (identity['model'], identity['revision']) != expected:
        raise ValueError('training dataset was prepared for a different checkpoint')
    if previous['dataset_manifest_sha256'] != sha(identity):
        raise ValueError('checkpoint and evaluation dataset manifests differ' if not separate else
                         'checkpoint and training dataset manifests differ')
    saved_ids = saved['config']['option_ids']
    if list(manifest['option_ids']) != saved_ids or list(identity['option_ids']) != saved_ids:
        raise ValueError('checkpoint option order differs')
    if previous['source_sha256'] != provenance(manifest, base_model)['source_sha256']:
        raise ValueError('source implementation changed since training; use the frozen source checkout')
    if separate:
        for name in ('train.jsonl', 'dev.jsonl'):
            path = Path(identity_dir) / name
            if name not in identity['files'] or sha(path.read_bytes()) != identity['files'][name]:
                raise ValueError('prepared dataset hash changed')
        dev, _ = read_prepared(identity_dir, 'dev', base_model=base_model)
        if saved['config'].get('dev_hash') != sha(dev):
            raise ValueError('checkpoint was not trained against this development split')
    return identity


def training_identity(saved, directory, base_model=DEFAULT_BASE_MODEL):
    """Identity of a checkpoint's training data in another preparation (e.g. a second final test).

    Accepted only if this preparation's train and dev splits are exactly the rows the checkpoint
    trained and selected on, with the same batch plan.
    """
    config = saved['config']
    train, _ = read_prepared(directory, 'train', base_model=base_model)
    dev, _ = read_prepared(directory, 'dev', base_model=base_model)
    found = {'train_hash': sha(train), 'dev_hash': sha(dev),
             'plan_hash': sha(batch_plan(train, TrainSettings(**config['settings'])))}
    if any(config.get(key) != value for key, value in found.items()):
        raise ValueError('checkpoint and evaluation dataset manifests differ, and this preparation does not '
                         'contain the train/dev splits the checkpoint was trained on')
    return dict(found, training_manifest_sha256=config['provenance']['dataset_manifest_sha256'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', choices=tuple(BASE_MODELS), default=DEFAULT_BASE_MODEL,
                   help='checkpoint the loop is built on; data and trained checkpoints must belong to it')
    p.add_argument('--data', type=Path, help='default: the selected base model\'s data directory')
    p.add_argument('--split', choices=('dev', 'final', 'dev-context', 'final-context') + LONG_SPLITS, default='dev')
    p.add_argument('--identity-data', type=Path,
                   help='dataset directory whose manifest the checkpoint was trained on '
                        '(default: --data, or the selected model\'s pilot data for the long-chain splits)')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--arm', choices=('B0', 'B2', 'B4'), default='B0')
    p.add_argument('--region', choices=('L1', 'L4', 'X4', 'H2', 'H4'), default='L1')
    p.add_argument('--applications', type=int, choices=range(1, 17), metavar='K',
                   help='loop applications at evaluation, any integer from 1 to 16')
    p.add_argument('--out', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    p.add_argument('--microbatch', type=int, default=1)
    p.add_argument('--measure', action='store_true', help='record synchronized evaluation times and supported memory counters')
    p.add_argument('--allow-final', action='store_true', help='explicitly open the frozen final test after selection is fixed')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    entry = base_model_entry(args.base_model)
    args.data = args.data or entry.data
    if args.split.startswith('final') and not args.allow_final:
        p.error('final test is sealed; use --allow-final only after freezing selection')
    if not args.execute:
        print(json.dumps({'action': 'plan only; no datasets or weights loaded',
                          'base_model': describe_base_model(args.base_model), 'data': str(args.data),
                          'arm': args.arm, 'region': args.region, 'split': args.split,
                          'checkpoint': str(args.checkpoint) if args.checkpoint else None,
                          'applications': args.applications}, indent=2))
        return
    if args.out is None:
        p.error('--out is required for an executed evaluation')
    rows, manifest = read_prepared(args.data, args.split, allow_final=args.allow_final, base_model=args.base_model)
    saved = read_checkpoint(args.checkpoint) if args.checkpoint else None
    if saved and args.split.startswith('final') and saved['step'] != saved['total_updates']:
        raise ValueError('do not open the final test on an unfinished training run')
    config = LoopConfig(**saved['config']['loop']) if saved else loop_config(args.arm, args.region)
    identity_dir = args.identity_data or (entry.data if args.split in LONG_SPLITS else None)
    if identity_dir is not None and Path(identity_dir).resolve() == Path(args.data).resolve():
        identity_dir = None
    identity = long_identity = None
    if saved and identity_dir is not None:  # long chains: identity checked against the training data
        long_identity = check_identity(saved, manifest, identity_dir, base_model=args.base_model)
    elif saved:
        previous = saved['config']['provenance']
        if (previous['base_model'], previous['revision']) != base_model_identity(args.base_model):
            raise ValueError('checkpoint belongs to a different base model')
        if previous['dataset_manifest_sha256'] != sha(manifest):
            if args.split != 'final':
                raise ValueError('checkpoint and evaluation dataset manifests differ')
            # A later fresh final test is valid for this checkpoint only with identical train/dev splits.
            identity = training_identity(saved, args.data, base_model=args.base_model)
        if list(manifest['option_ids']) != saved['config']['option_ids']:
            raise ValueError('checkpoint option order differs')
        if previous['source_sha256'] != provenance(manifest, args.base_model)['source_sha256']:
            raise ValueError('source implementation changed since training; use the frozen source checkout')
    run = {'loop': asdict(config), 'applications': args.applications or config.applications,
           'split': args.split, 'checkpoint_sha256': sha(args.checkpoint.read_bytes()) if saved else None,
           'provenance': provenance(manifest, args.base_model), 'dtype': args.dtype, 'device': args.device,
           'microbatch': args.microbatch, 'measure': args.measure,
           'data_sha256': manifest['files'][f'{args.split}.jsonl']}
    if saved:
        run['training_config'] = saved['config']
        if long_identity is not None:
            run['identity_manifest_sha256'] = sha(long_identity)
    if identity is not None:
        run['training_data_identity'] = identity
    with run_lock(args.out):
        result_path = args.out / 'evaluation.json'
        if result_path.exists():
            if json.loads(result_path.read_text())['run'] != run:
                raise ValueError('existing evaluation differs; choose a new output directory')
            print('Evaluation already complete; no model loaded.')
            return
        model = load_loop(config, manifest['option_ids'], device=args.device, dtype=args.dtype,
                          base_model=args.base_model)
        if saved:
            model.load_adapter_state(saved['adapter'])
        result = evaluate(model, rows, microbatch=args.microbatch, applications=args.applications,
                          measure=args.measure)
        atomic_json(result_path, dict(result, run=run))
        print(json.dumps(result['metrics']))


if __name__ == '__main__':
    main()
