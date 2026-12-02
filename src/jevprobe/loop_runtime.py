"""Explicit pretrained-run entry points and frozen dataset provenance."""
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path

import torch

from jevprobe.evaluate import source_digest
from jevprobe.loop_data import read_records, sha
from jevprobe.loop_training import seed_all
from jevprobe.looped import LoopConfig, LoopedDecision
from jevprobe.models import load_model
from jevprobe.readout import letter_ids

MODEL = 'alibiserikbay/JevK5'
REVISION = 'c4f7fdb3aeab5582336406e78d3bef11bf98833d'


@dataclass(frozen=True)
class BaseModel:
    repo: str
    revision: str
    data: Path  # default prepared-data directory for this model
    runs: Path  # default training output root for this model


# Pinned checkpoints the loop may be retrofitted onto. JevK5 is the default everywhere; base Qwen3.5-4B is
# the model JevK5 was fine-tuned from, used to test whether loop gains depend on JevK5's decision training.
BASE_MODELS = {
    'jevk5': BaseModel(MODEL, REVISION, Path('data/loop-pilot'), Path('runs/loop-pilot')),
    'qwen3.5-4b': BaseModel('Qwen/Qwen3.5-4B', '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
                            Path('data/loop-pilot-qwen'), Path('runs/loop-base-qwen')),
    # Other sizes of the same decision fine-tune (same 3:1 Gated DeltaNet / attention pattern, so the
    # L4 region, blocks 9 to 12, is one hybrid unit in each), for the scale replication.
    'jevk5-9b': BaseModel('alibiserikbay/JevK5-9B', 'd6521a18a86999190e9d775c915af3d6d6772fc4',
                          Path('data/loop-pilot-9b'), Path('runs/loop-scale-9b')),
    'jevk5-2b': BaseModel('alibiserikbay/JevK5-2B', '7922d1f55df137b72ef763fced56fd09efc5e99d',
                          Path('data/loop-pilot-2b'), Path('runs/loop-scale-2b')),
}
DEFAULT_BASE_MODEL = 'jevk5'


def base_model_entry(key=DEFAULT_BASE_MODEL):
    if key not in BASE_MODELS:
        raise ValueError(f'unknown base model {key!r}; choose one of {", ".join(BASE_MODELS)}')
    return BASE_MODELS[key]


def base_model_identity(key=DEFAULT_BASE_MODEL):
    """(repository, pinned revision) of a registered base model."""
    entry = base_model_entry(key)
    return entry.repo, entry.revision


def describe_base_model(key=DEFAULT_BASE_MODEL):
    repo, revision = base_model_identity(key)
    return {'key': key, 'repo': repo, 'revision': revision}


def read_prepared(directory, split, *, allow_final=False, base_model=DEFAULT_BASE_MODEL):
    if split.startswith('final') and not allow_final:
        raise ValueError('final test is sealed; --allow-final is required')
    expected = base_model_identity(base_model)
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if (manifest['model'], manifest['revision']) != expected:
        raise ValueError('dataset was prepared for a different checkpoint')
    path = directory / f'{split}.jsonl'
    if path.name not in manifest['files'] or sha(path.read_bytes()) != manifest['files'][path.name]:
        raise ValueError('prepared dataset hash changed')
    rows = read_records(path, allow_final=allow_final, train=split == 'train')
    role = 'final' if split.startswith('final') else split.split('-')[0]
    if any(r['split'] != role for r in rows):
        raise ValueError('prepared file contains another split role')
    return rows, manifest


def loop_config(arm, region, rank=16, alpha=32., checkpointing=True):
    if arm not in ('S1', 'R2', 'U2', 'UG4', 'B0', 'B2', 'B4'):
        raise ValueError('unknown arm')
    trained = arm in ('S1', 'R2', 'U2', 'UG4')
    return LoopConfig(region=region, applications={'S1': 1, 'R2': 2, 'U2': 2, 'UG4': 4,
                                                  'B0': 1, 'B2': 2, 'B4': 4}[arm],
                      rank=rank if trained else 0, alpha=alpha,
                      gated=arm in ('R2', 'U2', 'UG4'), independent=arm in ('U2', 'UG4'),
                      activation_checkpointing=checkpointing)


def provenance(manifest, base_model=DEFAULT_BASE_MODEL):
    root = Path(__file__).resolve().parents[2]
    scripts = ('prepare_loop_data.py', 'train_loop.py', 'evaluate_loop.py', 'report_loop.py',
               'check_loop_training.py', 'compare_loop.py')
    repo, revision = base_model_identity(base_model)
    return {'base_model': repo, 'revision': revision, 'dataset_manifest_sha256': sha(manifest),
            'source_sha256': source_digest(),
            'scripts_sha256': {name: sha((root / 'scripts' / name).read_bytes()) for name in scripts},
            'versions': {p: version(p) for p in ('torch', 'transformers', 'numpy', 'jevk5')}}


def load_loop(config, option_ids, *, device='cuda', dtype='bfloat16', seed=20261019,
              base_model=DEFAULT_BASE_MODEL):
    repo, revision = base_model_identity(base_model)
    if version('transformers') != '5.18.0':
        raise RuntimeError('loop runner is validated against transformers==5.18.0; use that version')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('requested CUDA device is unavailable')
    if device.startswith('cuda') and dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('requested CUDA device does not support bf16')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('requested MPS device is unavailable')
    if device == 'cpu' and dtype != 'float32':
        raise ValueError('CPU reference runs use float32')
    model, tokenizer = load_model(repo, device, getattr(torch, dtype), revision, local_files_only=True)
    if tuple(option_ids) != letter_ids(tokenizer):
        raise ValueError('prepared option IDs differ from the pinned tokenizer')
    seed_all(seed, torch.device(device))
    return LoopedDecision(model, option_ids, config)
