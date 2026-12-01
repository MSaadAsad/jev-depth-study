"""Shared CPU-testable training/evaluation and exact optimizer-boundary resume."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from jevprobe.evaluate import atomic_json, run_lock
from jevprobe.loop_data import sha


RG_GATE_LEARNING_RATE = 1e-2


@dataclass(frozen=True)
class TrainSettings:
    seed: int = 20261019
    epochs: int = 2
    learning_rate: float = 3e-5
    effective_batch: int = 16
    microbatch: int = 1
    warmup_fraction: float = .05
    clip_norm: float = 1.0
    gate_learning_rate: float | None = None
    sample_applications: tuple[int, ...] | None = None

    def __post_init__(self):
        if min(self.epochs, self.effective_batch, self.microbatch) < 1:
            raise ValueError('epochs and batch sizes must be positive')
        if self.microbatch > self.effective_batch or self.learning_rate <= 0 or self.clip_norm <= 0:
            raise ValueError('invalid training settings')
        if not all(math.isfinite(v) for v in (self.learning_rate, self.clip_norm, self.warmup_fraction)):
            raise ValueError('training settings must be finite')
        if not 0 <= self.warmup_fraction <= 1:
            raise ValueError('invalid warmup fraction')
        if self.gate_learning_rate is not None and not (
                math.isfinite(self.gate_learning_rate) and self.gate_learning_rate > 0):
            raise ValueError('invalid gate learning rate')
        if self.sample_applications is not None:
            values = tuple(self.sample_applications)
            if (not values or len(set(values)) != len(values)
                    or any(type(v) is not int or v < 1 for v in values)):
                raise ValueError('sample_applications must be nonempty, distinct integers >= 1')
            object.__setattr__(self, 'sample_applications', values)


def seed_all(seed, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)


def rng_state(device):
    n = np.random.get_state()
    result = {'python': random.getstate(), 'numpy': [n[0], n[1].tolist(), n[2], n[3], n[4]],
              'torch': torch.get_rng_state()}
    if device.type == 'cuda':
        result['cuda'] = torch.cuda.get_rng_state_all()
    elif device.type == 'mps':
        result['mps'] = torch.mps.get_rng_state()
    return result


def restore_rng(state, device):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])
    elif device.type == 'mps':
        torch.mps.set_rng_state(state['mps'].cpu())


def batch_plan(rows, settings):
    if not rows:
        raise ValueError('training set is empty')
    rng, plan = random.Random(settings.seed), []
    for _ in range(settings.epochs):
        order = sorted(range(len(rows)), key=lambda i: (rows[i]['n_tokens'], rows[i]['id']))
        batches = []
        for start in range(0, len(order), settings.effective_batch * 8):
            bucket = order[start:start + settings.effective_batch * 8]
            rng.shuffle(bucket)
            batches.extend(bucket[i:i + settings.effective_batch]
                           for i in range(0, len(bucket), settings.effective_batch))
        rng.shuffle(batches)
        plan.extend(batches)
    return plan


def application_schedule(settings, total_updates):
    """Per-update loop counts for varied-K training; independent of batch_plan and global RNGs."""
    if settings.sample_applications is None:
        return None
    rng = np.random.default_rng([settings.seed, 0x4B53])
    values = settings.sample_applications
    return [int(values[i]) for i in rng.integers(0, len(values), size=total_updates)]


def collate(rows, device):
    lengths = [len(r['input_ids']) for r in rows]
    if not lengths or min(lengths) < 1:
        raise ValueError('empty token sequence')
    ids = torch.zeros(len(rows), max(lengths), device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, r in enumerate(rows):
        n = lengths[i]
        ids[i, :n] = torch.tensor(r['input_ids'], device=device)
        mask[i, :n] = 1
    return ids, mask, torch.tensor([r['label'] for r in rows], device=device)


def amp(device, dtype):
    return torch.autocast(device_type='cuda', dtype=torch.bfloat16) if (
        device.type == 'cuda' and dtype == torch.bfloat16) else nullcontext()


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def metrics(rows):
    if any(not math.isfinite(r['nll']) or not 0 <= r['confidence'] <= 1 for r in rows):
        raise ValueError('invalid scored predictions')
    result = {}
    for depth in ['all', *sorted({r['d'] for r in rows})]:
        cell = rows if depth == 'all' else [r for r in rows if r['d'] == depth]
        if not cell:
            continue
        n = len(cell)
        ece = 0.
        for b in range(10):
            subset = [r for r in cell if min(int(r['confidence'] * 10), 9) == b]
            if subset:
                ece += abs(np.mean([r['correct'] for r in subset]) -
                           np.mean([r['confidence'] for r in subset])) * len(subset) / n
        result[str(depth)] = {'n': n, 'accuracy': sum(r['correct'] for r in cell) / n,
                              'nll': sum(r['nll'] for r in cell) / n, 'ece': float(ece)}
    for label, depths in [('trained', (1, 2, 3)), ('extrapolation', (4, 5, 6))]:
        values = [result[str(d)] for d in depths if str(d) in result]
        if values:
            result[label] = {'accuracy': float(np.mean([v['accuracy'] for v in values])),
                             'nll': float(np.mean([v['nll'] for v in values])),
                             'n': sum(v['n'] for v in values)}
    return result


@torch.no_grad()
def evaluate(model, rows, *, microbatch=1, applications=None, measure=False):
    if microbatch < 1 or not rows:
        raise ValueError('evaluation needs data and a positive batch size')
    device = next(model.parameters()).device
    dtype = model.decoder.embed_tokens.weight.dtype
    was_training = model.training
    model.eval()
    predictions = []
    try:
        if measure:
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            # One warmup forward; timings below describe this workload, not a general benchmark.
            ids, mask, _ = collate(rows[:microbatch], device)
            with amp(device, dtype):
                model(ids, mask, applications=applications)
            synchronize(device)
        for start in range(0, len(rows), microbatch):
            batch = rows[start:start + microbatch]
            ids, mask, labels = collate(batch, device)
            if measure:
                synchronize(device)
            begin = time.perf_counter()
            with amp(device, dtype):
                logits = model(ids, mask, applications=applications)
            if measure:
                synchronize(device)
            elapsed = time.perf_counter() - begin
            logp = F.log_softmax(logits.float(), -1)
            if not torch.isfinite(logp).all():
                raise ValueError('nonfinite evaluation logits')
            probabilities = logp.exp()
            for index, r in enumerate(batch):
                pred = int(logits[index].argmax())
                predictions.append({'id': r['id'], 'base_id': r.get('base_id', r['id']),
                                    'graph_id': r['graph_id'], 'd': r['d'], 'label': r['label'],
                                    'split': r['split'], 'n_tokens': r['n_tokens'],
                                    'prompt_sha256': r['prompt_sha256'],
                                    'correct': pred == r['label'], 'prediction': pred,
                                    'confidence': float(probabilities[index].max()),
                                    'nll': float(-logp[index, labels[index]]),
                                    'score': float(logits[index, 0] - logits[index, 1]),
                                    **({'batch_seconds': elapsed, 'batch_size': len(batch)} if measure else {}),
                                    **{k: r[k] for k in ('off_path', 'endpoint_cue') if k in r}})
    finally:
        model.train(was_training)
    resource = {'measured': measure, 'microbatch': microbatch, 'flops': None}
    if measure and device.type == 'cuda':
        resource['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    elif measure and device.type == 'mps':
        resource['mps_driver_allocated_at_end_bytes'] = torch.mps.driver_allocated_memory()
    return {'metrics': metrics(predictions), 'predictions': predictions, 'resources': resource}


def atomic_torch(path, payload):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(payload, f); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def read_checkpoint(path):
    value = torch.load(path, map_location='cpu', weights_only=True)
    if value.get('schema') != 1 or value.get('kind') != 'jevprobe-loop-training':
        raise ValueError('not a supported loop checkpoint')
    return value


def training_config(loop, option_ids, train_rows, dev_rows, settings, provenance, device, dtype):
    plan = batch_plan(train_rows, settings)
    return {'loop': asdict(loop), 'settings': asdict(settings), 'option_ids': list(option_ids),
            'plan_hash': sha(plan), 'train_hash': sha(train_rows), 'dev_hash': sha(dev_rows),
            'provenance': provenance, 'device': str(device), 'dtype': str(dtype)}


def check_training_step(model, rows, *, learning_rate=3e-5):
    """One disposable representative update; called only by an explicit hardware check."""
    device, dtype = next(model.parameters()).device, model.decoder.embed_tokens.weight.dtype
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError('resource check needs a trainable arm')
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.)
    model.train()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    ids, mask, target = collate(rows, device)
    synchronize(device)
    started = time.perf_counter()
    with amp(device, dtype):
        loss = F.cross_entropy(model(ids, mask).float(), target)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite resource-check loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    synchronize(device)
    result = {'seconds_for_one_update': time.perf_counter() - started, 'loss': float(loss.detach()),
              'gradient_norm': float(norm), 'microbatch': len(rows), 'padded_length': ids.shape[1],
              'device': str(device), 'dtype': str(dtype), 'full_run_eta': None,
              'interpretation': 'one measured disposable update, not a full-run estimate'}
    if device.type == 'cuda':
        info = torch.cuda.get_device_properties(device)
        result.update(gpu_name=info.name, total_device_bytes=info.total_memory,
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    elif device.type == 'mps':
        result['mps_driver_allocated_at_end_bytes'] = torch.mps.driver_allocated_memory()
    return result


@contextmanager
def defer_interrupt():
    # Complete an optimizer/scheduler/checkpoint transaction before delivering Ctrl-C.
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT}) if hasattr(signal, 'pthread_sigmask') else None
    try:
        yield
    finally:
        if old is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, old)


def fit(model, train_rows, dev_rows, out, settings, *, provenance, stop_after_updates=None):
    if any(r['d'] > 3 or r['split'] != 'train' for r in train_rows):
        raise ValueError('training may only use training-role depths 1..3')
    if not dev_rows or any(r['split'] != 'dev' for r in dev_rows):
        raise ValueError('development records must have dev role')
    if settings.gate_learning_rate is not None and model.gate is None:
        raise ValueError('gate learning rate set but the loop has no gate')
    if settings.sample_applications is not None and (model.loop_config.independent or model.gate is None):
        raise ValueError('sampled applications require a shared, gated loop')
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError('no trainable parameters')
    model.trainable_summary()
    device, out = next(model.parameters()).device, Path(out)
    dtype = model.decoder.embed_tokens.weight.dtype
    plan = batch_plan(train_rows, settings)
    applications = application_schedule(settings, len(plan))
    config = training_config(model.loop_config, model.option_ids, train_rows, dev_rows, settings,
                             provenance, device, dtype)
    if settings.gate_learning_rate is None:
        optimizer = torch.optim.AdamW(params, lr=settings.learning_rate, weight_decay=0.)
    else:
        optimizer = torch.optim.AdamW(
            [{'params': [p for p in params if p is not model.gate]},
             {'params': [model.gate], 'lr': settings.gate_learning_rate}],
            lr=settings.learning_rate, weight_decay=0.)
    warmup = max(1, math.ceil(len(plan) * settings.warmup_fraction))
    schedule = lambda s: min(1., (s + 1) / warmup) * .5 * (1 + math.cos(math.pi * min(s, len(plan)) / len(plan)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    with run_lock(out):
        path = out / 'checkpoint.pt'
        step, history = 0, []
        if path.exists():
            saved = read_checkpoint(path)
            if saved['config'] != config:
                raise ValueError('training resume provenance/configuration changed')
            model.load_adapter_state(saved['adapter'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            step, history = saved['step'], saved['history']
            if not 0 <= step <= len(plan) or scheduler.last_epoch != step or saved['total_updates'] != len(plan):
                raise ValueError('invalid checkpoint cursor/scheduler')
            restore_rng(saved['rng'], device)
        else:
            if any((out / name).exists() for name in ('status.json', 'after.json', 'before.json')):
                raise ValueError('orphaned training artifacts without a checkpoint')
            seed_all(settings.seed, device)

        def save():
            atomic_torch(path, {'schema': 1, 'kind': 'jevprobe-loop-training', 'config': config,
                                'step': step, 'total_updates': len(plan), 'history': history, 'adapter': model.adapter_state(),
                                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                                'rng': rng_state(device)})

        if not path.exists():
            save()
        if not (out / 'before.json').exists():
            atomic_json(out / 'before.json', evaluate(model, dev_rows, microbatch=settings.microbatch))
        model.train()
        atomic_json(out / 'trainable.json', model.trainable_summary())
        try:
            while step < len(plan) and (stop_after_updates is None or step < stop_after_updates):
                batch = [train_rows[i] for i in plan[step]]
                k_used = applications[step] if applications is not None else model.loop_config.applications
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.
                started = time.perf_counter()
                for start in range(0, len(batch), settings.microbatch):
                    chunk = batch[start:start + settings.microbatch]
                    ids, mask, target = collate(chunk, device)
                    with amp(device, dtype):
                        logits = model(ids, mask) if applications is None else model(
                            ids, mask, applications=k_used)
                        loss = F.cross_entropy(logits.float(), target, reduction='sum') / len(batch)
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite training loss')
                    loss.backward()
                    loss_sum += float(loss.detach())
                norm = torch.nn.utils.clip_grad_norm_(params, settings.clip_norm, error_if_nonfinite=True)
                with defer_interrupt():
                    optimizer.step(); scheduler.step(); step += 1
                    gate = model.gate.detach().float() if model.gate is not None else None
                    history.append({'step': step, 'loss': loss_sum, 'applications': k_used, 'gradient_norm': float(norm),
                                    'gate_norm': float(gate.norm()) if gate is not None else None,
                                    'gate_mean_abs': float(gate.abs().mean()) if gate is not None else None,
                                    'gate_max_abs': float(gate.abs().max()) if gate is not None else None,
                                    'seconds': time.perf_counter() - started})
                    save()
                atomic_json(out / 'status.json', {'state': 'running', 'updates': step, 'total_updates': len(plan)})
            complete = step == len(plan)
            if complete:
                atomic_json(out / 'after.json', evaluate(model, dev_rows, microbatch=settings.microbatch))
            atomic_json(out / 'status.json', {'state': 'complete' if complete else 'paused',
                                             'updates': step, 'total_updates': len(plan)})
            return {'complete': complete, 'updates': step, 'total_updates': len(plan)}
        except BaseException:
            # Keep the last atomic optimizer-boundary checkpoint; replay an unfinished update.
            atomic_json(out / 'status.json', {'state': 'interrupted', 'updates': step,
                                             'total_updates': len(plan)})
            raise
