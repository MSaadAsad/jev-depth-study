"""Bounded performance diagnostic; never writes to experiment result directories.

Compare the existing scalar patch path with independent interventions batched
along the batch axis. Two existing pairs, three layers, one model at a time.
Recorded memory maxima are sampled driver allocations, not exact live peaks.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import threading
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')

import torch
import compose_patch as compose
from jevprobe.data.transitive import Example
from jevprobe.evaluate import atomic_json
from jevprobe.hooks import find_decoder_layers, find_text_decoder
from jevprobe.models import load_model
from jevprobe.readout import forward_score, letter_ids
from patch_matched import patched_score

MODELS = {
    'jev': (compose.MODEL, compose.REVISION),
    'qwen': ('Qwen/Qwen3.5-4B', '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'),
}
LAYERS = (16, 20, 32)


def memory():
    return {'tensor_bytes': torch.mps.current_allocated_memory(),
            'driver_bytes': torch.mps.driver_allocated_memory(),
            'recommended_bytes': torch.mps.recommended_max_memory()}


@contextmanager
def sampled_memory(result):
    stop = threading.Event()
    result.update(memory())
    def sample():
        while not stop.wait(.1):
            values = memory()
            for k in ('tensor_bytes', 'driver_bytes'):
                result[k] = max(result[k], values[k])
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        values = memory()
        for k in ('tensor_bytes', 'driver_bytes'):
            result[k] = max(result[k], values[k])


@torch.inference_mode()
def capture(model, inputs, ids, positions):
    states, handles = {}, []
    blocks = find_decoder_layers(model)
    idx = torch.tensor(positions, device=inputs.device)
    def save(layer):
        def hook(_m, _i, output):
            tensor = output[0] if isinstance(output, tuple) else output
            states[layer] = tensor[0].index_select(0, idx).detach().clone()
        return hook
    try:
        # Capture all layers to measure the storage needed by a full-layer sweep.
        for layer in range(1, len(blocks) + 1):
            handles.append(blocks[layer - 1].register_forward_hook(save(layer)))
        score = forward_score(model, inputs, ids)
    finally:
        for h in handles:
            h.remove()
    return score, states


@torch.inference_mode()
def batch_scores(model, inputs, ids, jobs, blocks, decoder):
    """Each row gets exactly one intervention, even across different layers."""
    handles = []
    def intervene(layer):
        selected = [(row, job) for row, job in enumerate(jobs) if job['layer'] == layer]
        def hook(_m, _i, output):
            tensor = output[0] if isinstance(output, tuple) else output
            patched = tensor.clone()
            for row, job in selected:
                patched[row, job['positions']] = job['values']
            return (patched, *output[1:]) if isinstance(output, tuple) else patched
        return hook
    try:
        for layer in sorted({j['layer'] for j in jobs}):
            handles.append(blocks[layer - 1].register_forward_hook(intervene(layer)))
        out = decoder(input_ids=inputs.expand(len(jobs), -1).contiguous(),
                      use_cache=False, return_dict=True)
        h = out.last_hidden_state[:, -1].float()
        head = model.get_output_embeddings()
        a, b = head.weight[list(ids)].float()
        scores = h @ (a - b)
        if head.bias is not None:
            scores = scores + head.bias[ids[0]].float() - head.bias[ids[1]].float()
        return scores.cpu().tolist()
    finally:
        for h in handles:
            h.remove()


def run_case(model, tok, case):
    ids = letter_ids(tok)
    layouts = [compose.layout(Example.from_dict(case[k]), tok) for k in ('source', 'counterfactual')]
    inputs = [torch.tensor([x['input_ids']], device='mps') for x in layouts]
    positions = sorted({p for group in compose.GROUPS for side in (0, 1)
                        for p in case['positions'][group][side]})
    peaks = {}
    with sampled_memory(peaks):
        source_score, states = capture(model, inputs[0], ids, positions)
        cf_score = forward_score(model, inputs[1], ids)
    jobs = []
    for layer in LAYERS:
        for group in compose.GROUPS:
            src, dst = case['positions'][group]
            if src:
                values = states[layer][[positions.index(p) for p in src]]
                jobs.append({'layer': layer, 'group': group, 'positions': dst, 'values': values})
    record = {'uid': case['uid'], 'depth': case['d'], 'tokens': len(layouts[0]['input_ids']),
              'source_score': source_score, 'counterfactual_score': cf_score,
              'captured_state_bytes': sum(x.numel() * x.element_size() for x in states.values()),
              'capture_sampled_memory': peaks, 'interventions': len(jobs), 'trials': []}
    blocks, decoder = find_decoder_layers(model), find_text_decoder(model)
    reference = None
    # Repeat scalar last to expose warm-up/thermal/order effects.
    for size in (1, 2, 4, 1):
        torch.mps.synchronize()
        torch.mps.empty_cache()
        trial = {'batch_size': size, 'sampled_memory': {}}
        start = time.perf_counter()
        scores = []
        try:
            with sampled_memory(trial['sampled_memory']):
                if size == 1:
                    scores = [patched_score(model, inputs[1], ids, j['layer'], j['positions'], j['values']) for j in jobs]
                else:
                    for i in range(0, len(jobs), size):
                        scores.extend(batch_scores(model, inputs[1], ids, jobs[i:i + size], blocks, decoder))
                torch.mps.synchronize()
            if not all(math.isfinite(s) for s in scores):
                raise ValueError('Nonfinite benchmark score')
            if reference is None:
                reference = scores
            errors = [abs(a - b) for a, b in zip(scores, reference)]
            trial.update(seconds=time.perf_counter() - start, max_abs_score_error=max(errors),
                         answer_sign_mismatches=sum((a > 0) != (b > 0) for a, b in zip(scores, reference)),
                         score_tolerance=.05, passes_score_tolerance=max(errors) <= .05, scores=scores)
        except torch.OutOfMemoryError as exc:
            trial.update(error='out_of_memory', detail=str(exc))
            record['trials'].append(trial)
            print(json.dumps({'uid': case['uid'], **trial}), flush=True)
            break
        record['trials'].append(trial)
        print(json.dumps({'uid': case['uid'], **trial}), flush=True)
    return record


@contextmanager
def reuse_prefix(blocks, cached, layer):
    """Batch-one eval only: reuse the unchanged counterfactual block outputs."""
    originals = []
    missing = object()
    try:
        for i in range(layer):
            block = blocks[i]
            originals.append((block, vars(block).get('forward', missing)))
            def saved_forward(*_args, state=cached[i + 1], **_kwargs):
                return state
            block.forward = saved_forward
        yield
    finally:
        for block, original in originals:
            if original is missing:
                delattr(block, 'forward')
            else:
                block.forward = original


@torch.inference_mode()
def prefix_main(args):
    reference = json.loads(Path('output/patch-benchmark/summary.json').read_text())
    if 'finished_at' not in reference:
        raise RuntimeError('Finish the independent scalar baseline benchmark first')
    plan = json.loads(Path('runs/composition-patching/plan.json').read_text())
    cases = {c['uid']: c for c in plan['cases']}
    report = {'started_at': datetime.now(timezone.utc).isoformat(), 'models': {},
              'scope': 'Diagnostic only. Same two pairs, batch one; skip recomputing unchanged counterfactual prefix.',
              'environment': 'User reports concurrent music and YouTube; timings are not an isolated hardware benchmark.'}
    args.out.mkdir(parents=True, exist_ok=True)
    selected_layers = tuple(args.layers) if args.layers else LAYERS
    report['layers_timed'] = list(selected_layers)
    for name in args.models:
        repo, revision = MODELS[name]
        print(f'Loading {name} for prefix-reuse correctness check', flush=True)
        model, tok = load_model(repo, 'mps', torch.bfloat16, revision=revision)
        ids, blocks = letter_ids(tok), find_decoder_layers(model)
        report['models'][name] = []
        for old in reference['models'][name]['cases']:
            case = cases[old['uid']]
            layouts = [compose.layout(Example.from_dict(case[k]), tok) for k in ('source', 'counterfactual')]
            inputs = [torch.tensor([x['input_ids']], device='mps') for x in layouts]
            positions = sorted({p for g in compose.GROUPS for side in (0, 1) for p in case['positions'][g][side]})
            _, states = capture(model, inputs[0], ids, positions)
            cached, handles = {}, []
            def save(layer):
                def hook(_m, _i, output):
                    if not isinstance(output, torch.Tensor):
                        raise TypeError('Prefix prototype requires tensor decoder-block outputs')
                    cached[layer] = output.detach().clone()
                return hook
            torch.mps.synchronize()
            start = time.perf_counter()
            try:
                for i, block in enumerate(blocks, 1):
                    handles.append(block.register_forward_hook(save(i)))
                cf_score = forward_score(model, inputs[1], ids)
            finally:
                for h in handles:
                    h.remove()
            cache_seconds = time.perf_counter() - start
            jobs = []
            for layer in selected_layers:
                for group in compose.GROUPS:
                    src, dst = case['positions'][group]
                    if src:
                        jobs.append((layer, dst, states[layer][[positions.index(p) for p in src]]))
            peaks, scores = {}, []
            torch.mps.synchronize()
            start = time.perf_counter()
            with sampled_memory(peaks):
                for layer, dst, values in jobs:
                    with reuse_prefix(blocks, cached, layer):
                        scores.append(patched_score(model, inputs[1], ids, layer, dst, values))
                torch.mps.synchronize()
            seconds = time.perf_counter() - start
            old_keys = [(layer, group) for layer in LAYERS for group in compose.GROUPS
                        if case['positions'][group][0]]
            gold = dict(zip(old_keys, old['trials'][0]['scores']))
            new_keys = [(layer, group) for layer in selected_layers for group in compose.GROUPS
                        if case['positions'][group][0]]
            # Original scalar scores cover 16/20/32; validate two interventions
            # at every newly timed layer on the first pair for each model.
            validation_seconds = 0.
            if old is reference['models'][name]['cases'][0]:
                vstart = time.perf_counter()
                for layer in selected_layers:
                    if layer in LAYERS:
                        continue
                    for group in ('decision', 'query_names'):
                        src, dst = case['positions'][group]
                        values = states[layer][[positions.index(p) for p in src]]
                        gold[(layer, group)] = patched_score(model, inputs[1], ids, layer, dst, values)
                torch.mps.synchronize()
                validation_seconds = time.perf_counter() - vstart
            errors = [abs(score - gold[key]) for key, score in zip(new_keys, scores) if key in gold]
            # Confirm all temporary forward replacements were removed.
            restored_score = forward_score(model, inputs[1], ids)
            row = {'uid': old['uid'], 'depth': old['depth'], 'interventions': len(jobs),
                   'prefix_cache_bytes': sum(t.numel() * t.element_size() for t in cached.values()),
                   'cache_seconds': cache_seconds, 'intervention_seconds': seconds,
                   'max_abs_score_error': max(errors), 'bitwise_equal_scores': all(e == 0 for e in errors),
                   'compared_scores': len(errors), 'validation_seconds': validation_seconds,
                   'counterfactual_error_vs_reference': abs(cf_score - old['counterfactual_score']),
                   'restored_forward_error': abs(restored_score - cf_score), 'sampled_memory': peaks,
                   'scores': scores}
            report['models'][name].append(row)
            atomic_json(args.out / 'summary.json', report)
            print(json.dumps({'model': name, **row}), flush=True)
            if max(errors) > 1e-5 or row['restored_forward_error'] > 1e-5:
                raise RuntimeError('Prefix reuse failed scalar-equivalence check')
            del states, cached, jobs, inputs
        del model, tok, blocks
        gc.collect()
        torch.mps.empty_cache()
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    atomic_json(args.out / 'summary.json', report)
    print(f'Prefix diagnostic complete: {args.out / "summary.json"}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', nargs='+', choices=MODELS, default=['jev', 'qwen'])
    ap.add_argument('--out', type=Path, default=Path('output/patch-benchmark'))
    ap.add_argument('--prefix-reuse', action='store_true', help='Validate batch-one prefix reuse against the completed scalar baseline')
    ap.add_argument('--layers', type=int, nargs='+', help='Layers to time in the prefix diagnostic (1-based decoder blocks)')
    args = ap.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple GPU not available; do not substitute CPU timings')
    # Keep the allocator below Apple's recommended working set; no unlimited override.
    torch.mps.set_per_process_memory_fraction(.9)
    if args.prefix_reuse:
        if args.layers and (len(set(args.layers)) != len(args.layers) or not all(1 <= l <= 32 for l in args.layers)):
            ap.error('layers must be distinct decoder-block indices from 1 to 32')
        if args.out == Path('output/patch-benchmark'):
            args.out = Path('output/patch-prefix-benchmark')
        prefix_main(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path('runs/composition-patching/plan.json').read_text())
    cases = [next(c for c in plan['cases'] if c['d'] == d) for d in (1, 6)]
    report = {'started_at': datetime.now(timezone.utc).isoformat(), 'torch': torch.__version__,
              'layers_timed': list(LAYERS), 'capture_layers': 'all decoder blocks',
              'gpu_utilization': 'not measured',
              'scope': 'Two fixed existing pairs; diagnostic only, not a full-study ETA or experimental result.',
              'memory_note': 'Sampled MPS tensor/driver maxima include cache; not guaranteed exact peaks or total system memory.',
              'models': {}}
    atomic_json(args.out / 'summary.json', report)
    for name in args.models:
        repo, revision = MODELS[name]
        print(f'Loading {name}; bounded two-pair diagnostic only', flush=True)
        start = time.perf_counter()
        model, tok = load_model(repo, 'mps', torch.bfloat16, revision=revision)
        torch.mps.synchronize()
        entry = {'repo': repo, 'revision': revision, 'load_seconds': time.perf_counter() - start,
                 'parameters': sum(p.numel() for p in model.parameters()),
                 'after_load_memory': memory(), 'cases': []}
        report['models'][name] = entry
        print(json.dumps({'model': name, 'after_load_memory': entry['after_load_memory']}), flush=True)
        for case in cases:
            entry['cases'].append(run_case(model, tok, case))
            atomic_json(args.out / 'summary.json', report)
        del model, tok
        gc.collect()
        torch.mps.empty_cache()
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    atomic_json(args.out / 'summary.json', report)
    print(f'Benchmark complete: {args.out / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
