"""Prepare audited loop datasets only with --write; defaults to a preparation plan."""
import argparse
import json
from pathlib import Path

from jevprobe.data.transitive import load_jsonl
from jevprobe.evaluate import atomic_json, source_digest
from jevprobe.loop_data import historical_examples, prepare_records, sha
from jevprobe.readout import letter_ids

MODEL = 'alibiserikbay/JevK5'
REVISION = 'c4f7fdb3aeab5582336406e78d3bef11bf98833d'
HISTORICAL = ('data/e1/test.jsonl', 'data/context-factorial/test.jsonl',
              'runs/composition-patching/plan.json', 'data/layer-followup/plan.json',
              'runs/query-confirmation/plan.json', 'runs/query-localization/plan.json')


def encode(files):
    return {f'{name}.jsonl': ''.join(json.dumps(r, sort_keys=True, allow_nan=False) + '\n'
                                     for r in records).encode() for name, records in files.items()}


def identities(records):
    """Identity keys only (no labels or answers): graph/family, prompt, token sequence and question ID."""
    keys = {'graph': set(), 'prompt': set(), 'token': set(), 'ID': set()}
    for r in records:
        keys['graph'].update((r['graph_id'], r['family_id']))
        keys['prompt'].add(r['prompt_sha256'])
        keys['token'].add(sha(r['input_ids']))
        keys['ID'].update((r['id'], r.get('base_id', r['id'])))
    return keys


def exclusion_audit(files, directories):
    """Require every new split to share no graph, family, prompt, token sequence or ID with any split of an
    earlier preparation, unless it is byte-identical to that preparation's file of the same name (as
    train and dev are for a second final test). Reads only identity fields of the earlier files."""
    payloads, result = encode(files), {}
    for directory in directories:
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        earlier = {}
        for name, digest in sorted(manifest['files'].items()):
            data = (directory / name).read_bytes()
            if sha(data) != digest:
                raise ValueError(f'{directory / name}: file hash differs from its manifest')
            earlier[name] = identities(json.loads(line) for line in data.decode().splitlines() if line)
        identical = sorted(name for name, data in payloads.items() if manifest['files'].get(name) == sha(data))
        checked = {}
        for role, records in files.items():
            if f'{role}.jsonl' in identical:
                continue
            new = identities(records)
            shared = {kind: sorted(set().union(*(e[kind] for e in earlier.values())) & values)
                      for kind, values in new.items()}
            for kind, values in shared.items():
                if values:
                    raise ValueError(f'{role}: shares {len(values)} {kind} key(s) with {directory}')
            checked[role] = {'n': len(records), 'compared_files': sorted(earlier),
                             **{f'shared_{kind}': 0 for kind in shared}}
        result[str(directory)] = {'manifest_sha256': sha(manifest), 'files': manifest['files'],
                                  'identical_files': identical, 'checked': checked}
    return result


def write_prepared(out, files, metadata):
    """Freeze manifest last; never adopt or overwrite a partial preparation."""
    out = Path(out)
    payloads = encode(files)
    manifest = dict(metadata, schema=1, files={name: sha(data) for name, data in payloads.items()})
    path = out / 'manifest.json'
    if out.exists() and any(out.iterdir()):
        if not path.exists() or json.loads(path.read_text()) != manifest:
            raise ValueError('existing preparation differs or is incomplete; choose a new output directory')
        for name, data in payloads.items():
            if (out / name).read_bytes() != data:
                raise ValueError('frozen prepared data changed')
        return manifest
    out.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        (out / name).write_bytes(data)
    atomic_json(path, manifest)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('data/e1/train.jsonl'))
    p.add_argument('--out', type=Path, default=Path('data/loop-pilot'))
    p.add_argument('--write', action='store_true')
    p.add_argument('--context', action='store_true', help='also prepare secondary context diagnostics')
    p.add_argument('--dev-per-depth', type=int, default=200)
    p.add_argument('--final-per-depth', type=int, default=300)
    p.add_argument('--dev-seed', type=int, default=2026101901)
    p.add_argument('--final-seed', type=int, default=2026101902)
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--historical', type=Path, action='append', help='additional prior Example/patch-plan file')
    p.add_argument('--exclude-prepared', type=Path, action='append',
                   help='earlier prepared directory: new non-identical splits may share no graph, family, '
                        'prompt, token sequence or ID with any of its splits')
    args = p.parse_args(argv)
    known = [Path(x) for x in HISTORICAL if Path(x).exists()]
    paths = list(dict.fromkeys(known + (args.historical or [])))
    if not args.write:
        print(json.dumps({'action': 'plan only; no tokenizer, model or datasets loaded',
                          'training_depths': [1, 2, 3], 'source': str(args.source), 'out': str(args.out),
                          'dev_per_depth': args.dev_per_depth, 'final_per_depth': args.final_per_depth,
                          'dev_seed': args.dev_seed, 'final_seed': args.final_seed,
                          'historical_files': [str(x) for x in paths],
                          'excluded_preparations': [str(x) for x in args.exclude_prepared or []]}, indent=2))
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    ids = letter_ids(tokenizer)
    source = load_jsonl(args.source)
    if {d: sum(e.d == d for e in source) for d in (1, 2, 3)} != {d: 1000 for d in (1, 2, 3)}:
        raise ValueError('pilot requires exactly 1,000 source questions per trained depth')
    files, audits = prepare_records(source, tokenizer, dev_per_depth=args.dev_per_depth,
                                    final_per_depth=args.final_per_depth, dev_seed=args.dev_seed,
                                    final_seed=args.final_seed, max_length=args.max_length,
                                    historical=historical_examples(paths), include_context=args.context)
    metadata = {'model': MODEL, 'revision': REVISION, 'option_ids': ids,
                'option_order': ['true', 'false'], 'source_sha256': source_digest(),
                'source_data_sha256': sha(args.source.read_bytes()),
                'preparation_script_sha256': sha(Path(__file__).read_bytes()),
                'historical_files': {str(x): sha(x.read_bytes()) for x in paths},
                'settings': {k: v for k, v in vars(args).items()
                             if k not in ('source', 'out', 'historical', 'write', 'exclude_prepared')},
                'audits': audits}
    if args.exclude_prepared:
        metadata['excluded_preparations'] = exclusion_audit(files, args.exclude_prepared)
    # Store sequences as lists consistently across JSON round trips.
    metadata = json.loads(json.dumps(metadata))
    write_prepared(args.out, files, metadata)
    print(f'Prepared and froze {args.out}; weights not loaded. Final test is sealed from training.')


if __name__ == '__main__':
    main()
