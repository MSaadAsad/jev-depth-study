"""Prepare the deduction-task datasets only with --write; defaults to a preparation plan."""
import argparse
import json
from pathlib import Path

from jevprobe.data import deduction as D
from jevprobe.evaluate import source_digest
from jevprobe.loop_data import sha
from jevprobe.readout import letter_ids
try:
    from scripts.prepare_loop_data import MODEL, REVISION, write_prepared
except ModuleNotFoundError:  # run as a plain script
    from prepare_loop_data import MODEL, REVISION, write_prepared


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=False, default=Path('data/loop-deduction'))
    p.add_argument('--hard', action='store_true', help='chain length 16 with 4 distractor property rules')
    p.add_argument('--write', action='store_true')
    args = p.parse_args(argv)
    settings = {'chain_len': D.HARD_CHAIN_LEN if args.hard else D.CHAIN_LEN,
                'distractors': D.HARD_DISTRACTORS if args.hard else 0,
                'sizes': D.PREP_SIZES, 'seeds': D.PREP_SEEDS[args.hard]}
    if not args.write:
        print(json.dumps({'action': 'plan only; no tokenizer, model or datasets loaded', 'hard': args.hard,
                          'out': str(args.out), 'model': MODEL, 'revision': REVISION, **settings}, indent=2))
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    ids = letter_ids(tokenizer)
    files, audits = D.prepare(tokenizer, hard=args.hard)
    metadata = {'model': MODEL, 'revision': REVISION, 'option_ids': ids, 'option_order': ['true', 'false'],
                'task': 'deduction', 'hard': args.hard, 'source_sha256': source_digest(),
                'preparation_script_sha256': sha(Path(__file__).read_bytes()),
                'settings': settings, 'audits': audits}
    metadata = json.loads(json.dumps(metadata))
    write_prepared(args.out, files, metadata)
    print(f'Prepared and froze {args.out}; weights not loaded. Final test is sealed from training.')


if __name__ == '__main__':
    main()
