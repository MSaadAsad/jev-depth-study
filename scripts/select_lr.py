"""Choose one arm's learning rate from two completed training runs (same arm and seed, different LRs).

Pre-registered rule, as in the original pilot selection (loop_analysis.select_rates): the lower macro
development NLL over depths 1 to 3 of the training after.json; ties go to the lower LR. Depths 4 to 6 are
never used. Prints the selected LR (or a JSON record with --json).
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from jevprobe.loop_training import metrics

try:  # run as a script: the sibling module is on sys.path
    from loop_control_report import load_entry
except ImportError:  # imported as scripts.select_lr
    from scripts.loop_control_report import load_entry

RULE = 'lowest macro development NLL at depths 1..3; ties use lower LR'


def trained_nll(predictions):
    """The pilot selection score (select_rates): metrics over depths 1..3 only, macro NLL."""
    m = metrics([r for r in predictions if r['d'] in (1, 2, 3)])
    if any(str(d) not in m for d in (1, 2, 3)):
        raise ValueError('trained-depth development cells are missing')
    return m['trained']['nll']


def fixed_part(config):
    """Everything that must agree between the two runs: all but the LR and the script/library record."""
    fixed = deepcopy(config)
    fixed['settings'].pop('learning_rate')
    provenance = fixed.pop('provenance')
    fixed['provenance'] = {k: provenance.get(k) for k in
                           ('base_model', 'revision', 'dataset_manifest_sha256', 'source_sha256')}
    return fixed


def choose(entries):
    if len(entries) != 2:
        raise ValueError('compare exactly two runs')
    configs = [e['config'] for e in entries]
    seeds = {c['settings']['seed'] for c in configs}
    if len(seeds) != 1:
        raise ValueError(f'training seeds differ: {sorted(seeds)}')
    rates = [c['settings']['learning_rate'] for c in configs]
    if rates[0] == rates[1]:
        raise ValueError('the two runs must use different learning rates')
    if fixed_part(configs[0]) != fixed_part(configs[1]):
        raise ValueError('the two runs differ in arm configuration, data, plan or source beyond the LR')
    for entry in entries:
        if any(r['split'] != 'dev' for r in entry['predictions']):
            raise ValueError('learning-rate selection may only use development records')
    scores = {lr: trained_nll(e['predictions']) for lr, e in zip(rates, entries)}
    if {r['id'] for r in entries[0]['predictions']} != {r['id'] for r in entries[1]['predictions']}:
        raise ValueError('the two runs were scored on different development questions')
    selected = min(scores, key=lambda lr: (scores[lr], lr))
    return {'selected_lr': selected, 'selection_rule': RULE, 'seed': seeds.pop(),
            'trained_depth_nll': {f'{lr:g}': scores[lr] for lr in sorted(scores)},
            'loop': configs[0]['loop'], 'gate_learning_rate': configs[0]['settings'].get('gate_learning_rate')}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('after', type=Path, nargs=2, help='two training after.json files (checkpoint.pt alongside)')
    p.add_argument('--json', action='store_true', help='print the full selection record instead of the LR')
    args = p.parse_args(argv)
    entries = []
    for path in args.after:
        if path.name != 'after.json':
            raise ValueError(f'{path}: expected a training after.json')
        entry = load_entry(path)
        if entry['run'] is not None:
            raise ValueError(f'{path}: expected a training after.json, not an evaluation')
        entries.append(entry)
    result = choose(entries)
    print(json.dumps(result) if args.json else f"{result['selected_lr']:g}")


if __name__ == '__main__':
    main()
