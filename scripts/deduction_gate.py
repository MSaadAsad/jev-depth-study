"""Pilot gates for the deduction task, run on the pod between stages.

  deduction_gate.py b0 PATH       B0 (untrained) dev evaluation. Prints {d13, d46, decision}.
                                  Exit 0 pass, 3 ceiling (depths 4 to 6 above 0.80), 4 broken (depths 1 to 3 below 0.40;
                                  broken wins when both hold).
  deduction_gate.py trained PATH  Selected S1 dev result (evaluation.json or training after.json).
                                  Exit 5 when depths 4 to 6 reach 0.92 or more (trained ceiling), else 0.
Both exit 7 on invalid input (a depth from 1 to 6 has no rows, or an accuracy is not finite).

Accuracies are pooled over depths, using the same accuracy function as the reports.
"""
import argparse
import json
import math
import sys
from pathlib import Path

try:  # run as a script: the sibling module is on sys.path
    from loop_control_report import accuracy
except ImportError:  # imported as scripts.deduction_gate
    from scripts.loop_control_report import accuracy

CEILING, BROKEN, TRAINED_CEILING = .80, .40, .92
EXIT = {'pass': 0, 'ceiling': 3, 'broken': 4}


INVALID = 7


def pooled(path):
    rows = json.loads(Path(path).read_text())['predictions']
    missing = sorted(set(range(1, 7)) - {r['d'] for r in rows})
    if missing:
        raise ValueError(f'no rows at depths {", ".join(map(str, missing))}')
    d13, d46 = accuracy(rows, (1, 2, 3)), accuracy(rows, (4, 5, 6))
    if not (math.isfinite(d13) and math.isfinite(d46)):
        raise ValueError('accuracy is not finite')
    return d13, d46


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gate', choices=['b0', 'trained'])
    p.add_argument('path', type=Path)
    args = p.parse_args(argv)
    try:
        d13, d46 = pooled(args.path)
    except (ValueError, KeyError, TypeError) as err:
        print(f'invalid input: {err}', file=sys.stderr)
        return INVALID
    if args.gate == 'b0':
        decision = 'broken' if d13 < BROKEN else 'ceiling' if d46 > CEILING else 'pass'
        print(json.dumps({'d13': d13, 'd46': d46, 'decision': decision}))
        return EXIT[decision]
    decision = 'stop' if d46 >= TRAINED_CEILING else 'pass'
    print(json.dumps({'d13': d13, 'd46': d46, 'decision': decision}))
    return 5 if decision == 'stop' else 0


if __name__ == '__main__':
    sys.exit(main())
