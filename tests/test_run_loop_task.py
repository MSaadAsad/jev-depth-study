"""Static checks on the deduction pod run script. The script is never run here."""
import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'run_loop_task.sh'


def lines():
    return SCRIPT.read_text().splitlines()


def code_lines():
    return [(i, l) for i, l in enumerate(lines()) if not l.lstrip().startswith('#')]


def body(name):
    """Text of a top-level shell function, from its header to the closing brace in column zero."""
    text, out, inside = lines(), [], False
    for l in text:
        if re.match(rf'{name}\(\)', l):
            inside = True
        if inside:
            out.append(l)
            if l.startswith('}') or (len(out) == 1 and l.rstrip().endswith('}')):
                break
    assert out, f'function {name} not found'
    return '\n'.join(out)


def test_script_syntax():
    assert SCRIPT.exists()
    subprocess.run(['bash', '-n', str(SCRIPT)], check=True)


def test_strict_mode_and_fixed_paths():
    text = SCRIPT.read_text()
    assert 'set -euo pipefail' in text
    for needle in ('D_STD=data/loop-deduction', 'D_HARD=data/loop-deduction-hard', 'R=runs/loop-deduction',
                   'PILOT_DATA=data/loop-pilot', 'PILOT_S1=ckpt/S1-seed20261019/checkpoint.pt'):
        assert needle in text
    assert not re.search(r'^\s*tr\(\)', text, re.M)


def test_final_after_training():
    code = code_lines()
    stamp = [i for i, l in code if re.search(r'stamp\s+"?TRAINING_DONE', l)]
    assert len(stamp) == 1
    done = stamp[0]
    final_lines = [i for i, l in code if 'allow-final' in l or re.match(r'\s*ev\s+\S+\s+final\b', l)
                   or '--split final' in l]
    assert final_lines
    assert all(i > done for i in final_lines), 'the sealed split may only be opened after TRAINING_DONE'
    calls = [i for i, l in code if re.match(r'\s*train_arm\s', l)]
    assert calls and max(calls) < done
    # the readouts finish before the stamp too
    readouts = [i for i, l in code if 'loop_readout.py' in l]
    assert readouts and max(readouts) < done


def test_ev_refuses_non_dev_before_training_done():
    ev = body('ev')
    assert 'training_done' in ev and 'exit' in ev
    touch = [i for i, l in code_lines() if re.search(r'touch\s+"?\$R/training_done', l)]
    stamp = [i for i, l in code_lines() if re.search(r'stamp\s+"?TRAINING_DONE', l)]
    assert touch and touch[0] < stamp[0]


def test_guard_present():
    text = SCRIPT.read_text()
    assert '21600' in text and 'TIME_STOP' in text and 'exit 6' in text
    assert re.search(r'^guard\(\)', text, re.M)
    assert re.search(r'^\s*guard\b', body('train_arm'), re.M), 'train_arm must call guard'
    start = [l for _, l in code_lines() if 'start_epoch' in l]
    assert any('-f' in l and 'start_epoch' in l for l in start), 'start_epoch must be written only if absent'
    assert 'start_epoch is removed' in text and '6 h' in text


def test_guard_covers_dev_evals_not_final_evals():
    ev = body('ev')
    guard_lines = [l for l in ev.splitlines() if re.search(r'\bguard\b', l) and not l.lstrip().startswith('#')]
    assert len(guard_lines) == 1 and '"$split" = dev' in guard_lines[0]
    assert ev.index('guard') < ev.index('evaluate_loop.py')


def test_guard_once_before_training_done_and_none_after():
    code = code_lines()
    touch = [i for i, l in code if re.search(r'touch\s+"?\$R/training_done', l)][0]
    guards = [i for i, l in code if re.match(r'\s*guard\s*(#.*)?$', l)]
    assert guards and max(guards) == touch - 1, 'guard must be the line right before touch training_done'
    assert not [i for i, l in code if i > touch and re.search(r'\bguard\b', l)]


def test_guard_runs_before_any_work_in_train_arm():
    b = body('train_arm')
    assert b.index('guard') < b.index('train_loop.py')


def test_readouts_never_block_final():
    code = code_lines()
    calls = [l for _, l in code if re.match(r'\s*readout\s+(deduction|comparison)-', l) or 'READOUT_FAILED' in l]
    for name in ('deduction-B0', 'deduction-S1', 'comparison-B0', 'comparison-S1'):
        text = '\n'.join(l for _, l in code)
        m = re.search(rf'readout {name} .*?\|\| stamp "READOUT_FAILED {name}"', text, re.S)
        assert m, name
    assert 'READOUT_FAILED' in SCRIPT.read_text() and calls
    r = body('readout')
    assert '|| return 1' in r and 'guard' not in r.replace('over_limit', '')
    assert "if os.path.exists(f'{R}/readout/{n}/readout.json')" in SCRIPT.read_text()


def test_manifest_has_gates_field():
    text = SCRIPT.read_text()
    assert "'gates': gates" in text and "gates['b0_dev_hard']" in text and "'s1_dev'" in text
    assert "'b0_dev': f'{R}/eval/B0-dev/evaluation.json'" in text


def test_regions_trained():
    text = SCRIPT.read_text()
    assert re.search(r'train_arm\s+RT4\s+H2\b', text)
    assert re.search(r'train_arm\s+RT4\s+H4\b', text)
    assert '--region $2' in body('train_arm') or '--region "$2"' in body('train_arm')


def test_gate_exit_codes_stop():
    text = SCRIPT.read_text()
    assert 'GATE1_STOP' in text and 'GATE2_STOP' in text
    g = body('run_gate')
    assert 'set +e' in g and 'set -e' in g and 'GATE_RC=$?' in g
    # every case on a gate code has a catch-all branch that stops (three cases: gate 1, its harder retry, gate 2)
    assert text.count('case $GATE_RC in') == 3 and text.count('esac') == 3
    stops = re.findall(r'^\s*\*\) stamp "(GATE[12]_STOP) \$GATE_RC[^"]*"; exit ([1-9]) ;;', text, re.M)
    assert sorted(stops) == [('GATE1_STOP', '3'), ('GATE1_STOP', '3'), ('GATE2_STOP', '5')]
    for code in ('3 gate 1', '5 gate 2', '6 wall-clock', '1 a crash'):
        assert code in text.split('set -euo')[0]
    # only the documented proceed and switch codes are named; 0 proceeds, 3 switches (gate 1 only)
    named = re.findall(r'^\s*([0-9]+)\) ', text, re.M)
    assert sorted(named) == ['0', '0', '0', '3']
    assert 'GATE_RC' in body('run_gate') and 'exit' not in body('run_gate')
    # gate 2 runs before the region and extra-seed training
    gate2 = text.index('GATE2_STOP')
    assert gate2 < text.index('train_arm RT4 H2') and gate2 < text.index('20261020')


def test_gate2_before_any_rt4_or_ug4_training():
    text = SCRIPT.read_text()
    gate2 = text.index('GATE2_STOP')
    assert text.index('select_arm_lr S1') < gate2
    assert gate2 < text.index('select_arm_lr RT4') < text.index('select_arm_lr UG4')
    # the only train_arm call with a variable arm lives in select_arm_lr, which is invoked for RT4 after gate 2
    first_rt4 = min(m.start() for m in re.finditer(r'train_arm\s+(RT4|\$arm)\b', text)
                    if m.start() > text.index('select_arm_lr S1\n'))
    assert gate2 < first_rt4
    assert text.index('select_arm_lr S1\n') < gate2
    assert not re.search(r'for arm in S1 RT4 UG4; do\s+select', text)


def test_gate_inputs_and_switch():
    text = SCRIPT.read_text()
    assert 'B0-dev-hard' in text and 'data_choice.txt' in text
    assert re.search(r'run_gate b0 .*B0-dev/evaluation\.json', text)
    assert re.search(r'run_gate trained .*S1-L4-lr\$\{LR\[S1\]\}-seed20261019/after\.json', text)


def test_manifest_and_readouts():
    text = SCRIPT.read_text()
    for needle in ('deduction-B0', 'deduction-S1', 'comparison-B0', 'comparison-S1', "'task': 'deduction'",
                   "'model': 'jevk5'", 'loop_task_report.py', 'TASK_DONE', 'task_manifest.json',
                   '--microbatch 16 --dtype bfloat16'):
        assert needle in text, needle
    assert text.rstrip().splitlines()[-1].startswith('stamp "TASK_DONE')
