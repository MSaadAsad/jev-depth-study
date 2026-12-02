import importlib
import json

import pytest

gate = importlib.import_module('scripts.deduction_gate')


def result(tmp_path, d13, d46, name='r.json'):
    """d13 and d46 are correct counts out of 300 for depths 1-3 and 4-6 (100 questions per depth)."""
    rows = []
    for d in range(1, 7):
        total = d13 if d <= 3 else d46
        for i in range(100):
            rows.append({'id': f'{d}-{i}', 'd': d, 'correct': i < total // 3})
    path = tmp_path / name
    path.write_text(json.dumps({'predictions': rows}))
    return str(path)


@pytest.mark.parametrize('d13, d46, code, decision', [
    (240, 243, 3, 'ceiling'), (240, 240, 0, 'pass'), (120, 150, 0, 'pass'),
    (117, 150, 4, 'broken'), (90, 255, 4, 'broken'), (60, 150, 4, 'broken'),
])
def test_gate_decisions(tmp_path, capsys, d13, d46, code, decision):
    assert gate.main(['b0', result(tmp_path, d13, d46)]) == code
    out = json.loads(capsys.readouterr().out)
    assert out['decision'] == decision
    assert out['d46'] == pytest.approx(d46 / 300)
    assert out['d13'] == pytest.approx(d13 / 300)


def test_trained_gate_thresholds(tmp_path):
    assert gate.main(['trained', result(tmp_path, 290, 276)]) == 5  # exactly 0.92 stops
    assert gate.main(['trained', result(tmp_path, 290, 273)]) == 0
    assert gate.main(['trained', result(tmp_path, 290, 150)]) == 0


@pytest.mark.parametrize('sub', ['b0', 'trained'])
@pytest.mark.parametrize('rows', [[], [{'id': f'{d}-{i}', 'd': d, 'correct': True} for d in (4, 5, 6) for i in range(5)]])
def test_invalid_input_exits_7(tmp_path, capsys, sub, rows):
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps({'predictions': rows}))
    assert gate.main([sub, str(path)]) == 7
    assert 'NaN' not in capsys.readouterr().out
