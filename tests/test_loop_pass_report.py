import importlib
import json

import pytest

report = importlib.import_module('scripts.loop_pass_report')
evaluate_loop = importlib.import_module('scripts.evaluate_loop')


@pytest.mark.parametrize('k', [1, 5, 6, 7, 9, 13, 16])
def test_evaluate_cli_accepts_any_k_from_1_to_16(k, capsys):
    evaluate_loop.main(['--applications', str(k)])
    assert json.loads(capsys.readouterr().out)['applications'] == k


@pytest.mark.parametrize('k', ['0', '17', '-1'])
def test_evaluate_cli_rejects_k_outside_1_to_16(k):
    with pytest.raises(SystemExit):
        evaluate_loop.main(['--applications', k])


def run(k, checkpoint='ckpt', split='dev', scripts='s', other='o'):
    return {'applications': k, 'split': split, 'checkpoint_sha256': checkpoint, 'data_sha256': 'data',
            'dtype': 'bfloat16', 'device': 'cuda', 'microbatch': 16, 'measure': False,
            'loop': {'region': 'L4', 'applications': 4, 'gated': True, 'independent': False},
            'training_config': {'loop': {'applications': 4}, 'settings': {'seed': 1}},
            'provenance': {'source_sha256': 'src', 'scripts_sha256': {'evaluate_loop.py': scripts, 'train_loop.py': other}}}


def write(tmp_path, k, correct, **kw):
    """correct: dict id -> bool; ids encode depth as 'd{depth}-{i}'."""
    preds = [{'id': i, 'd': int(i[1]), 'correct': c, 'graph_id': 'g' + i} for i, c in correct.items()]
    path = tmp_path / f'K{k}.json'
    path.write_text(json.dumps({'run': run(k, **kw), 'predictions': preds}))
    return str(path)


def test_accuracy_by_depth_and_first_stable_k(tmp_path):
    # q1 correct from K=2 on; q2 flips back at K=4 then stays from K=5; q3 never stable; q4 always correct
    pattern = {'d1-1': [0, 1, 1, 1, 1], 'd1-2': [1, 1, 1, 0, 1], 'd4-3': [1, 1, 1, 1, 0], 'd4-4': [1, 1, 1, 1, 1]}
    paths = [write(tmp_path, k, {i: bool(v[k - 1]) for i, v in pattern.items()}, scripts=f's{k}')
             for k in range(1, 6)]
    out = tmp_path / 'out'
    report.main(paths + ['--out', str(out)])
    result = json.loads((out / 'pass_report.json').read_text())
    assert result['ks'] == [1, 2, 3, 4, 5]
    assert result['accuracy']['1'] == {'1': .5, '2': 1., '3': 1., '4': .5, '5': 1.}
    assert result['accuracy']['4']['5'] == .5
    assert result['first_stable_k']['1'] == {'2': 1, '5': 1}
    assert result['first_stable_k']['4'] == {'1': 1, 'never': 1}
    text = (out / 'REPORT.md').read_text()
    assert 'first K' in text and '—' not in text


def test_rejects_mixed_checkpoints_duplicates_and_final_split(tmp_path):
    a = write(tmp_path, 1, {'d1-1': True})
    b = write(tmp_path, 2, {'d1-1': True}, checkpoint='other')
    with pytest.raises(ValueError, match='checkpoint_sha256'):
        report.main([a, b, '--out', str(tmp_path / 'o')])
    c = write(tmp_path, 2, {'d1-1': True})
    with pytest.raises(ValueError, match='duplicate'):
        report.main([a, c, c, '--out', str(tmp_path / 'o')])
    d = write(tmp_path, 3, {'d1-2': True})
    with pytest.raises(ValueError, match='questions'):
        report.main([a, d, '--out', str(tmp_path / 'o')])
    e = write(tmp_path, 4, {'d1-1': True}, split='final')
    f = write(tmp_path, 5, {'d1-1': True}, split='final')
    with pytest.raises(ValueError, match='dev'):
        report.main([e, f, '--out', str(tmp_path / 'o')])


def test_other_script_hashes_must_match(tmp_path):
    a = write(tmp_path, 1, {'d1-1': True}, scripts='x')
    b = write(tmp_path, 2, {'d1-1': True}, scripts='y')
    report.main([a, b, '--out', str(tmp_path / 'ok')])          # evaluate_loop.py may differ
    c = write(tmp_path, 3, {'d1-1': True}, other='changed')
    with pytest.raises(ValueError, match='provenance'):
        report.main([a, c, '--out', str(tmp_path / 'o')])
