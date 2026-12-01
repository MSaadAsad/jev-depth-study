import importlib
import json

import pytest

from test_loop_long_report import write

final = importlib.import_module('scripts.loop_long_final')


def build(tmp_path, **over):
    seeds = {}
    for seed in (20261019, 20261020):
        seeds[str(seed)] = {'S1': write(tmp_path, 'S1', 1, seed, split='final-long', row_split='final'),
                            'RT8': write(tmp_path, 'RT4', 8, seed, split='final-long', row_split='final', **over)}
    manifest = tmp_path / 'm.json'
    manifest.write_text(json.dumps({'seeds': seeds}))
    return str(manifest)


def test_long_final_claims(tmp_path):
    final.main([build(tmp_path), '--out', str(tmp_path / 'out'), '--bootstrap', '50'])
    out = json.loads((tmp_path / 'out/long_final.json').read_text())
    assert out['level'] == pytest.approx(.975)
    l1, l2 = out['claims'].values()
    assert l1['estimate'] == pytest.approx(.30)   # RT K=8 90 vs S1 60 on depths <= 6
    assert l2['estimate'] == pytest.approx(.25)   # RT K=8 75 vs S1 50 on depths >= 7
    assert '—' not in (tmp_path / 'out/REPORT.md').read_text()


def test_long_final_rejects_dev_split(tmp_path):
    seeds = {'20261019': {'S1': write(tmp_path, 'S1', 1, 20261019), 'RT8': write(tmp_path, 'RT4', 8, 20261019)}}
    manifest = tmp_path / 'm.json'
    manifest.write_text(json.dumps({'seeds': seeds}))
    with pytest.raises(ValueError, match='expected split final-long'):
        final.main([str(manifest), '--out', str(tmp_path / 'o'), '--bootstrap', '5'])
