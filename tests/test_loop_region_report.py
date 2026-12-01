import importlib
import json

import pytest
import torch

from test_loop_training import effect_rows

report = importlib.import_module('scripts.loop_region_report')

KEYS = {'L4K4': ('L4', 4), 'L4K8': ('L4', 8), 'X4K4': ('X4', 4), 'X4K8': ('X4', 8)}


def build(tmp_path, tag, *, plan='plan', l4_source='old-tree', x4_k8_checkpoint=None, region_x4='X4',
          seeds=('20261019',), apps=4, split='dev', l4_k8_checkpoint=None):
    manifest = {}
    for seed in seeds:
        paths = {}
        for key, (region, k) in KEYS.items():
            region_cfg = region_x4 if key.startswith('X4') else region
            config = {'plan_hash': plan if key != 'X4K4' or plan == 'plan' else 'other', 'dev_hash': 'dev',
                      'settings': {'seed': int(seed), 'learning_rate': 3e-4, 'gate_learning_rate': 1e-2},
                      'provenance': {'source_sha256': l4_source if region == 'L4' else 'new-tree'},
                      'loop': {'region': region_cfg, 'applications': apps, 'gated': True,
                               'independent': False, 'rank': 16, 'alpha': 32}}
            preds = effect_rows(6 if region == 'X4' else 4)
            for r in preds:
                r['split'] = split
            folder = tmp_path / f'{tag}-{seed}-{region}'
            folder.mkdir(exist_ok=True)
            if k == 4:  # training after.json, K from the checkpoint config
                torch.save({'schema': 1, 'kind': 'jevprobe-loop-training', 'step': 10, 'total_updates': 10,
                            'config': config}, folder / 'checkpoint.pt')
                (folder / 'after.json').write_text(json.dumps({'predictions': preds}))
                paths[key] = str(folder / 'after.json')
            else:
                sha = __import__('hashlib').sha256((folder / 'checkpoint.pt').read_bytes()).hexdigest()
                if key == 'X4K8' and x4_k8_checkpoint:
                    sha = x4_k8_checkpoint
                if key == 'L4K8' and l4_k8_checkpoint:
                    sha = l4_k8_checkpoint
                run = {'applications': 8, 'split': 'dev', 'microbatch': 16, 'dtype': 'bfloat16',
                       'data_sha256': 'data', 'checkpoint_sha256': sha, 'training_config': config}
                path = folder / 'evaluation-k8.json'
                path.write_text(json.dumps({'predictions': preds, 'run': run}))
                paths[key] = str(path)
        manifest[seed] = paths
    path = tmp_path / f'{tag}.json'
    path.write_text(json.dumps({'seeds': manifest}))
    return str(path)


def run(tmp_path, tag, **kw):
    report.main([build(tmp_path, tag, **kw), '--out', str(tmp_path / tag), '--bootstrap', '20'])


def test_report_pools_and_labels_secondary(tmp_path):
    run(tmp_path, 'ok', seeds=('20261019', '20261020', '20261021'))
    out = json.loads((tmp_path / 'ok/region_comparison.json').read_text())
    assert list(out['comparisons']) == ['RT4-X4 K=4 minus RT4-L4 K=4', 'RT4-X4 K=8 minus RT4-L4 K=8']
    c = out['comparisons']['RT4-X4 K=4 minus RT4-L4 K=4']
    assert c['4-6']['estimate'] == pytest.approx(.2) and len(c['4-6']['per_seed']) == 3
    assert c['4-6']['verdict'] and 'verdict' not in c['1-3']
    assert out['seeds'] == [20261019, 20261020, 20261021]
    text = (tmp_path / 'ok/REPORT.md').read_text()
    assert 'secondary' in text.lower() and 'RT4-X4 K=8 minus RT4-L4 K=8' in text and '—' not in text
    assert out['source_sha256']['L4'] == ['old-tree'] and out['source_sha256']['X4'] == ['new-tree']


def test_report_guards(tmp_path):
    with pytest.raises(ValueError, match='plan_hash'):
        run(tmp_path, 'a', plan='x')
    with pytest.raises(ValueError, match='region'):
        run(tmp_path, 'b', region_x4='L4')
    with pytest.raises(ValueError, match='same checkpoint'):
        run(tmp_path, 'c', x4_k8_checkpoint='other')
    with pytest.raises(ValueError, match='same checkpoint'):
        run(tmp_path, 'd', l4_k8_checkpoint='other')
    with pytest.raises(ValueError, match='trained applications'):
        run(tmp_path, 'e', apps=2)
    with pytest.raises(ValueError, match='dev'):
        run(tmp_path, 'f', split='final')
    bad = json.loads(open(build(tmp_path, 'g')).read())
    del bad['seeds']['20261019']['X4K8']
    (tmp_path / 'g2.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='manifest needs'):
        report.main([str(tmp_path / 'g2.json'), '--out', str(tmp_path / 'g2')])
