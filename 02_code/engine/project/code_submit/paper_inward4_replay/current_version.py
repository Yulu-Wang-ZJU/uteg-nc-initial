from pathlib import Path
import numpy as np
from . import core as c
ROOT = c.WS / 'outputs/current_ma_20261103'
POINTER = c.WS / 'outputs/ACTIVE_EXPERIMENT_DATASET.json'

def activate():
    pointer = c.read(POINTER)
    path = Path(pointer['dataset_path'])
    assert path.resolve() == (ROOT / 'data/DATA15_CURRENT.npz').resolve()
    assert c.sha(path) == pointer['sha256']
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    d['y'] = d['medical']
    with np.load(ROOT / 'data/CURRENT_UTEG_CURVES.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], d['ids'])
        prefix = {int(h): z['prefix_parameters'][i].copy() for i, h in enumerate(z['horizons'])}
        qc = {int(h): z['qc'][i] & d['input_qc'] for i, h in enumerate(z['horizons'])}
    prefix[900] = d['x'].copy()
    qc[900] = d['input_qc'].astype(bool)
    folds = c.read(ROOT / 'data/FROZEN_SPLITS.json')
    local = np.sort(np.r_[folds[0]['A'], folds[0]['B']])
    plan = c.read(ROOT / 'data/SOURCE_PLAN.json')
    role = c.read(ROOT / 'data/ROLE_FREEZE.json')
    c._CONTEXT = (d, prefix, np.full(len(d['x']), np.nan), plan, role, folds, local)

    def features(train, query, h, representation='B'):
        return prefix[h][:, {'B': [1], 'three': [0, 1, 2], 'four': [0, 1, 2, 3]}[representation]].copy()

    def source_feature(direction, h, representation='B'):
        return features([], [], h, representation)

    def source_rows(direction, h):
        rows = np.asarray(plan['source_rows'].get(direction, []), int)
        return rows[qc[h][rows]]
    c.feature = features
    c.source_feature = source_feature
    c.source_rows = source_rows
    c.qc_at = lambda h: qc[h]
    c.RECONSTRUCTED = True
    c.OUT = ROOT
    c._SOURCE.clear()
    return c._CONTEXT
