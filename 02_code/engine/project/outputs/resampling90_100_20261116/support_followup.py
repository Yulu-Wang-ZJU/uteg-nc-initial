import run as r
import fn_candidates as f
import time
import numpy as np
O = r.OUT / 'support_followup'
ARMS = ['HZ_to_SA', 'HZ+HB_to_SA']
original_predict = r.c.predict
MODE = 'baseline'

def prediction(direction, h, train, query, representation='B', loss='inward4', prior_override=None):
    if MODE == 'baseline':
        return original_predict(direction, h, train, query, representation, loss, prior_override)
    assert representation == 'B' and loss == 'inward4' and (prior_override is None)
    d, *_ = r.c.context()
    train = np.asarray(train, int)
    query = np.asarray(query, int)
    x = r.c.feature(train, query, h, representation)
    shadow = dict(d, y=np.full_like(d['y'], np.nan))
    shadow['y'][train] = d['y'][train]
    z, q, y, _, audit = r.c.selected.models.design(shadow, [x], train, query, 'target_only')
    w = r.c.selected.models.weights(y, 0, loss)
    src = r.c.source_model(direction, h, representation, loss)
    lo = x[train, 0].min()
    hi = x[train, 0].max()
    clipped = x.copy()
    clipped[query, 0] = np.clip(x[query, 0], lo, hi)
    zc, qc, _, _, _ = r.c.selected.models.design(shadow, [clipped], train, query, 'target_only')
    np.testing.assert_allclose(z, zc, atol=1e-12, rtol=0)
    base = (r.c.source_predict(src, x[train]) - 60) / 10 if src is not None else np.zeros(len(train))
    bq = (r.c.source_predict(src, x[query]) - 60) / 10 if src is not None else np.zeros(len(query))
    bc = (r.c.source_predict(src, clipped[query]) - 60) / 10 if src is not None else np.zeros(len(query))
    coef, info = r.c.selected.solve_offset(z, (y - 60) / 10, w, base)
    raw = 60 + 10 * (bq + q @ coef)
    if MODE == 'residual_clamp':
        p = 60 + 10 * (bq + qc @ coef)
    else:
        endpoint = 60 + 10 * (bc + qc @ coef)
        p = raw.copy()
        below = x[query, 0] < lo
        above = x[query, 0] > hi
        p[below] = np.minimum(p[below], endpoint[below])
        p[above] = np.maximum(p[above], endpoint[above])
    p = np.maximum(p, 0.0)
    assert np.isfinite(p).all()
    audit.update(mode=MODE, training_feature_range=[float(lo), float(hi)], solver=info, coefficient_sha256=r.c.selected.ahash(coef))
    return (p, audit, x)
