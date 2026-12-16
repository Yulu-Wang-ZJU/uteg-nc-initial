import run as r
import fn_candidates as f
import support_followup as s
import time
import numpy as np
from compact_results import install
install(r)
O = r.OUT / 'aux_followup'
CONFIGS = [('B', [], 0.0), ('B_t0', [0], 0.25), ('B_k', [2], 0.25), ('B_mu', [3], 0.25), ('B_all_weak', [0, 2, 3], 0.25), ('B_all_equal', [0, 2, 3], 1.0)]
NAMES = [x[0] for x in CONFIGS]
ARMS = ['HZ_to_SA', 'HZ+HB_to_SA']
RULES = ['HGB', 'Logistic', 'Boundary']
MODE = 'B'
LOCAL_COSTS = {}

def prediction(direction, h, train, query, representation='B', loss='inward4', prior_override=None):
    s.MODE = 'anchored_tails'
    anchored, audit, xb = s.prediction(direction, h, train, query, representation, loss, prior_override)
    if MODE == 'B':
        return (anchored, audit, xb)
    assert representation == 'B' and loss == 'inward4' and (prior_override is None)
    d, *_ = r.c.context()
    a = np.asarray(train, int)
    b = np.asarray(query, int)
    assert not set(d['groups'][a]) & set(d['groups'][b])
    _, aux, weight = CONFIGS[NAMES.index(MODE)]
    x = r.c.feature(a, b, h, 'four')
    z, q, extra = kernel_design(x, a, b, aux, weight)
    y = d['medical'][a, 2]
    w = r.c.selected.models.weights(y, 0, 'inward4')
    src = r.c.source_model(direction, h, 'B', 'inward4')
    base = (r.c.source_predict(src, xb[a]) - 60) / 10
    bq = (r.c.source_predict(src, xb[b]) - 60) / 10
    previous_cost = r.c.selected.COST
    try:
        r.c.selected.COST = LOCAL_COSTS.get(MODE, 4.0)
        coef, info = r.c.selected.solve_offset(z, (y - 60) / 10, w, base)
    finally:
        r.c.selected.COST = previous_cost
    p = np.maximum(60 + 10 * (bq + q @ coef), 0.0)
    below = xb[b, 0] < xb[a, 0].min()
    above = xb[b, 0] > xb[a, 0].max()
    p[below] = np.minimum(p[below], anchored[below])
    p[above] = np.maximum(p[above], anchored[above])
    assert np.isfinite(p).all()
    audit = dict(mode=MODE, **extra, solver=info, training_rows=a, coefficient_sha256=r.c.selected.ahash(coef), tail_safeguard='B-only anchored prediction bounds outside current training B range')
    return (p, audit, xb)

def configure(name):
    global MODE
    MODE = name
    f.configure('residual', 4)
    r.c.predict = prediction
