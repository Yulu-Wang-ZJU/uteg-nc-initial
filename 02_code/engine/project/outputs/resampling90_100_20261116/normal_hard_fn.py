from pathlib import Path as _RepeatPath
_repeat_root = _RepeatPath(__file__).resolve().parents[3]
import time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import run as r
import aux_followup as a
import fn_candidates as f
from gate_interval_followup import midpoint
O = Path(str(_repeat_root / 'experiments' / 'uteg_normal_hard_fn_20261116/required_normal_check'))

def extended_metrics(pred, truth, action, *, single_checkpoint=True):
    """Cumulative reports from different times have no common pre-gate denominator."""
    v = r.metrics(pred, truth, action)
    pc = r.state(pred)
    tc = r.state(truth)
    for k, name in enumerate(['low', 'normal', 'high']):
        denom = int(np.sum(pc == k)) if single_checkpoint else None
        n = int(np.sum(action & (pc == k)))
        v['predicted_' + name + '_before_gate'] = denom
        v['reported_as_' + name] = n
        v['predicted_' + name + '_retention'] = n / denom if denom else None
        v['true_' + name + '_released'] = int(np.sum(action & (tc == k)))
        v['true_' + name + '_withheld'] = int(np.sum(~action & (tc == k)))
    v['FN_low'] = int(np.sum(action & (pc == 1) & (tc == 0)))
    v['FN_high'] = int(np.sum(action & (pc == 1) & (tc == 2)))
    v['withheld'] = int(np.sum(~action))
    v['no_normal_reports'] = v['reported_as_normal'] == 0
    v['success'] = bool(f.passed(v) and (not v['no_normal_reports']))
    return v

def risk_fit(x, y, groups, train, query, cols):
    train = np.asarray(train, int)
    query = np.asarray(query, int)
    assert not set(groups[train]) & set(groups[query])
    sc = StandardScaler().fit(x[train][:, cols])
    xt = sc.transform(x[train][:, cols])
    xq = sc.transform(x[query][:, cols])
    scores = []
    audit = dict(train=train, query=query, columns=cols, mean=sc.mean_, scale=sc.scale_, heads=[])
    for cls in [0, 2]:
        target = (r.state(y[train]) == cls).astype(int)
        count = int(target.sum())
        if count in [0, len(train)]:
            score = np.full(len(query), 1.0)
            info = dict(class_index=cls, positive_count=count, status='unestimable_conservative_score_one')
        else:
            model = LogisticRegression(C=0.1, class_weight='balanced', solver='lbfgs', max_iter=1000, tol=1e-09)
            model.fit(xt, target)
            score = model.predict_proba(xq)[:, 1]
            info = dict(class_index=cls, positive_count=count, status='fit', coef=model.coef_, intercept=model.intercept_, iterations=model.n_iter_)
            assert int(model.n_iter_[0]) < 1000
        scores.append(score)
        audit['heads'].append(info)
    return (np.stack(scores, axis=1), audit)

def mid_grid(v):
    values = np.unique(v)
    return np.array([midpoint(v, float(t))[0] for t in values])
