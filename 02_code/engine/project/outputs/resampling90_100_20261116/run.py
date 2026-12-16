from pathlib import Path
import os, sys, hashlib, time, warnings
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import r2_score
from code_submit.paper_inward4_replay import core as c, current_version as current, current_suite as suite, mapping, gates
from code_submit.paper_hospital_replay.adaptation_controls import fit_cal, pred_cal

def safe(x):
    if isinstance(x, dict):
        return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return safe(x.tolist())
    if isinstance(x, np.generic):
        return safe(x.item())
    if isinstance(x, float) and (not np.isfinite(x)):
        return None
    return x

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def state(y):
    return np.where(y < 50, 0, np.where(y > 70, 2, 1))

def quota(ix, d):
    ct = np.bincount(state(d['medical'][ix, 2]), minlength=3)
    n = int(np.floor(0.9 * len(ix) + 0.5))
    v = ct * n / len(ix)
    q = np.floor(v).astype(int)
    order = sorted(range(3), key=lambda k: (-(v[k] - q[k]), k))
    for k in order[:n - q.sum()]:
        q[k] += 1
    return q

def sample(ix, d, rng):
    ix = np.asarray(ix, int)
    q = quota(ix, d)
    g = d['groups'][ix]
    ys = state(d['medical'][:, 2])
    units = [ix[g == a] for a in np.unique(g)]
    multi = [a for a in units if len(a) > 1]
    singles = [np.array([a[0] for a in units if len(a) == 1 and ys[a[0]] == k], int) for k in range(3)]
    for attempt in range(10000):
        chosen = [a for a in multi if rng.random() < 0.9]
        used = np.concatenate(chosen) if chosen else np.array([], int)
        rem = q - np.bincount(ys[used], minlength=3)
        if any((rem[k] < 0 or rem[k] > len(singles[k]) for k in range(3))):
            continue
        selected = np.sort(np.r_[used, *[rng.choice(singles[k], int(rem[k]), replace=False) for k in range(3)]])
        assert len(selected) == len(set(selected)) and np.array_equal(np.bincount(ys[selected], minlength=3), q)
        assert not set(d['groups'][selected]) & set(d['groups'][np.setdiff1d(ix, selected)])
        return selected
    raise RuntimeError('No feasible grouped draw for quotas ' + str(q))

def folds(ix, d, seed):
    ix = np.asarray(ix, int)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The least populated class')
        f = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
        result = [dict(T=ix[a], V=ix[b]) for a, b in f.split(ix, state(d['medical'][ix, 2]), d['groups'][ix])]
    for f in result:
        assert not set(d['groups'][f['T']]) & set(d['groups'][f['V']])
    return result

def metrics(p, y, act):
    p = np.asarray(p)
    y = np.asarray(y)
    a = np.asarray(act, bool)
    t = state(y)
    q = state(p)
    ab = a & (t != 1)
    norm = a & (t == 1)
    ok = a & (t == q)
    div = lambda n, de: float(n / de) if de else None
    fn = int(np.sum(ab & (q == 1)))
    fp = int(np.sum(norm & (q != 1)))
    v = dict(n=len(y), reported=int(a.sum()), correct=int(ok.sum()), incorrect=int((a & ~ok).sum()), accuracy=div(ok.sum(), a.sum()), reporting_rate=div(a.sum(), len(y)), FNR=div(fn, ab.sum()), FPR=div(fp, norm.sum()), FN=fn, FP=fp, abnormal_released=int(ab.sum()), normal_released=int(norm.sum()), MAE=float(abs(p[a] - y[a]).mean()) if a.any() else None, RMSE=float(np.sqrt(np.mean((p[a] - y[a]) ** 2))) if a.any() else None, R2=float(r2_score(y[a], p[a])) if a.sum() > 1 and np.ptp(y[a]) else None)
    for k, name in enumerate(['low', 'normal', 'high']):
        m = a & (t == k)
        v[name + '_recall'] = div(np.sum(m & (q == k)), m.sum())
        v[name + '_correct'] = int(np.sum(m & (q == k)))
        v[name + '_MAE'] = float(abs(p[m] - y[m]).mean()) if m.any() else None
        v[name + '_total'] = int((t == k).sum())
        v[name + '_retained_correct_rate'] = div(np.sum(m & (q == k)), (t == k).sum())
    v['confusion'] = [[int(np.sum(a & (t == i) & (q == j))) for j in range(3)] for i in range(3)]
    return v

def four_metrics(p, y):
    return {name + '_MAE': float(np.mean(abs(p[:, j] - y[:, j]))) for j, name in enumerate(['R', 'K', 'MA', 'angle'])}
