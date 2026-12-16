from pathlib import Path
import hashlib, time
import numpy as np
import joblib
TARGET = {'HZ_to_SA': 'SAHZU', 'HB_to_SA': 'SAHZU', 'HZ+HB_to_SA': 'SAHZU', 'SA_to_HZ': 'Huzhou', 'HB_to_HZ': 'Huzhou', 'SA+HB_to_HZ': 'Huzhou', 'SA_to_HB': 'Hubei', 'HZ_to_HB': 'Hubei', 'SA+HZ_to_HB': 'Hubei'}
ARMS = ['raw', 'affine', 'joint', 'complete']

def project(x):
    y = np.asarray(x, float).copy()
    y[..., :3] = np.maximum(y[..., :3], 0)
    y[..., 3] = np.clip(y[..., 3], 0, 89.999999)
    return y

def fit_cal(p, y, src, arm):
    scale = np.maximum(src['ys'], 1e-06)
    v = (project(p) - src['ym']) / scale
    u = (y - src['ym']) / scale
    vm = v.mean(0)
    um = u.mean(0)
    vc = v - vm
    uc = u - um
    if arm == 'affine':
        M = np.diag([np.linalg.lstsq(vc[:, j, None], uc[:, j], rcond=None)[0][0] for j in range(4)])
    else:
        M = np.linalg.solve(vc.T @ vc + 10 * np.eye(4), vc.T @ uc + 10 * np.eye(4))
    return dict(matrix=M, vbar=vm, ubar=um, mu=src['ym'], scale=scale)

def pred_cal(m, p):
    return project(m['mu'] + m['scale'] * (m['ubar'] + ((project(p) - m['mu']) / m['scale'] - m['vbar']) @ m['matrix']))
