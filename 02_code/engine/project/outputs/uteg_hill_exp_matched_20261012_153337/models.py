import runtime as r
import numpy as np, joblib, time, math, warnings
from scipy.optimize import minimize, linprog
from scipy.special import expit, softmax, logit
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
if not r.RIDGE_ONLY:
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
FLOOR = 1e-06
r.extract(r.OLD / 'common.py', ['project', 'ci', 'labels', 'fit_cal', 'predict_cal'], globals())
if not r.RIDGE_ONLY:
    r.extract(r.CAP / 'core.py', ['TT', 'digest', 'metrics', 'calibrated'], globals())
    r.extract(r.CLIN / 'core.py', ['weights', 'loss_parts'], globals())
FAMILIES = ['RIDGE', 'PLS', 'KRR', 'SVR', 'MLP', 'TT']
CONFIGS = {**{f'RIDGE-{v}': dict(family='RIDGE', alpha=v) for v in [100, 10, 1]}, **{f'PLS-{v}': dict(family='PLS', components=v) for v in [2, 3]}, **{f'KRR-{v}': dict(family='KRR', alpha=v) for v in [10, 1]}, **{f'SVR-{v}': dict(family='SVR', C=v) for v in [1, 10]}, 'MLP-8': dict(family='MLP'), 'TT-SMALL': dict(family='TT')}
r.extract(r.MAP / 'core.py', ['newnet', 'kernel', 'fit', 'predict', 'choose'], globals())
mapping_fit = fit
ttns = dict(globals())
ttns['CONFIGS'] = {'TT-SMALL': (12, 2, 1, 32)}
r.extract(r.PLAT / 'core.py', ['inputs', 'newnet'], ttns)
r.extract(r.ZERO / 'core.py', ['fit'], ttns)

def fit_source(data, T, V, name, seed, steps=None):
    if r.RIDGE_ONLY and name != 'RIDGE-10':
        raise RuntimeError('This process loads only the ridge model for cross-centre reporting.')
    if name != 'TT-SMALL':
        return mapping_fit(data, T, V, name, seed, steps)
    dd = dict(data)
    dd['P5_F4'] = data['x']
    m = ttns['fit'](dd, T, V, 'P5_F4', seed, steps)
    m.update(family='TT', config=CONFIGS[name])
    return m
