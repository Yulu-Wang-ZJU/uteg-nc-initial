import hashlib
import time
import numpy as np
from .models import weights

def label_weights(y, method, cap):
    y = np.asarray(y, float)
    if y.ndim != 1 or not len(y) or (not np.isfinite(y).all()):
        raise ValueError('Finite training MA required')
    if method == 'class_inverse':
        w = weights(y, cap)
        info = {'formula': 'inverse class count with ratio cap'}
    elif method == 'uniform':
        w = np.ones(len(y))
        info = {'formula': 'uniform'}
    else:
        raise ValueError('No such weight in this analysis')
    state = np.where(y < 50, 0, np.where(y > 70, 2, 1))
    info.update(method=method, cap=cap, mean=float(w.mean()), ratio=float(w.max() / w.min()), effective_sample_size=float(w.sum() ** 2 / (w @ w)), class_counts=[int(np.sum(state == k)) for k in range(3)], class_loss_mass=[float(w[state == k].sum() / w.sum()) for k in range(3)])
    return (w, info)
