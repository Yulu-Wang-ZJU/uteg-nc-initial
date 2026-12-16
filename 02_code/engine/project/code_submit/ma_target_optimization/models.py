import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .metrics import states

def weights(y, cap):
    labels = states(y)
    if cap == 1:
        return np.ones(len(labels))
    counts = np.bincount(labels, minlength=3)
    w = 1 / np.maximum(counts[labels], 1)
    w = np.maximum(w, w.max() / cap)
    return w / w.mean()
