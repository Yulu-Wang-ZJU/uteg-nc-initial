import numpy as np
import joblib
from scipy.optimize import minimize
from . import core as c
from code_submit.paper_hospital_replay import target_only as target_fit
from code_submit.paper_hospital_replay import reporting_controls as rc
fr = target_fit.fr

def fields(rows, b, p, train, h):
    x = c.feature(train, rows, h, 'four')[rows].copy()
    x[:, 1] = b
    med = np.zeros((len(rows), 4))
    med[:, 2] = p
    return (x, med, fr.ma_features(x, med, np.zeros(4), np.ones(4)))
