import experiment as e
import aggregate as ag
import numpy as np
from sklearn.isotonic import IsotonicRegression

def calibrated(z, query, d):
    score = z['dev_score_HGB']
    error = e.r.state(z['dev_prediction']) != e.r.state(d['medical'][z['dev_rows'], 2])
    fit = np.isfinite(score)
    xs = score[fit]
    ys = error[fit].astype(float)
    if len(np.unique(xs)) == 1:
        risk = np.full(len(query), ys.mean())
    else:
        risk = IsotonicRegression(increasing=True, out_of_bounds='clip', y_min=0, y_max=1).fit(xs, ys).predict(query)
    return risk + 1e-06 * np.searchsorted(np.sort(xs), query, side='right') / len(xs)

def matched(counts, target):
    accuracy = counts[:, 1] / counts[:, 0]
    good = np.flatnonzero(accuracy + 1e-12 >= target)
    if not len(good):
        return (None, 'unattainable')
    i = int(good[-1])
    if abs(accuracy[i] - target) < 1e-12:
        return (counts[i].copy(), 'exact_integer_count')
    if i == len(counts) - 1:
        return (None, 'full_rate_above_target_no_exact_match')
    diff = counts[i + 1] - counts[i]
    fraction = (target * counts[i, 0] - counts[i, 1]) / (diff[1] - target * diff[0])
    assert -1e-10 <= fraction <= 1 + 1e-10
    value = counts[i] + fraction * diff
    assert abs(value[1] / value[0] - target) < 1e-12
    return (value, 'interpolated_counts')

def metric(c, n):
    if c is None:
        return dict(reporting_rate=None, accuracy=None, FNR=None, FPR=None)
    reported, correct, fn, ab, fp, normal = c
    return dict(reported=float(reported), correct=float(correct), FN=float(fn), abnormal_released=float(ab), FP=float(fp), normal_released=float(normal), reporting_rate=float(reported / n), accuracy=float(correct / reported), FNR=float(fn / ab) if ab else None, FPR=float(fp / normal) if normal else None)
