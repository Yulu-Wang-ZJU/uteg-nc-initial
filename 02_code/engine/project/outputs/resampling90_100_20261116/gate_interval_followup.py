import aux_followup as a
import run as r
import fn_candidates as f
import numpy as np
O = a.O / 'threshold_interval'

def midpoint(score, threshold):
    if threshold is None:
        return (None, None)
    higher = np.unique(score[np.isfinite(score) & (score > threshold)])
    if not len(higher):
        return (threshold, None)
    upper = float(higher[0])
    middle = threshold + (upper - threshold) / 2
    if middle >= upper:
        middle = threshold
    np.testing.assert_array_equal(np.isfinite(score) & (score <= threshold), np.isfinite(score) & (score <= middle))
    return (float(middle), upper)
