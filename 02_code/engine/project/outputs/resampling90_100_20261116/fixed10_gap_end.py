import copy
import numpy as np
import fixed10_gate_balance as b
import normal_hard_fn as n
import aux_followup as a
import run as r
O = b.O / 'normal_gap_end'

def edge(values, threshold, cap=None):
    higher = np.unique(values[np.isfinite(values) & (values > threshold)])
    new = threshold if not len(higher) else float(np.nextafter(higher[0], -np.inf))
    if cap is not None:
        new = min(new, cap)
    assert new >= threshold
    np.testing.assert_array_equal(values <= new, values <= threshold)
    return (new, dict(before=threshold, after=new, next_excluded=float(higher[0]) if len(higher) else None, cap=cap))
