import hashlib
import time
import numpy as np

def loss_terms(prediction, reference, target, kind, cost):
    """Return per-row loss, d/d(prediction), and half the curvature.

    All coordinates are in (MA-60)/10 units. The residual mode multiplies only
    target-low overestimation / target-high underestimation by cost. The hinge
    mode adds a cost-weighted penalty for crossing the correct abnormal-side
    boundary (0.5 mm inward margin), and unit-cost normal-to-abnormal penalties.
    Wrong-tail predictions remain penalized; they are never rewarded as merely
    'abnormal'. The base MA residual remains present for every record.
    """
    p, y, target = (np.asarray(prediction), np.asarray(reference), np.asarray(target, bool))
    if kind not in ('control', 'residual', 'boundary') or cost < 1:
        raise ValueError('Unknown loss or cost below one')
    r = p - y
    value, derivative, curvature = (r * r, 2 * r, np.ones(len(y)))
    if kind == 'control':
        return (value, derivative, curvature)
    low, high = (target & (y < -1), target & (y > 1))
    if kind == 'residual':
        risk = low & (r > 0) | high & (r < 0)
        factor = 1 + (cost - 1) * risk
        return (factor * value, factor * derivative, factor * curvature)
    normal = target & ~low & ~high
    for mask, sign, boundary, multiplier in ((low, 1.0, -1.05, cost), (high, -1.0, 1.05, cost), (normal, -1.0, -1.0, 1.0), (normal, 1.0, 1.0, 1.0)):
        violation = np.maximum(sign * (p - boundary), 0) * mask
        value += multiplier * violation ** 2
        derivative += 2 * multiplier * sign * violation
        curvature += multiplier * (violation > 0)
    return (value, derivative, curvature)
