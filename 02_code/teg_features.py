# Extracted from the study reference-reader implementation. Input amplitude is Value/2, time in seconds.
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.optimize import brentq
import math
WINDOW=2700

def linear_crossing(time_s, width, threshold):
    at = np.flatnonzero(width >= threshold)
    if not len(at):
        return np.nan
    k = int(at[0])
    if k == 0:
        return float(time_s[0])
    return float(np.interp(threshold, width[k - 1:k + 1], time_s[k - 1:k + 1]))


def alpha_curve(t, width):
    """Reimplement the historical plateau rule and its sustained-rise fallback."""
    sm = median_filter(width, size=3, mode="nearest")
    peak = int(np.argmax(sm))
    high = np.flatnonzero(sm >= width[0] + 2.0)
    stop = min(int(high[0]) if high.size else peak, len(sm) - 3)
    # Search backwards so that the final eligible 7-point plateau wins.
    start = next((j for j in range(stop - 1, 5, -1)
                  if np.ptp(sm[j-6:j+1]) <= 1e-8 and np.min(sm[j+1:j+4]) > sm[j] + 1e-8), None)
    mode = "plateau"
    if start is None:
        mode = "sustained"
        init = width[:6]
        centre = np.median(init)
        threshold = centre + max(1e-8, 3.0 * (1.4826 * np.median(abs(init - centre))))
        above = sm > threshold
        positions = np.flatnonzero(above[:-2] & above[1:-1] & above[2:])
        if not len(positions) or positions[0] == 0:
            return None, "no origin"
        start = int(positions[0]) - 1
    if peak <= start:
        return None, "no rising segment"
    return PchipInterpolator(t[start:peak+1], sm[start:peak+1]), mode


def real_roots(a):
    coefficients = np.trim_zeros(np.asarray(a, dtype=float), "f")
    if len(coefficients) > 1:
        for r in np.roots(coefficients):
            if abs(r.imag) <= 1e-7:
                yield float(r.real)


def anchor_at_two(curve):
    # PCHIP is monotone on each individual knot interval. Only the first
    # interval reaching 2 mm is needed. Use the actual polynomial coefficients.
    y = curve(curve.x)
    hits = np.flatnonzero(y >= 2.0 - 1e-9)
    if not hits.size:
        return None
    if hits[0] == 0:
        return float(curve.x[0])
    i = int(hits[0]) - 1
    left, right = map(float, curve.x[i:i+2])
    coeff = curve.c[:, i].copy()
    coeff[-1] -= 2.0
    for offset in sorted(real_roots(coeff)):
        if -1e-9 <= offset <= right - left + 1e-9:
            point = left + min(right - left, max(offset, 0.0))
            if curve(point) >= 2.0 - 2e-7:
                return point
    if y[i+1] >= 2:
        return float(brentq(lambda x: float(curve(x)) - 2, left, right))
    return right


def research_angle(time_s, width):
    """Maximize the R-anchored secant over the rising PCHIP trace."""
    curve, mode = alpha_curve(time_s, width)
    if curve is None:
        return np.nan, mode
    anchor = anchor_at_two(curve)
    if anchor is None or curve.x[-1] <= anchor + 1e-10:
        return np.nan, "no angle anchor"
    best = 0.0
    for j, (left, right) in enumerate(zip(curve.x[:-1], curve.x[1:])):
        lo = max(float(left), anchor)
        if right < lo + 1e-10:
            continue
        a, b, c, d = curve.c[:, j]
        if abs(lo - anchor) <= 1e-8:
            u = anchor - float(left)
            best = max(best, (3.0 * a * u + 2.0 * b) * u + c)
        else:
            best = max(best, (float(curve(lo)) - 2.0) / (lo - anchor))
        best = max(best, (float(curve(right)) - 2.0) / (right - anchor))
        shift = float(left) - anchor
        # Stationary points of (P(x) - 2) / (x - anchor) inside this segment.
        for u in real_roots([2*a, 3*a*shift + b, 2*b*shift, c*shift - d + 2.0]):
            x = float(left) + u
            if lo - 1e-8 <= x <= right + 1e-8 and x > anchor + 1e-9:
                best = max(best, (float(curve(x)) - 2.0) / (x - anchor))
    return math.degrees(math.atan(15.0 * best)), mode


def derive_trajectory(trace):
    use = trace[trace[:, 0] <= WINDOW]
    time_s, width = use[:, 0], use[:, 1]
    t2 = linear_crossing(time_s, width, 2)
    t20 = linear_crossing(time_s, width, 20)
    angle, method = research_angle(time_s, width)
    return (t2 / 60.0, (t20 - t2) / 60.0, float(np.max(width)), angle), method, len(use)


