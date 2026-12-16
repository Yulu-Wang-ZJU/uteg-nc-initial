import hashlib
import time
import numpy as np
from .asymmetric_ma_mapping import loss_terms

def solve(z, y, w, kind, cost, initial=None, alpha=0.01):
    penalty = np.r_[np.ones(z.shape[1] - 1) * alpha, 0.0]
    if initial is None:
        initial = np.linalg.solve(z.T @ (w[:, None] * z) / len(y) + np.diag(penalty) + 1e-12 * np.eye(z.shape[1]), z.T @ (w * y) / len(y))
    coef = initial.copy()
    all_rows = np.ones(len(y), bool)

    def objective(c):
        value, gradient, curvature = loss_terms(z @ c, y, all_rows, kind, cost)
        f = np.mean(w * value) + np.sum(penalty * c * c)
        g = z.T @ (w * gradient) / len(y) + 2 * penalty * c
        H = 2 * z.T @ ((w * curvature)[:, None] * z) / len(y) + 2 * np.diag(penalty)
        return (float(f), g, H)
    for iteration in range(200):
        value, g, H = objective(coef)
        if max(abs(g)) < 1e-08:
            break
        step = np.linalg.solve(H + 1e-12 * np.eye(len(coef)), -g)
        slope = g @ step
        if slope >= 0:
            raise RuntimeError('Non-descent kernel fit')
        rate = 1.0
        for _ in range(50):
            proposal = coef + rate * step
            if objective(proposal)[0] <= value + 0.0001 * rate * slope + 1e-14:
                coef = proposal
                break
            rate *= 0.5
        else:
            raise RuntimeError('Kernel line search failed')
    value, g, _ = objective(coef)
    if max(abs(g)) >= 1e-07 or not np.isfinite(coef).all():
        raise RuntimeError('Kernel fit not stationary')
    return (coef, dict(iterations=iteration, objective=value, gradient_max=float(max(abs(g)))))
