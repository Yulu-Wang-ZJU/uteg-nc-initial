def project(m):
    a = np.asarray(m, dtype=float).copy()
    a[..., :3] = np.maximum(a[..., :3], 0)
    a[..., 3] = np.clip(a[..., 3], 0, 89.999999)
    a[~np.isfinite(a).all(axis=-1)] = np.nan
    return a

def ci(m):
    return np.asarray(m) @ np.array([-0.6516, -0.3772, 0.1224, 0.0759]) - 7.7922

def labels(j):
    j = np.asarray(j)
    return np.where(~np.isfinite(j), 9, np.where(j < -3, -1, np.where(j > 3, 1, 0))).astype(int)

def fit_cal(raw_med, reference_med, mu, scale):
    started = time.time()
    mu = np.asarray(mu, float)
    scale = np.maximum(scale, FLOOR)
    v = (project(raw_med) - mu) / scale
    u = (np.asarray(reference_med) - mu) / scale
    vm = v.mean(0)
    um = u.mean(0)
    vc = v - vm
    uc = u - um
    init = np.r_[np.linalg.solve(vc.T @ vc + 10 * np.eye(4), vc.T @ uc + 10 * np.eye(4)).ravel(), np.zeros(4)]

    def objective(th):
        M = th[:16].reshape(4, 4)
        b = th[16:]
        e = vc @ M + b - uc
        ae = abs(e)
        delta = 1.345
        value = np.where(ae <= delta, e * e, 2 * delta * ae - delta ** 2).sum() + 10 * np.sum((M - np.eye(4)) ** 2)
        psi = 2 * np.clip(e, -delta, delta)
        grad = np.r_[(vc.T @ psi + 20 * (M - np.eye(4))).ravel(), psi.sum(0)]
        return (float(value), grad)
    sol = minimize(objective, init, jac=True, method='L-BFGS-B', options=dict(maxiter=200, ftol=1e-12, gtol=1e-08))
    return dict(matrix=sol.x[:16].reshape(4, 4), intercept=sol.x[16:], vbar=vm, ubar=um, mu=mu, scale=scale, success=bool(sol.success), finite=bool(np.isfinite(sol.x).all()), status=str(sol.message), nit=int(sol.nit), nfev=int(sol.nfev), objective=float(sol.fun), initial_objective=objective(init)[0], seconds=time.time() - started, params=20, n=len(v))

def predict_cal(model, raw_med):
    v = (project(raw_med) - model['mu']) / model['scale']
    return model['mu'] + model['scale'] * (model['ubar'] + (v - model['vbar']) @ model['matrix'] + model['intercept'])
