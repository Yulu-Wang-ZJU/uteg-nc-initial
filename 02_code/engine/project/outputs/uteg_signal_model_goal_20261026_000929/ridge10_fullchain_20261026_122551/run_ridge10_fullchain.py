def ma_class(value: Any) -> np.ndarray:
    x = np.asarray(value, dtype=float)
    return np.where(~np.isfinite(x), 9, np.where(x < 50, -1, np.where(x <= 70, 0, 1))).astype(np.int8)

def ma_features(x: Any, med: Any, ym: Any, ys: Any) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.asarray(med, dtype=float)
    pred_ma = med[:, 2]
    pc = ma_class(pred_ma)
    return np.column_stack((x, (med - np.asarray(ym)[None, :]) / np.asarray(ys)[None, :], (pred_ma - 60.0) / 10.0, np.minimum(np.abs(pred_ma - 50.0), np.abs(pred_ma - 70.0)) / 10.0, (pc == -1).astype(float), (pc == 0).astype(float), (pc == 1).astype(float)))

def _preprocess_fit(f: np.ndarray) -> dict[str, Any]:
    f = np.asarray(f, dtype=float)
    finite = np.isfinite(f)
    median = np.asarray([np.median(f[finite[:, j], j]) if finite[:, j].any() else 0.0 for j in range(f.shape[1])])
    mean = np.asarray([np.mean(f[finite[:, j], j]) if finite[:, j].any() else 0.0 for j in range(f.shape[1])])
    sd = np.asarray([max(np.std(f[finite[:, j], j]), 1e-06) if finite[:, j].any() else 1.0 for j in range(f.shape[1])])
    raw = (np.where(finite, f, median[None, :]) - mean[None, :]) / sd[None, :]
    return {'mean': mean, 'sd': sd, 'median': median, 'ddof': 0, 'floor': 1e-06, 'clip': [-10.0, 10.0], 'n': int(len(f)), 'p': int(f.shape[1]), 'missing_fraction': float(np.mean(~finite)) if f.size else 0.0, 'clip_fraction': float(np.mean(np.abs(raw) > 10.0)) if f.size else 0.0}

def _empty_gate_pre(p: int) -> dict[str, Any]:
    """Exact original zero-row preprocessor contract (zeros/ones, no NaNs)."""
    return {'mean': np.zeros(p), 'sd': np.ones(p), 'median': np.zeros(p), 'ddof': 0, 'floor': 1e-06, 'clip': [-10.0, 10.0], 'n': 0, 'p': int(p), 'missing_fraction': 0.0, 'clip_fraction': 0.0}

def _fit_ma_gate(f: np.ndarray, pred: np.ndarray, truth: np.ndarray, fit_id: str, seed: int) -> dict[str, Any]:
    known = np.isin(pred, MA_CLASSES) & np.isin(truth, MA_CLASSES)
    legal = np.asarray(f[known], dtype=float)
    y = (pred[known] != truth[known]).astype(float)
    n = len(y)
    errors = int(y.sum())
    correct = n - errors
    constant = float((errors + 0.5) / (n + 1.0))
    out: dict[str, Any] = {'api_version': 'ma-error-lr-v1', 'id': 'MA-ERROR-LR', 'family': 'MA-ERROR-LR', 'fit_id': fit_id, 'fit_seed': int(seed), 'feature_dim': int(f.shape[1]), 'regularizer': 0.1, 'n': n, 'errors': errors, 'correct': correct, 'error_rate': float(errors / n) if n else None, 'legal_count': n, 'finite_input_rows': int(np.isfinite(f).all(axis=1).sum()), 'pre': _preprocess_fit(legal) if n else _empty_gate_pre(f.shape[1]), 'constant_score': constant, 'fallback': False, 'success': False, 'finite': True, 'status': 'not_started', 'iterations': 0, 'optimizer_steps': 0, 'coef': np.zeros(f.shape[1]), 'intercept': float(math.log(constant / (1.0 - constant))) if 0 < constant < 1 else 0.0, 'train_pred_class_counts': {str(k): int(np.sum(pred[known] == k)) for k in MA_CLASSES}, 'train_true_class_counts': {str(k): int(np.sum(truth[known] == k)) for k in MA_CLASSES}}
    if n < 8 or errors < 2 or correct < 2:
        out.update(fallback=True, fallback_reason='small_or_one_sided', success=True, status='fallback_constant')
        return out
    pre = out['pre']
    z = np.clip((np.where(np.isfinite(legal), legal, np.asarray(pre['median'])[None, :]) - np.asarray(pre['mean'])[None, :]) / np.asarray(pre['sd'])[None, :], -10.0, 10.0)
    p = z.shape[1]

    def bce(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = z @ theta[:p] + theta[p]
        prob = expit(eta)
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.1 * np.sum(theta[:p] ** 2))
        residual = prob - y
        return (loss, np.r_[z.T @ residual / n + 0.2 * theta[:p], np.mean(residual)])
    try:
        sol = minimize(bce, np.zeros(p + 1), jac=True, method='L-BFGS-B', options={'maxiter': 200, 'ftol': 1e-09, 'gtol': 1e-09})
        theta = np.asarray(sol.x, dtype=float)
        finite = bool(np.isfinite(theta).all() and np.isfinite(sol.fun))
        if not finite:
            raise FloatingPointError('nonfinite MA gate optimizer result')
        out.update(success=bool(sol.success), finite=True, status=str(sol.message), iterations=int(getattr(sol, 'nit', 0)), optimizer_steps=int(getattr(sol, 'nit', 0)), objective=float(sol.fun), coef=theta[:-1], intercept=float(theta[-1]))
    except Exception as exc:
        out.update(fallback=True, fallback_reason='optimization_exception:' + type(exc).__name__, success=True, finite=False, status='fallback_exception')
    return out

def score_ma_gate(model: Mapping[str, Any], f: np.ndarray, pred: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    pre = model['pre']
    z = np.clip((np.where(np.isfinite(f), f, np.asarray(pre['median'])[None, :]) - np.asarray(pre['mean'])[None, :]) / np.asarray(pre['sd'])[None, :], -10.0, 10.0)
    if model.get('fallback'):
        s = np.full(len(f), float(model['constant_score']))
    else:
        coef = np.asarray(model['coef'])
        s = expit(z @ coef + float(model['intercept']))
    valid = np.isin(np.asarray(pred), MA_CLASSES) & np.isfinite(f).all(axis=1)
    return np.where(valid, s, np.inf)
