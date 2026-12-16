def weights(J):
    known = np.isfinite(J)
    y = labels(J)
    w = np.ones(len(J))
    counts = {str(k): int(sum(y == k)) for k in [-1, 0, 1, 9]}
    if known.any() and len(np.unique(y[known])) > 1:
        rho = np.array([(counts[str(k)] + 1) ** (-0.5) for k in y[known]])
        lo = 0.0
        hi = 1.0
        while np.mean(np.clip(hi * rho, 0.5, 3)) < 1:
            hi *= 2
        for _ in range(100):
            a = (lo + hi) / 2
            if np.mean(np.clip(a * rho, 0.5, 3)) < 1:
                lo = a
            else:
                hi = a
        w[known] = np.clip((lo + hi) / 2 * rho, 0.5, 3)
    return (w, counts)

def loss_parts(pred, target, ym, ys, J, w):
    med = torch.cat([torch.clamp((ym + ys * pred)[:, :3], min=0), torch.clamp((ym + ys * pred)[:, 3:], min=0, max=89.999999)], 1)
    ci_hat = med @ torch.tensor([-0.6516, -0.3772, 0.1224, 0.0759]) - 7.7922
    valid = torch.isfinite(J)
    lm = torch.mean((pred - target) ** 2)
    lv = lm * 0
    lc = lm * 0
    if valid.any():
        err = (ci_hat[valid] - J[valid]) / 3
        lv = torch.where(abs(err) <= 1, 0.5 * err ** 2, abs(err) - 0.5).mean()
        lo = (ci_hat[valid] + 3) / 0.5
        hi = (ci_hat[valid] - 3) / 0.5
        lp = torch.stack([F.logsigmoid(-lo), F.logsigmoid(lo) + F.logsigmoid(-hi) + math.log(-math.expm1(-12)), F.logsigmoid(hi)], 1)
        lab = torch.where(J[valid] < -3, 0, torch.where(J[valid] > 3, 2, 1))
        lc = -(lp[torch.arange(len(lab)), lab] * w[valid]).mean()
    return (lm, lv, lc, med, ci_hat)
