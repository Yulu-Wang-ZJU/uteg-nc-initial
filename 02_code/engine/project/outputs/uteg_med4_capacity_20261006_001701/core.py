class TT(nn.Module):

    def __init__(self, spec, seed):
        super().__init__()
        d, h, L, f = spec
        self.val = nn.Parameter(torch.randn(6, d) * 0.05)
        self.feat = nn.Parameter(torch.randn(6, d) * 0.05)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, f, dropout=0.1, batch_first=True), L, enable_nested_tensor=False)
        self.out = nn.Linear(d, 3)
        with torch.random.fork_rng():
            torch.manual_seed(seed + 700000)
            self.out = nn.Linear(d, 4)

    def forward(self, x):
        return self.out(self.enc(x[:, :, None] * self.val[None]).mean(1))

def digest(state):
    return r.hashlib.sha256(b''.join((np.asarray(v).tobytes() for k, v in sorted(state.items())))).hexdigest()

def calibrated(a, raw):
    if not (a['success'] and a['finite']):
        return np.full_like(raw, np.nan)
    return project(predict_cal(a, raw))

def metrics(med, Y, J):
    p = labels(ci(med))
    truth = labels(J)
    known = np.isfinite(J)
    good = known & np.isfinite(ci(med))
    classes = [k for k in [-1, 0, 1] if np.any(truth == k)]
    return dict(n=len(J), accuracy=float(np.mean(p[known] == truth[known])), BA=float(np.mean([np.mean(p[truth == k] == k) for k in classes])), CI_MAE=float(np.mean(abs(ci(med)[good] - J[good]))) if good.any() else np.nan, finite=float(np.isfinite(ci(med)).mean()), MED4_MAE=np.nanmean(abs(med - Y), 0), recall={str(k): float(np.mean(p[truth == k] == k)) if np.any(truth == k) else None for k in [-1, 0, 1]}, normal_FP=float(np.mean(p[truth == 0] != 0)) if np.any(truth == 0) else np.nan)
