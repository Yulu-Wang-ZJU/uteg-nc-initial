import hashlib
import numpy as np
from .density_reweight_mapping import label_weights
from .full_curve_cost_sensitive import solve

def design(data, blocks, train, query, arm):
    source = data['source_rows']['HB_to_SA'] if arm == 'HB_to_SA' else np.array([], int)
    rows = np.r_[source, train]
    ns = len(source)
    if set(data['groups'][rows]).intersection(data['groups'][query]):
        raise ValueError('Training/query group overlap')
    tx = []
    qx = []
    stats = []
    for x in blocks:
        mean = x[rows].mean(0)
        scale = np.maximum(x[rows].std(0), 1e-06)
        tx.append((x[rows] - mean) / scale / np.sqrt(x.shape[1]))
        qx.append((x[query] - mean) / scale / np.sqrt(x.shape[1]))
        stats.append(hashlib.sha256(mean.tobytes() + scale.tobytes()).hexdigest())
    tx = np.concatenate(tx, axis=1) / np.sqrt(len(blocks))
    qx = np.concatenate(qx, axis=1) / np.sqrt(len(blocks))
    norms = np.sum(tx * tx, axis=1)
    K = np.exp(-np.maximum(norms[:, None] + norms[None, :] - 2 * tx @ tx.T, 0))
    Q = np.exp(-np.maximum(np.sum(qx * qx, axis=1)[:, None] + norms[None, :] - 2 * qx @ tx.T, 0))
    values, vectors = np.linalg.eigh((K + K.T) / 2)
    keep = values > max(float(values.max()) * 1e-12, 1e-12)
    root = np.sqrt(values[keep])
    v = vectors[:, keep]
    z = v * root
    q = Q @ (v / root)
    if ns:
        z = np.c_[z, np.r_[np.ones(ns), np.zeros(len(train))]]
        q = np.c_[q, np.zeros(len(query))]
    z = np.c_[z, np.ones(len(rows))]
    q = np.c_[q, np.ones(len(query))]
    y = data['y'][rows, 2]
    assert np.isfinite(z).all() and np.isfinite(q).all() and np.isfinite(y).all()
    return (z, q, y, ns, dict(scaling_sha256=stats, n_source=ns, n_local=len(train), kernel_rank=int(keep.sum()), local_rows_sha256=hashlib.sha256(np.asarray(train, dtype='int64').tobytes()).hexdigest()))

def weights(y, n_source, kind):
    w = np.zeros(len(y))
    parts = [np.arange(n_source), np.arange(n_source, len(y))] if n_source else [np.arange(len(y))]
    for rows in parts:
        local = label_weights(y[rows], 'class_inverse', 20.0)[0] if kind != 'uniform' else np.ones(len(rows))
        w[rows] = local / len(rows)
    return w / w.mean()

def boundary_gate(training_predictions, query_predictions):
    train_score = -np.minimum(abs(training_predictions - 50), abs(training_predictions - 70))
    threshold = np.quantile(train_score, 0.95, axis=-1, method='higher')
    query_score = -np.minimum(abs(query_predictions - 50), abs(query_predictions - 70))
    return (query_score <= np.asarray(threshold)[..., None], threshold)
