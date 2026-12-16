from __future__ import annotations
import ast
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import r2_score
WORKSPACE = Path(__file__).resolve().parents[2]
SELECTOR = WORKSPACE / 'outputs/uteg_nine_direction_ma_20261025_195548/code/fit_ma_gates.py'
MA_CLASSES = (-1, 0, 1)
FEATURE_DIM = 13
TARGET = 'SAHZU'

def load_selector_functions() -> dict[str, Any]:
    """Extract pure selector functions without importing the runtime."""
    tree = ast.parse(SELECTOR.read_text(encoding='utf-8-sig'))
    names = {'summary', 'select_threshold', 'margin_scores'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise RuntimeError('selector function contract changed')
    ns: dict[str, Any] = {'np': np, 'MA_CLASSES': MA_CLASSES}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SELECTOR), 'exec'), ns)
    return {n: ns[n] for n in names}
SEL = load_selector_functions()
select_threshold = SEL['select_threshold']
margin_scores = SEL['margin_scores']

def hgb_config(seed: int) -> dict[str, Any]:
    return {'learning_rate': 0.05, 'max_iter': 100, 'max_leaf_nodes': 4, 'max_depth': 2, 'min_samples_leaf': 10, 'l2_regularization': 10.0, 'max_bins': 255, 'early_stopping': False, 'random_state': int(seed)}

def fit_preprocessor(f: np.ndarray) -> dict[str, Any]:
    f = np.asarray(f, float)
    finite = np.isfinite(f)
    median = np.asarray([np.median(f[finite[:, j], j]) if finite[:, j].any() else 0.0 for j in range(f.shape[1])])
    mean = np.asarray([np.mean(f[finite[:, j], j]) if finite[:, j].any() else 0.0 for j in range(f.shape[1])])
    sd = np.asarray([max(np.std(f[finite[:, j], j]), 1e-06) if finite[:, j].any() else 1.0 for j in range(f.shape[1])])
    return {'median': median, 'mean': mean, 'sd': sd, 'clip': (-10.0, 10.0), 'n': int(len(f)), 'p': FEATURE_DIM}

def apply_preprocessor(f: np.ndarray, pre: Mapping[str, Any]) -> np.ndarray:
    f = np.asarray(f, float)
    med = np.asarray(pre['median'], float)
    mean = np.asarray(pre['mean'], float)
    sd = np.asarray(pre['sd'], float)
    z = (np.where(np.isfinite(f), f, med[None, :]) - mean[None, :]) / sd[None, :]
    return np.clip(z, -10.0, 10.0)

def fit_hgb(features: np.ndarray, pred: np.ndarray, truth: np.ndarray, qc: np.ndarray, *, direction: str, seed: int, pos: int) -> dict[str, Any]:
    f = np.asarray(features, float)
    pred = np.asarray(pred, np.int8)
    truth = np.asarray(truth, np.int8)
    qc = np.asarray(qc, bool)
    known = np.isin(pred, MA_CLASSES) & np.isin(truth, MA_CLASSES)
    finite = np.isfinite(f).all(axis=1)
    legal = known & qc & finite
    X = f[legal]
    y = (pred[legal] != truth[legal]).astype(np.int8)
    if len(X) < 8 or int(y.sum()) < 2 or int((1 - y).sum()) < 2:
        model = {'schema': 'paper_reporting_hgb_constant_v1', 'status': 'FALLBACK_CONSTANT', 'direction': direction, 'seed': int(seed), 'position': int(pos), 'n': int(len(y)), 'errors': int(y.sum()), 'correct': int(len(y) - y.sum()), 'constant_score': float((y.sum() + 0.5) / (len(y) + 1.0)) if len(y) else 0.5, 'config': hgb_config(seed), 'sample_weight': 'all_ones', 'training_mask': {'known': int(known.sum()), 'qc': int(qc.sum()), 'finite': int(finite.sum()), 'legal': int(legal.sum())}}
        return model
    pre = fit_preprocessor(X)
    z = apply_preprocessor(X, pre)
    clf = HistGradientBoostingClassifier(**hgb_config(seed))
    clf.fit(z, y, sample_weight=np.ones(len(y), dtype=float))
    return {'schema': 'paper_reporting_hgb_v1', 'status': 'COMPLETE', 'direction': direction, 'seed': int(seed), 'position': int(pos), 'n': int(len(y)), 'errors': int(y.sum()), 'correct': int(len(y) - y.sum()), 'pre': pre, 'config': hgb_config(seed), 'model': clf, 'sample_weight': 'all_ones', 'training_mask': {'known': int(known.sum()), 'qc': int(qc.sum()), 'finite': int(finite.sum()), 'legal': int(legal.sum())}}

def score_hgb(model: Mapping[str, Any], features: np.ndarray, pred: np.ndarray, qc: np.ndarray) -> np.ndarray:
    f = np.asarray(features, float)
    pred = np.asarray(pred, np.int8)
    qc = np.asarray(qc, bool)
    valid = qc & np.isin(pred, MA_CLASSES) & np.isfinite(f).all(axis=1)
    if model['status'] == 'FALLBACK_CONSTANT':
        score = np.full(len(f), float(model['constant_score']))
    else:
        score = np.asarray(model['model'].predict_proba(apply_preprocessor(f, model['pre']))[:, 1], float)
    return np.where(valid & np.isfinite(score), score, np.inf)
