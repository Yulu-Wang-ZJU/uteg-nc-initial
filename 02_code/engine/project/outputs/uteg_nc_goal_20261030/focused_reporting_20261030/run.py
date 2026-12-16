from __future__ import annotations
import ast, hashlib, importlib.util, math
from pathlib import Path
from typing import Any
import numpy as np
import joblib
from scipy.optimize import minimize
from scipy.special import expit
ROOT = Path(__file__).resolve().parent
G = ROOT.parent
OUT = G.parent
OLD = OUT / 'uteg_signal_model_goal_20261026_000929/ridge10_fullchain_20261026_122551'
MA_CLASSES = [-1, 0, 1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
names = {'ma_class', 'ma_features', '_preprocess_fit', '_empty_gate_pre', '_fit_ma_gate', 'score_ma_gate'}
tree = ast.parse((OLD / 'run_ridge10_fullchain.py').read_text(encoding='utf-8'))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]), str(OLD / 'run_ridge10_fullchain.py'), 'exec'))
