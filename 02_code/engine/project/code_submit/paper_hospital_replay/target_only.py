from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import joblib
import numpy as np
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'outputs/uteg_signal_model_goal_20261026_000929/ridge10_fullchain_20261026_122551'
FOCUSED = ROOT / 'outputs/uteg_nc_goal_20261030/focused_reporting_20261030/run.py'
MA_CLASSES = (-1, 0, 1)

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
fr = load_module('paper_focused_contract', FOCUSED)
