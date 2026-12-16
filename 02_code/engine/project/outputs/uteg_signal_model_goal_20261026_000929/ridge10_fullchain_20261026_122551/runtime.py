from __future__ import annotations
import ast
import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any
HERE = Path(__file__).resolve()
ROOT = HERE.parent
OUT = ROOT.parent
CACHE = ROOT / 'cache'
for _name in ('tmp', 'joblib', 'numba', 'torch', 'hf', 'mpl', 'xdg', 'pycache'):
    (CACHE / _name).mkdir(parents=True, exist_ok=True)
os.environ.update({'TEMP': str(CACHE / 'tmp'), 'TMP': str(CACHE / 'tmp'), 'TMPDIR': str(CACHE / 'tmp'), 'PYTHONPYCACHEPREFIX': str(CACHE / 'pycache'), 'JOBLIB_TEMP_FOLDER': str(CACHE / 'joblib'), 'NUMBA_CACHE_DIR': str(CACHE / 'numba'), 'TORCH_HOME': str(CACHE / 'torch'), 'TORCHINDUCTOR_CACHE_DIR': str(CACHE / 'torch'), 'HF_HOME': str(CACHE / 'hf'), 'MPLCONFIGDIR': str(CACHE / 'mpl'), 'XDG_CACHE_HOME': str(CACHE / 'xdg'), 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1', 'BLIS_NUM_THREADS': '1'})
sys.dont_write_bytecode = True
OLD = OUT.parent / 'uteg_med4_early_decision_20261004_191744'
CAP = OUT.parent / 'uteg_med4_capacity_20261006_001701'
CLIN = OUT.parent / 'uteg_med4_source_clinical_20261006_104632'
MAP = OUT.parent / 'uteg_fourparam_mapping_trust_20261006_132600'
ZERO = OUT.parent / 'uteg_zero5_med4_20261006_113257'
PLAT = OUT.parent / 'uteg_platform_param_compare_20261006_125428'
NONSCIENCE_KINDS = {'repair', 'audit', 'test'}

def extract(path: str | Path, names: list[str], namespace: dict[str, Any]) -> None:
    """AST-extract definitions from a source file."""
    source_path = Path(path)
    tree = ast.parse(source_path.read_text(encoding='utf-8-sig'), filename=str(source_path))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name in names]
    if len(nodes) != len(names):
        raise RuntimeError(f'missing definitions in {source_path}: {names}')
    namespace.setdefault('__name__', 'ridge10_fullchain_definitions')
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source_path), 'exec'), namespace)

def load(name: str, path: str | Path):
    source_path = Path(path)
    spec = importlib.util.spec_from_file_location(name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(source_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def _ledger_rows() -> list[dict[str, Any]]:
    rows = []
    for p in sorted((ROOT / 'ledger').glob('*.json')):
        try:
            row = read(p)
        except Exception as exc:
            raise RuntimeError(f'corrupt ledger row: {p}') from exc
        if not isinstance(row, dict):
            raise RuntimeError(f'corrupt ledger row (not an object): {p}')
        if not isinstance(row.get('units'), int) or row['units'] <= 0:
            raise RuntimeError(f'corrupt ledger row (invalid units): {p}')
        if row.get('status') not in {'RUNNING', 'COMPLETE', 'FAILED'}:
            raise RuntimeError(f'corrupt ledger row (invalid status): {p}')
        if not isinstance(row.get('kind'), str) or not row['kind']:
            raise RuntimeError(f'corrupt ledger row (invalid kind): {p}')
        rows.append(row)
    return rows

def _totals() -> dict[str, int]:
    out = {'science': 0, 'repair': 0, 'total': 0}
    for row in _ledger_rows():
        n = int(row.get('units', 0))
        k = str(row.get('kind', ''))
        out['total'] += n
        if k in NONSCIENCE_KINDS:
            if k in {'repair', 'audit'}:
                out['repair'] += n
        else:
            out['science'] += n
    return out
sys.modules.setdefault('runtime', sys.modules[__name__])
