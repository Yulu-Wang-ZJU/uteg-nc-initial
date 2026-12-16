import sys
import types
from pathlib import Path
import numpy as np
from . import core as c
from . import current_version as current
from . import mapping, gates
ROOT = current.ROOT

def numerical_models(*, ridge_only=False):
    """Load numerical definitions only, with a new local runtime."""
    source = c.WS / 'outputs/uteg_signal_model_goal_20261026_000929/ridge10_fullchain_20261026_122551/runtime.py'
    directory = ROOT / 'numerical_runtime'
    directory.mkdir(exist_ok=True)
    text = source.read_text(encoding='utf-8').replace('OUT.parent /', f'Path({str(c.WS / 'outputs')!r}) /')
    runtime = types.ModuleType('runtime')
    runtime.__file__ = str(directory / 'runtime.py')
    sys.modules['runtime'] = runtime
    exec(compile(text, str(source), 'exec'), runtime.__dict__)
    runtime.BASE = ROOT / 'data'
    runtime.RIDGE_ONLY = ridge_only
    m = runtime.load('current_fixed_B_source_models', c.WS / 'outputs/uteg_hill_exp_matched_20261012_153337/models.py')
    mapping._ENV = m
    return m
