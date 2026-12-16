from pathlib import Path as _RepeatPath
_repeat_root = _RepeatPath(__file__).resolve().parents[2]
import os, sys, time, copy
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
sys.dont_write_bytecode = True
sys.path.insert(0, str(_repeat_root / 'experiments' / 'uteg_full90_target70_20261117'))
import full90 as f
import numpy as np
O = Path(__file__).resolve().parent
e = f.e
r = f.r
c = f.c
ARMS = ['target_only_SA', 'HZ_to_SA', 'HB_to_SA', 'HZ+HB_to_SA']

def init():
    d = f.init()
    c.OUT = O / 'runtime'
    r.suite.ROOT = O / 'runtime'
    return d

def separate(d, a, b):
    assert not set(a) & set(b)
    assert not set(d['groups'][a]) & set(d['groups'][b])

def positions(d, pool, test, seed):
    out = []
    for j, fold in enumerate(r.folds(pool, d, seed)):
        out.append(dict(A=fold['T'], B=fold['V'], inner=r.folds(fold['T'], d, seed + 101 + j)))
    out.append(dict(A=pool, B=test, inner=r.folds(pool, d, seed + 201)))
    return out
