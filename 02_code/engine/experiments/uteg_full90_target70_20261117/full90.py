from pathlib import Path as _RepeatPath
_repeat_root = _RepeatPath(__file__).resolve().parents[2]
import os, sys, time, hashlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
sys.dont_write_bytecode = True
WS = Path(str(_repeat_root / 'project' / ''))
O = Path(__file__).resolve().parent
sys.path.insert(0, str(WS))
sys.path.insert(0, str(_repeat_root / 'experiments' / 'uteg_locked_expansion_20261117'))
import experiment as e
import fast_policy
import numpy as np
r = e.r
c = r.c
SHORT = {'SA': 'SAHZU', 'HZ': 'Huzhou', 'HB': 'Hubei'}
ARMS = list(c.TARGET)
e.cal.choose_normal = fast_policy.choose_normal

def init():
    d, *_ = r.current.activate()
    c.OUT = O / 'runtime'
    r.suite.ROOT = O / 'runtime'
    e.a.configure('B')
    return d

def source_rows(item, arm, h, d):
    if arm.startswith('target_only'):
        return np.array([], int)
    names = arm.split('_to_')[0].split('+')
    ix = np.asarray(sum([item['sources'][SHORT[n]] for n in names], []), int)
    assert all(d['centers'][ix] != c.TARGET[arm])
    assert c.qc_at(h)[ix].all()
    return ix

def activate(item, d):
    c._SOURCE.clear()
    c.source_rows = lambda arm, h: source_rows(item, arm, h, d)
