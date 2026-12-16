from pathlib import Path as _RepeatPath
_repeat_root = _RepeatPath(__file__).resolve().parents[2]
import sys, copy
from pathlib import Path
sys.path.insert(0, str(_repeat_root / 'experiments' / 'uteg_fixed10_remaining_20261116'))
import run_followup as f
import support_followup as support
import numpy as np
from scipy.special import expit, logit
r = f.r
b = f.b
n = f.n
a = f.a
c = f.c
g = f.g
O = Path(__file__).parent

def normal_action(p, pred, raw, risk, scores):
    if not p['feasible']:
        return np.zeros(len(pred), bool)
    lim = p['limits']
    out = (r.state(pred) == 1) & (raw[:, 1] <= p['cap_score']) & (risk[:, 0] <= lim['low']) & (risk[:, 1] <= lim['high']) & b.gate_action(p['gate'], scores, len(pred))
    return out

def choose(dp, dy, raw, risk, scores, cap):
    normal = choose_normal(dp, dy, raw, risk, scores, cap)
    nm = normal_action(normal, dp, raw, risk, scores)
    ab = c.choose(dp, dy, scores, nm, 0)
    return dict(feasible=normal['feasible'] and ab['feasible'], normal=normal, abnormal=ab)

def action(p, pred, raw, risk, scores):
    if not p['feasible']:
        return None
    out = normal_action(p['normal'], pred, raw, risk, scores)
    pc = r.state(pred)
    for cls, key in [(0, 'low_gate'), (2, 'high_gate')]:
        out |= (pc == cls) & b.gate_action(p['abnormal'][key], scores, len(pred))
    return out
