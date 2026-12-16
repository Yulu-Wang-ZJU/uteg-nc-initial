from pathlib import Path as _RepeatPath
_repeat_root = _RepeatPath(__file__).resolve().parents[3]
import time
from pathlib import Path
import numpy as np
import run as r
import aux_followup as a
import normal_hard_fn as n
from gate_interval_followup import midpoint
O = Path(str(_repeat_root / 'experiments' / 'uteg_fixed10_gate_balance_20261116'))

def gate_action(pick, scores, count):
    if pick['rule'] == 'All':
        return np.ones(count, bool)
    return np.isfinite(scores[pick['rule']]) & (scores[pick['rule']] <= pick['threshold'])

def gate_options(scores, subset):
    yield dict(rule='All', threshold=None, endpoint=None, next_score=None)
    for rule in a.RULES:
        vals = scores[rule][subset]
        vals = vals[np.isfinite(vals)]
        for t in np.unique(vals)[::-1]:
            middle, upper = midpoint(vals, float(t))
            yield dict(rule=rule, threshold=middle, endpoint=float(t), next_score=upper)
