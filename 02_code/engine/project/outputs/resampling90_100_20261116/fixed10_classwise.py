import numpy as np
import run as r
import aux_followup as a
import normal_hard_fn as n
import fixed10_gate_balance as b
import fixed10_gap_end as g
O = b.O / 'classwise'

def choose(pred, truth, scores, normal_mask, reserve):
    pc = r.state(pred)
    tc = r.state(truth)
    nn = int(normal_mask.sum())
    assert not np.any(normal_mask & (tc != 1))
    if nn == 0:
        return dict(feasible=False, reason='No normal reports')
    banks = []
    for cls in [0, 2]:
        bank = []
        for gate in b.gate_options(scores, pc == cls):
            action = (pc == cls) & b.gate_action(gate, scores, len(pred))
            count = int(action.sum())
            correct = int(np.sum(action & (pc == tc)))
            ab = int(np.sum(action & (tc != 1)))
            bank.append(dict(gate=gate, count=count, correct=correct, abnormal=ab))
        banks.append(bank)
    best = None
    for low in banks[0]:
        for high in banks[1]:
            count = nn + low['count'] + high['count']
            correct = nn + low['correct'] + high['correct']
            if low['abnormal'] + high['abnormal'] == 0 or correct <= 0.8 * count + reserve:
                continue
            if best is None or (count, correct / count) > (best['reported'], best['accuracy']):
                best = dict(low_gate=low['gate'], high_gate=high['gate'], reported=count, accuracy=correct / count, developer_correct=correct)
    return dict(feasible=False, reserve=reserve, reason='No classwise gate meets developer constraints') if best is None else dict(best, feasible=True, reserve=reserve)
