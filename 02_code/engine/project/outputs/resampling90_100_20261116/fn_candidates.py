import run as r
import time
import numpy as np
from code_submit.ma_target_optimization import full_curve_cost_sensitive as solver
from code_submit.ma_target_optimization.asymmetric_ma_mapping import loss_terms as original_loss
O = r.OUT / 'fn_control'
ARMS = ['target_only_SA', 'HZ_to_SA', 'HZ+HB_to_SA']
RULES = ['Boundary', 'Logistic', 'HGB']

def configure(kind, cost):
    r.c.selected.COST = float(cost)

    def loss(p, y, target, unused, c):
        return original_loss(p, y, target, kind, c)
    r.c.selected.loss_terms = loss
    solver.loss_terms = loss
    assert r.c.selected.models.solve.__globals__ is solver.solve.__globals__
    r.c._SOURCE.clear()

def passed(v):
    return bool(v and v['FNR'] == 0 and (v['accuracy'] is not None) and (v['accuracy'] > 0.8) and (v['reporting_rate'] > 0.75))
