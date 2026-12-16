from pathlib import Path as _RepeatPath
_repeat_root = _RepeatPath(__file__).resolve().parents[2]
import os, sys, json, time, importlib.util, copy
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')
P = Path(str(_repeat_root / 'experiments' / 'uteg_sahzu60_test244_20261118'))
OLD = Path(str(_repeat_root / 'experiments' / 'uteg_locked_expansion_20261117'))
O = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sahzu_extension_runner', P / 'run.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
import numpy as np
import additional as ad
import extensions as ex
import aggregate as ag
import capability as cap
e = q.e
r = q.r
c = q.c
ITEMS = json.loads((P / 'private/SPLITS.json').read_text())
INDEX = {(i['rep'], i['budget']): i for i in ITEMS}

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

def setup():
    (O / 'runtime').mkdir(parents=True, exist_ok=True)
    d = q.init()
    c.OUT = O / 'runtime'
    r.suite.ROOT = O / 'runtime'
    e.O = O
    ad.O = O
    ex.O = O
    ag.O = O
    ag.S = O / 'summary'
    ag.S.mkdir(parents=True, exist_ok=True)
    e.ARMS = q.ARMS
    e.a.ARMS = q.ARMS[1:]

    def activate(item, plan, dest):
        dest.mkdir(parents=True, exist_ok=True)
        q.f.activate(item, d)
    e.activate = activate
    e.specification = lambda item, budget, role: INDEX[item['rep'], budget]['targets']['SAHZU']
    return d

def fit_policy(d, z, h, base):
    dp = z['dev_prediction']
    dr = z['dev_risk']
    norm = r.state(dp) == 1
    if not base.get('feasible') and (not base.get('normal', {}).get('feasible')):
        return dict(feasible=False, reason='No feasible development normal branch')
    if not norm.any():
        return dict(feasible=False, reason='No development normal predictions')
    xx = c.feature([], [], h, 'four')[z['dev_rows'], 1]
    ds = {k: z['dev_score_' + k] for k in e.a.RULES}
    guard = float(np.quantile(dr[norm, 0], 0.9))
    nm = e.cal.normal_action(base['normal'], dp, dr, np.c_[-xx, xx], ds) & (dr[:, 0] <= guard)
    ab = e.cal.c.choose(dp, d['medical'][z['dev_rows'], 2], ds, nm, 0)
    return dict(normal=base['normal'], low_guard=guard, abnormal=ab, feasible=bool(ab['feasible']))

def apply_policy(d, z, h, pick, dev=False, drop=()):
    pre = 'dev_' if dev else ''
    ids = z['dev_rows'] if dev else z['test']
    pred = z[pre + 'prediction']
    raw = z['dev_risk'] if dev else z['test_risk']
    ss = {k: z[pre + 'score_' + k] for k in e.a.RULES}
    if not pick['feasible']:
        return np.zeros(len(pred), bool)
    p = pick['normal']
    bb = c.feature([], [], h, 'four')[ids, 1]
    pc = r.state(pred)
    act = pc == 1
    if 'high_risk' not in drop:
        act &= raw[:, 1] <= p['cap_score']
    if 'low_risk' not in drop:
        act &= raw[:, 0] <= pick['low_guard']
    if 'B_bounds' not in drop:
        act &= (-bb <= p['limits']['low']) & (bb <= p['limits']['high'])
    if 'normal_score' not in drop:
        act &= e.cal.b.gate_action(p['gate'], ss, len(pred))
    for cls, key in [(0, 'low_gate'), (2, 'high_gate')]:
        act |= (pc == cls) & e.cal.b.gate_action(pick['abnormal'][key], ss, len(pred))
    return act

def finish_bundle(d, z, h):
    rows, pol, acts, curves = e.evaluate_rules(d, z, z['dev_risk'], z['test_risk'], h)
    pick = fit_policy(d, z, h, pol['common_B'])
    pol['previous_common_B'] = pol['common_B']
    pol['common_B'] = pick
    act = apply_policy(d, z, h, pick)
    da = apply_policy(d, z, h, pick, True)
    acts['common_B'] = act
    pc = r.state(z['prediction'])
    tc = r.state(d['medical'][z['test'], 2])
    err = pc != tc
    fp = (pc != 1) & (tc == 1)
    fn = (pc == 1) & (tc != 1)
    for row in rows:
        if row['rule'] == 'common_B':
            row.update(feasible=pick['feasible'], test=e.n.extended_metrics(z['prediction'], d['medical'][z['test'], 2], act), development=e.n.extended_metrics(z['dev_prediction'], d['medical'][z['dev_rows'], 2], da), disposition=dict(before_correct=int((~err).sum()), before_incorrect=int(err.sum()), correct_released=int((act & ~err).sum()), correct_withheld=int((~act & ~err).sum()), incorrect_released=int((act & err).sum()), incorrect_withheld=int((~act & err).sum()), FP_withheld=int((~act & fp).sum()), FN_withheld=int((~act & fn).sum())))
    for row in rows:
        m = row['test']
        cm = np.array(m['confusion'])
        assert cm.sum() == m['reported'] and cm.trace() == m['correct']
        assert cm[0, 1] + cm[2, 1] == m['FN'] and cm[1, 0] + cm[1, 2] == m['FP']
    return (rows, pol, acts, curves)

def bundle(d, item, arm, h):
    sp = item['targets']['SAHZU']
    z = e.collect(d, sp, arm, item['seed'], h)
    dr, qr, audit = e.risks(d, sp, z['dev_rows'], h)
    z.update(dev_risk=dr, test_risk=qr)
    return (z, audit)

def primary(d, item, h, linear=False):
    budget = item['budget']
    rep = item['rep']
    dest = O / ('linear' if linear else 'primary') / f'dev{budget}/time{h}/round_{rep:02d}'
    if (dest / 'COMPLETE.json').exists():
        return
    start = time.time()
    q.f.activate(item, d)
    ex.LINEAR_CACHE.clear()
    oldpredict = c.predict
    if linear:
        c.predict = ex.linear_predict
    try:
        rows = []
        curves = []
        policies = {}
        for arm in q.ARMS:
            z, audit = bundle(d, item, arm, h)
            rr, pol, acts, cc = finish_bundle(d, z, h)
            zz = {k: v for k, v in z.items() if not k.startswith('action_')}
            zz.update({'action_' + k.replace(' ', '_'): v for k, v in acts.items()})
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / (arm + '.npz'), **zz)
            r.write(dest / (arm + '_risk_training.json'), audit)
            rows.extend((dict(x, budget=budget, rep=rep, arm=arm, time=h) for x in rr))
            curves.extend((dict(x, budget=budget, rep=rep, arm=arm, time=h) for x in cc))
            policies[arm] = pol
        r.write(dest / 'RESULTS.json', rows)
        r.write(dest / 'CURVES.json', curves)
        r.write(dest / 'POLICIES.json', policies)
        r.write(dest / 'COMPLETE.json', dict(seconds=time.time() - start))
        print('LINEAR' if linear else 'PRIMARY', budget, h, rep + 1, round(time.time() - start, 1), flush=True)
    finally:
        c.predict = oldpredict
