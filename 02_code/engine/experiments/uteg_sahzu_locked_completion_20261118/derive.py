import complete as m
import numpy as np
import time
from pathlib import Path
r = m.r
e = m.e
c = m.c
O = m.O
ag = m.ag

def archive(b, h, rep, arm):
    return m.load(O / f'primary/dev{b}/time{h}/round_{rep:02d}/{arm}.npz')

def reference(d):
    dest = O / 'reference244'
    dest.mkdir(exist_ok=True)
    if (dest / 'COMPLETE.json').exists():
        return
    tr = np.asarray(m.INDEX[0, 60]['targets']['SAHZU']['pool'])
    te = np.setdiff1d(np.flatnonzero(d['centers'] == 'SAHZU'), tr)
    assert len(tr) == 60 and len(te) == 244
    m.q.separate(d, tr, te)
    seed = 1000
    sp = dict(pool=tr, test=te, positions=m.q.positions(d, tr, te, seed))
    item = dict(rep=0, seed=seed, sources={ct: np.flatnonzero(d['centers'] == ct).tolist() for ct in ['SAHZU', 'Huzhou', 'Hubei']}, targets={'SAHZU': sp})
    m.q.f.activate(item, d)
    models = r.suite.numerical_models()
    rows = []
    policies = {}
    four = []
    for arm in m.q.ARMS:
        z, au = m.bundle(d, item, arm, 900)
        rr, pol, acts, cc = m.finish_bundle(d, z, 900)
        pp, raw = m.ad.primary_four(d, models, arm, sp, z['prediction'])
        four.append(pp)
        rows.extend((dict(x, arm=arm) for x in rr))
        policies[arm] = pol
        np.savez_compressed(dest / (arm + '.npz'), **z, prediction_four=pp, truth_four=d['medical'][te], source_prediction_four=raw, **{'action_' + k.replace(' ', '_'): v for k, v in acts.items()})
    y = d['medical'][te, 2]
    targets = np.linspace(y.min(), y.max(), 10)
    selected = []
    for value in targets:
        idx = next((int(i) for i in np.lexsort((te, abs(y - value))) if int(i) not in selected))
        selected.append(idx)
    selected = np.array(selected)
    chosen = te[selected]
    v = np.asarray(four)[:, selected, :]
    R, K, A = (v[..., 0], v[..., 1], v[..., 2])
    assert np.all(K > 0) and np.all(A > 20)
    beta = K / np.log((A - 2) / (A - 20))
    tau = R + beta * np.log1p(-2 / A)
    t = np.arange(0, 2701, 5) / 60
    assert np.all(tau >= 0) and np.all(beta > 0)
    curves = A[..., None] * -np.expm1(-np.maximum(t - tau[..., None], 0) / beta[..., None])
    np.testing.assert_allclose(A * -np.expm1(-(R - tau) / beta), 2, atol=1e-10)
    np.testing.assert_allclose(A * -np.expm1(-(R + K - tau) / beta), 20, atol=1e-10)
    tegpath = r.current.ROOT / 'figure2_mapping_20261103/private/PAIRED_SIGNALS.npz'
    teg = m.load(tegpath)
    np.testing.assert_array_equal(teg['ids'], d['ids'][:304])
    with np.load(r.current.ROOT / 'data/CURRENT_UTEG_CURVES.npz') as z:
        ux = z['uteg_voltage'][chosen].copy()
        um = z['observed_mask'][chosen].copy()
    np.savez_compressed(dest / 'TEN_EXAMPLES.npz', rows=chosen, ids=d['ids'][chosen], time_minutes=t, predicted_curves=curves, predicted_readouts=v, reference_readouts=d['medical'][chosen], reference_teg=teg['teg'][chosen], reference_time=teg['teg_time'][chosen], reference_mask=teg['teg_mask'][chosen], uteg=ux, uteg_mask=um, arms=np.array(m.q.ARMS))
    B = d['x'][te, 1]
    coef = np.polyfit(B, y, 1)
    line = np.polyval(coef, B)
    r.write(dest / 'B_MA_ASSOCIATION.json', dict(n=244, slope=coef[0], intercept=coef[1], R2=1 - np.sum((y - line) ** 2) / np.sum((y - y.mean()) ** 2), descriptive_not_predictive=True))
    r.write(dest / 'EXAMPLE_SELECTION.json', dict(rule='Nearest distinct records to ten equally spaced reference-MA targets, ties by protocol row order; no prediction-error selection.', rows=chosen, ids=d['ids'][chosen], targets=targets, reference_MA=y[selected], seed=1000, reconstruction='Existing delayed exponential from predictedR,K,MA; not a separately trained trajectory predictor. Stored measured traces remain unchanged; time grid0–45minutes applies to reconstruction.', paired_teg_source_sha256=r.sha(tegpath)))
    r.write(dest / 'RESULTS.json', rows)
    r.write(dest / 'POLICIES.json', policies)
    r.write(dest / 'SPLIT.json', sp)
    r.write(dest / 'COMPLETE.json', dict(seed=seed, source='All original source records', development=60, test=244, all_four_readouts=True))
    ag.write('Fig2_reference244', rows, ['arm', 'rule'])
    print('REFERENCE244 COMPLETE', flush=True)

def ablations(d):
    rows = []
    checks = {'full': (), 'without_low_risk': ('low_risk',), 'without_high_risk': ('high_risk',), 'without_B_bounds': ('B_bounds',), 'without_normal_score': ('normal_score',), 'without_both_risks': ('low_risk', 'high_risk'), 'without_normal_checks': ('low_risk', 'high_risk', 'B_bounds', 'normal_score')}
    for b in [60, 54]:
        for rep in range(N_REPEATS):
            pol = m.read(O / f'primary/dev{b}/time900/round_{rep:02d}/POLICIES.json')
            for arm in m.q.ARMS:
                z = archive(b, 900, rep, arm)
                pick = pol[arm]['common_B']
                saved = {}
                for name, drop in checks.items():
                    mask = m.apply_policy(d, z, 900, pick, drop=drop)
                    if not drop:
                        np.testing.assert_array_equal(mask, z['action_common_B'])
                    assert np.all(mask | ~z['action_common_B'])
                    rows.append(dict(budget=b, rep=rep, arm=arm, ablation=name, test=e.n.extended_metrics(z['prediction'], d['medical'][z['test'], 2], mask)))
                    saved[name] = mask
                dest = O / f'ablation/dev{b}/round_{rep:02d}'
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / (arm + '.npz'), test=z['test'], **saved)
    ag.write('gate_ablation', rows, ['budget', 'arm', 'ablation'])
    print('ABLATION COMPLETE', len(rows), flush=True)

def capability(d):
    rows = []
    pooled = {}
    curves = []
    for b in [60, 54]:
        for rep in range(N_REPEATS):
            for arm in m.q.ARMS:
                z = {h: archive(b, h, rep, arm) for h in [300, 600, 900]}
                ids = z[300]['test']
                truth = r.state(d['medical'][ids, 2])
                n = len(ids)
                assert n == 220
                for h in [300, 600, 900]:
                    np.testing.assert_array_equal(ids, z[h]['test'])
                    p = z[h]['prediction'].copy()
                    score = z[h]['score_HGB'].copy()
                    if h == 600:
                        use = z[300]['action_HGB'] & ~z[600]['action_HGB']
                        p[use] = z[300]['prediction'][use]
                        score = np.where(use, m.cap.calibrated(z[300], z[300]['score_HGB'], d), m.cap.calibrated(z[600], z[600]['score_HGB'], d))
                    order = np.lexsort((ids, score))
                    pc = r.state(p)[order]
                    tc = truth[order]
                    counts = np.cumsum(np.c_[np.ones(n), pc == tc, (pc == 1) & (tc != 1), tc != 1, (pc != 1) & (tc == 1), tc == 1], axis=0)
                    key = (b, arm, h)
                    pooled[key] = pooled.get(key, np.zeros_like(counts)) + counts
                    for rate in [0.1, 0.2, 0.4]:
                        rows.append(dict(budget=b, rep=rep, arm=arm, time=h, condition='fixed_reporting_rate', level=rate, status='integer_count', test=m.cap.metric(counts[int(np.floor(rate * n)) - 1], n)))
                    for acc in [0.85, 0.9, 0.95]:
                        v, status = m.cap.matched(counts, acc)
                        rows.append(dict(budget=b, rep=rep, arm=arm, time=h, condition='matched_observed_accuracy', level=acc, status=status, test=m.cap.metric(v, n)))
    ag.write('Fig4_HGB_capability', rows, ['budget', 'arm', 'time', 'condition', 'level'])
    result = []
    for (b, arm, h), counts in pooled.items():
        for rate in [0.1, 0.2, 0.4]:
            result.append(dict(budget=b, arm=arm, time=h, condition='fixed_reporting_rate', level=rate, test=m.cap.metric(counts[int(np.floor(rate * 220)) - 1], 22000)))
        for acc in [0.85, 0.9, 0.95]:
            v, status = m.cap.matched(counts, acc)
            result.append(dict(budget=b, arm=arm, time=h, condition='matched_observed_accuracy', level=acc, status=status, test=m.cap.metric(v, 22000)))
        curves.extend((dict(budget=b, arm=arm, time=h, rank=i + 1, **m.cap.metric(v, 22000)) for i, v in enumerate(counts)))
    r.write(ag.S / 'Fig4_HGB_capability_pooled.json', result)
    ag.csvwrite(ag.S / 'Fig4_HGB_rank_curves_pooled.csv', curves)
    r.write(O / 'CAPABILITY_PROTOCOL.json', dict(same_original_HGB_logic=True, fixed_reporting_rates=[0.1, 0.2, 0.4], counts=[22, 44, 88], fixed_accuracy=[0.85, 0.9, 0.95], matching='Observed-accuracy retrospective interpolation, not a deployment rule; retain missing matches.', no_forced_zero_FN=True, no_monotonicity_enforcement=True))
    print('CAPABILITY COMPLETE', len(rows), flush=True)

def sequences(d):
    rows = []
    for b in [60, 54]:
        for rep in range(N_REPEATS):
            for arm in m.q.ARMS:
                z = {h: archive(b, h, rep, arm) for h in [300, 600, 900]}
                truth = d['medical'][z[300]['test'], 2]
                for rule in ['common_B', 'HGB', 'Logistic', 'Boundary', 'B95']:
                    for sched in [[300, 600, 900], [600, 900], [900]]:
                        for mode in ['first_report_locked', 'update_then_15min_current']:
                            pred = z[sched[0]]['prediction'].copy()
                            act = np.zeros(len(truth), bool)
                            for h in sched:
                                now = z[h]['action_' + rule]
                                fresh = now & ~act if mode == 'first_report_locked' else now
                                reset = mode == 'update_then_15min_current' and h == 900
                                if reset:
                                    act = now.copy()
                                    pred = z[h]['prediction'].copy()
                                else:
                                    pred[fresh] = z[h]['prediction'][fresh]
                                    act |= now
                                # First and reset decisions use one complete set of predictions.
                                metrics = e.n.extended_metrics(
                                    pred, truth, act, single_checkpoint=(h == sched[0] or reset))
                                rows.append(dict(budget=b, rep=rep, arm=arm, rule=rule, schedule='-'.join((str(t // 60) for t in sched)), mode=mode, time=h, test=metrics))
    ag.write('time_schedules', rows, ['budget', 'arm', 'rule', 'schedule', 'mode', 'time'])
    print('SEQUENCES COMPLETE', len(rows), flush=True)
