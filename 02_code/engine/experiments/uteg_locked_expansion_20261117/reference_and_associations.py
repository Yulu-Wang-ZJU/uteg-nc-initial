import experiment as e
import additional as ad
import aggregate as ag
import numpy as np
import pandas as pd
import copy
r = e.r
O = e.O

def associations(d):
    boundary = []
    early = []
    path = r.current.ROOT / 'data/CURRENT_UTEG_CURVES.npz'
    with np.load(path, allow_pickle=False) as zz:
        np.testing.assert_array_equal(zz['ids'], d['ids'])
        x = zz['uteg_voltage'][:, :300]
        mask = zz['observed_mask'][:, :300]
    growth = np.full(len(d['medical']), np.nan)
    for i, (xx, mm) in enumerate(zip(x, mask)):
        obs = xx[mm]
        span = np.percentile(obs, 95) - np.percentile(obs, 5)
        if len(obs) >= 60 and span > 0:
            growth[i] = (np.median(obs[-30:]) - np.median(obs[-60:-30])) / span
    for budget in [54, 60]:
        for rep in range(N_REPEATS):
            for arm in e.ARMS:
                for h in [300, 900]:
                    with np.load(O / f'primary/dev{budget}/time{h}/round_{rep:02d}/{arm}.npz') as z:
                        idx = z['test']
                        y = d['medical'][idx, 2]
                        wrong = r.state(z['prediction']) != r.state(y)
                        distance = np.minimum(abs(y - 50), abs(y - 70))
                        base = dict(budget=budget, rep=rep, arm=arm)
                        if h == 900:
                            boundary.append(dict(**base, errors=int(wrong.sum()), **{f'within_{t}mm': int(np.sum(wrong & (distance <= t))) for t in [2, 3, 5]}, fraction_within_3mm=float(np.mean(distance[wrong] <= 3)) if wrong.any() else None))
                            continue
                        normal = r.state(y) == 1
                        assert np.isfinite(growth[idx][normal]).all()
                        bands = pd.qcut(growth[idx][normal], 3, labels=False)
                        groups = np.full(len(y), -1)
                        groups[normal] = bands
                        for rule in ['common_B', 'HGB']:
                            act = z['action_' + rule]
                            for b, name in enumerate(['Lower', 'Middle', 'Upper']):
                                keep = groups == b
                                n = int(keep.sum())
                                early.append(dict(**base, rule=rule, growth_third=name, records=n, errors=int(wrong[keep].sum()), withheld=int((~act[keep]).sum()), error_rate=float(wrong[keep].mean()), withheld_rate=float((~act[keep]).mean())))
    ag.write('boundary_associations', boundary, ['budget', 'arm'])
    ag.write('early_growth_associations', early, ['budget', 'arm', 'rule', 'growth_third'])
    r.write(O / 'ASSOCIATION_PROTOCOL.json', dict(source_sha256=r.sha(path), same_growth_formula=True, strata='Within each real test subset, reference-normal records divided into thirds; descriptive only, no gate training or selection.', point='Retains new fixed gate and original HGB separately; no causal mechanism claim.', internal301='15-minute boundary summaries can be computed from internal301; no new5-minute internal nested run claimed.'))
