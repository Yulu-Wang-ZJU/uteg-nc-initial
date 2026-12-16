"""Exploratory 15-minute gate comparisons and first-report destinations.

Use --work WORK --out NEW_DIRECTORY after reproduce.py. WORK contains the
controlled analysis inputs and cached predictions. Only the --work mode
requires NumPy. Use --check DIRECTORY to verify the released aggregate tables
without reading any individual records. These exploratory comparisons reuse
previously examined cohorts and do not provide prospective validation.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

MODES = ('full_local', 'sampled90')
ARMS = ('HZ_to_SA', 'HB_to_SA', 'HZ+HB_to_SA',
        'SA_to_HZ', 'HB_to_HZ', 'SA+HB_to_HZ',
        'SA_to_HB', 'HZ_to_HB', 'SA+HZ_to_HB')
CENTRES = {'SA': 'SAHZU', 'HZ': 'Huzhou', 'HB': 'Hubei'}
PRIMARY = ('HZ_to_SA', 'HZ+HB_to_SA')
H_RULES = ('original', 'Q90', 'Q75', 'LOO90', 'LOO95', 'LowMax')
POLICY = {'SA': 'SA_high_low_Q90', 'HZ': 'HZ_Q90_LOO95', 'HB': 'HB_existing_high_Q90'}
SCORES = ('HGB', 'Logistic', 'Boundary')
RATES = ('accuracy', 'reporting_rate', 'FNR', 'FPR')
TOTALS = ('FN', 'FN_low', 'FN_high', 'FP', 'opposite', 'correct', 'reported',
          'abnormal_released', 'abnormal_total', 'withheld_abnormal',
          'normal_correct', 'low_correct', 'high_correct')
MOVES = ('first_fn', 'first_abnormal', 'fn_to_correct', 'fn_to_fn',
         'fn_to_opposite', 'fn_to_withheld', 'new_fn', 'final_fn', 'final_abnormal')


def require(ok, what):
    if not ok:
        raise ValueError('Check study inputs or analysis: ' + str(what))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def state(ma):
    require(np.isfinite(ma).all(), 'non-finite MA')
    return np.where(ma < 50, 0, np.where(ma > 70, 2, 1))


def gate(scores, rule, threshold):
    if rule == 'All':
        return np.ones(len(scores['HGB']), dtype=bool)
    return np.isfinite(scores[rule]) & (scores[rule] <= threshold)


def candidates(scores, subset):
    """Match the original gate_options ordering, midpoint and tie policy."""
    yield 'All', None
    for name in SCORES:
        values = scores[name][subset]
        values = np.unique(values[np.isfinite(values)])
        for i in range(len(values) - 1, -1, -1):
            value = values[i]
            if i + 1 < len(values):
                midpoint = value + (values[i + 1] - value) / 2
                if midpoint < values[i + 1]:
                    value = midpoint
            yield name, value


def abnormal_gates(pred, truth, scores, normal):
    """Re-select low/high gates using development outcomes only."""
    pc, tc = state(pred), state(truth)
    n_normal = int(normal.sum())
    require(n_normal and not np.any(normal & (tc != 1)), 'development normal releases')
    options = []
    for label in (0, 2):
        bank = []
        for name, threshold in candidates(scores, pc == label):
            action = (pc == label) & gate(scores, name, threshold)
            bank.append(((name, threshold), int(action.sum()),
                         int((action & (tc == label)).sum()), int((action & (tc != 1)).sum())))
        options.append(bank)
    best, pair = None, None
    for low in options[0]:
        for high in options[1]:
            n = n_normal + low[1] + high[1]
            hit = n_normal + low[2] + high[2]
            if low[3] + high[3] == 0 or hit <= 0.8 * n:
                continue
            if best is None or (n, hit / n) > best:
                best, pair = (n, hit / n), (low[0], high[0])
    require(pair is not None, 'no feasible branch for this study repeat')
    return pair


def view(z, b, development):
    pre = 'dev_' if development else ''
    risk = z['dev_risk' if development else 'test_risk']
    amp = b[z['dev_rows' if development else 'test']]
    pred = z[pre + 'prediction']
    require(np.isfinite(amp).all() and np.isfinite(risk).all(), 'invalid inputs')
    require(pred.shape == amp.shape and risk.shape == (len(pred), 2), 'array shapes')
    return pred, amp, risk, {name: z[pre + 'score_' + name] for name in SCORES}


def normal_mask(data, normal):
    pred, amp, risk, scores = data
    limits = normal['limits']
    sel = normal['gate']
    return ((state(pred) == 1) & (risk[:, 1] <= normal['cap_score'])
            & (-amp <= limits['low']) & (amp <= limits['high'])
            & gate(scores, sel['rule'], sel['threshold']))


def line(amp, truth):
    x = np.column_stack([np.ones(len(amp)), amp])
    coeff, _, rank, _ = np.linalg.lstsq(x, truth, rcond=None)
    require(rank == 2 and np.isfinite(coeff).all(), 'auxiliary line')
    return coeff


def estimate(dev, y, groups, policy, centre):
    """No evaluation labels or evaluation features enter this function."""
    pred, amp, risk, scores = dev
    norm = state(pred) == 1
    require(policy['feasible'] and norm.any(), 'original development policy')
    normal = policy['normal']
    require(math.isclose(normal['cap_score'], np.quantile(risk[norm, 1], .9),
                         abs_tol=1e-12), 'high risk cutoff')
    cutoff = np.quantile(risk[norm, 0], .9)
    prior = policy.get('low_guard')
    require((centre == 'SA') == (prior is not None), 'original rule assignment')
    if prior is not None:
        require(math.isclose(cutoff, prior, abs_tol=1e-12), 'low risk cutoff')
        return {}
    accepted = normal_mask(dev, normal) & (risk[:, 0] <= cutoff)
    choice = dict(cutoff=cutoff, pair=abnormal_gates(pred, y, scores, accepted))
    if centre == 'HZ':
        require(not (y > 70).any() and normal['cap_score'] == 1, 'Huzhou high risk')
        # Groupwise cross-fitted overestimation, in mm. The local fit is
        # auxiliary; its predictions do not replace the primary MA output.
        error = np.empty(len(y))
        for group in np.unique(groups):
            left = groups == group
            intercept, slope = line(amp[~left], y[~left])
            error[left] = intercept + slope * amp[left] - y[left]
        choice.update(cap75=np.quantile(risk[norm, 0], .75), fit=line(amp, y),
                      margins=dict(LOO90=max(0., np.quantile(error, .90)),
                                   LOO95=max(0., np.quantile(error, .95)),
                                   LowMax=max(0., max(error[y < 50]))))
    return choice


def decide(data, policy, choice):
    """The returned masks are determined before looking up the test outcomes."""
    pred, amp, risk, scores = data
    pc = state(pred)
    normal = normal_mask(data, policy['normal'])
    orig = normal.copy()
    if 'low_guard' in policy:
        orig &= risk[:, 0] <= policy['low_guard']
    for label, key in ((0, 'low_gate'), (2, 'high_gate')):
        g = policy['abnormal'][key]
        orig |= (pc == label) & gate(scores, g['rule'], g['threshold'])
    masks = {'original': orig}
    if choice:
        ref = normal & (risk[:, 0] <= choice['cutoff'])
        for label, g in zip((0, 2), choice['pair']):
            ref |= (pc == label) & gate(scores, *g)
        masks['Q90'] = ref
        if 'fit' in choice:
            masks['Q75'] = ref & ((pc != 1) | (risk[:, 0] <= choice['cap75']))
            intercept, slope = choice['fit']
            ma = intercept + slope * amp
            for name, value in choice['margins'].items():
                masks[name] = ref & ((pc != 1) | (ma - value > 50))
    return masks


def rates(d):
    values = [('correct', 'reported'), ('reported', 'n'), ('FN', 'abnormal_released'),
              ('FP', 'normal_released')]
    require(all(d[b] > 0 for _, b in values), 'empty denominator in study release')
    return {k + '_pct': 100 * d[a] / d[b] for k, (a, b) in zip(RATES, values)}


def metrics(y, pred, selected):
    t, u = state(y), state(pred)
    cm = np.bincount((3 * t + u)[selected], minlength=9).reshape(3, 3)
    ab = int(cm[[0, 2]].sum())
    n_ab = int((t != 1).sum())
    d = dict(n=len(y), reported=int(selected.sum()), correct=int(cm.trace()),
             abnormal_total=n_ab, abnormal_released=ab, withheld_abnormal=n_ab - ab,
             normal_released=int(cm[1].sum()), low_correct=int(cm[0, 0]),
             normal_correct=int(cm[1, 1]), high_correct=int(cm[2, 2]),
             FN=int(cm[0, 1] + cm[2, 1]), FN_low=int(cm[0, 1]), FN_high=int(cm[2, 1]),
             FP=int(cm[1, 0] + cm[1, 2]), opposite=int(cm[2, 0] + cm[0, 2]))
    return {**d, **rates(d)}


def validate(tr, te, db, pool, target, expected):
    n = len(db['medical'])
    for ids in (tr, te):
        require(len(ids) == len(set(ids)) and ids.min() >= 0 and ids.max() < n, 'indices')
        require((db['centers'][ids] == target).all(), 'wrong target centre')
    require(set(tr) == set(expected['pool']) and set(te) == set(expected['test']), 'split')
    require(set(tr) <= set(pool['pool_full']) and set(te) <= set(pool['test']), 'pools')
    require(not set(db['groups'][tr]) & set(db['groups'][te]), 'group overlap')


def first_to_final(root, arm, i, budget, ids, truth, final):
    earlier = []
    for seconds in (300, 600):
        folder = root / 'primary' / f'dev{budget}' / f'time{seconds}' / f'round_{i:02d}'
        with np.load(folder / (arm + '.npz'), allow_pickle=False) as z:
            np.testing.assert_array_equal(ids, z['test'])
            earlier.append(np.where(z['action_common_B'], state(z['prediction']), -1))
    first = np.where(earlier[0] >= 0, earlier[0], np.where(earlier[1] >= 0, earlier[1], final))
    t = state(truth)
    ab = t != 1
    fn = ab & (first == 1)
    end = ab & (final == 1)
    return dict(budget=budget, arm=arm, rep=i, first_fn=int(fn.sum()),
                first_abnormal=int((ab & (first >= 0)).sum()),
                fn_to_correct=int((fn & (final == t)).sum()), fn_to_fn=int((fn & end).sum()),
                fn_to_opposite=int((fn & (final >= 0) & (final != 1) & (final != t)).sum()),
                fn_to_withheld=int((fn & (final < 0)).sum()), new_fn=int((~fn & end).sum()),
                final_fn=int(end.sum()), final_abnormal=int((ab & (final >= 0)).sum()))


def grouped(items, keys):
    bank = defaultdict(list)
    for r in items:
        bank[tuple(r[k] for k in keys)].append(r)
    for key, records in bank.items():
        require(sorted(r['rep'] for r in records) == list(range(100)), ('repeats', key))
        yield key, records


def summary(items):
    rows = []
    for (mode, arm, rule), rr in grouped(items, ['mode', 'arm', 'rule']):
        o = dict(mode=mode, arm=arm, rule=rule, dev_n=rr[0]['dev_n'], test_n=rr[0]['n'], repeats=len(rr))
        for k in RATES:
            vals = [x[k + '_pct'] for x in rr]
            o[k + '_mean_pct'] = mean(vals)
            o[k + '_sd_pct'] = stdev(vals)
        for k in TOTALS:
            o[k] = sum(x[k] for x in rr)
        o['zero_FN_rounds'] = sum(x['FN'] == 0 for x in rr)
        o['accuracy_gt80_rounds'] = sum(5 * x['correct'] > 4 * x['reported'] for x in rr)
        o['rate_gt80_rounds'] = sum(5 * x['reported'] > 4 * x['n'] for x in rr)
        o['min_correct_normal'] = min(x['normal_correct'] for x in rr)
        o['min_abnormal_released'] = min(x['abnormal_released'] for x in rr)
        o['meets_all'] = (o['FN'] == 0 and o['accuracy_mean_pct'] > 80 and o['reporting_rate_mean_pct'] > 80)
        rows.append(o)
    return rows


def first_summary(items):
    rows = []
    for (budget, arm), rr in grouped(items, ['budget', 'arm']):
        rows.append(dict(budget=budget, arm=arm, **{k: sum(x[k] for x in rr) for k in MOVES}))
    return rows


def write(out, name, data):
    with (out / (name + '.csv')).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def replay(work, out):
    import numpy as _np
    global np
    np = _np
    require(not out.exists() and not out.is_relative_to(work), 'use a new output outside WORK')
    prepared = work / 'data'
    meta = read_json(prepared / 'inputs.json')
    names = {Path(f).name for f in meta['source_sha256'] if f.lower().endswith('.csv')}
    expected = {'U-TEG_' + s + '_第二版处理曲线_舍入值.csv' for s in ('浙二', '湖州', '湖北')}
    expected.update(('TEG_逐点曲线_399条.csv', 'TEG_导出参数_79条.csv', 'training_metadata.csv'))
    require(names == expected and meta['n_rows'] == 478 and meta['converged'] == [478] * 3, 'manifest')
    with np.load(prepared / 'analysis_inputs' / 'DATA15_CURRENT.npz', allow_pickle=False) as fh:
        db = {key: fh[key] for key in ('x', 'medical', 'groups', 'centers')}
    require(len(db['medical']) == 478, 'analysis data')
    splits = prepared / 'splits'
    pools = read_json(splits / 'ROLE_FREEZE.json')['roles']
    ext = read_json(splits / 'external.json')
    sa = {(r['rep'], r['budget']): r for r in read_json(splits / 'SAHZU.json')}
    require(len(sa) == 200 and len(ext) == 100, 'sampling plan')
    # The revised 60/244 SAHZU assignments live in SAHZU.json. The site-role
    # file remains authoritative for the original Huzhou/Hubei pools only.
    sa_dev = set(sa[0, 60]['targets']['SAHZU']['pool'])
    sa_test = set()
    for (_, budget), item in sa.items():
        target = item['targets']['SAHZU']
        require(len(set(target['pool'])) == budget and set(target['pool']) <= sa_dev, 'SAHZU development')
        sa_test.update(target['test'])
    require(len(sa_dev) == 60 and len(sa_test) == 244, 'SAHZU pools')
    pools['SAHZU'] = dict(pool_full=sorted(sa_dev), test=sorted(sa_test))
    for role in pools.values():
        require(not set(db['groups'][role['pool_full']]) & set(db['groups'][role['test']]), 'overlap')
    runs = [work / d for d in ('run', 'run1') if (work / d / 'runtime').is_dir()]
    require(len(runs) == 1, 'expected one completed computational run')
    root = runs[0] / 'runtime/experiments/uteg_sahzu_locked_completion_20261118'
    amp = db['x'][:, 1]
    y = db['medical'][:, 2]
    datasets = {'Additional_gate': [], 'Huzhou_gate': [], 'Hubei_low_check': []}
    transitions, margins = [], []
    for i in range(100):
        folder = root / 'nine' / f'round_{i:02d}'
        policies = read_json(folder / 'POLICIES.json')
        require(ext[i]['rep'] == i, 'repeat key')
        for mode in MODES:
            full = mode == 'full_local'
            for arm in ARMS:
                centre = arm.split('_to_')[1]
                target = CENTRES[centre]
                expected = dict((sa[i, 60 if full else 54] if centre == 'SA' else ext[i])['targets'][target])
                if full:
                    expected['pool'] = pools[target]['pool_full']
                key = mode + '_' + arm
                policy = policies[key]['common_B']
                with np.load(folder / (key + '.npz'), allow_pickle=False) as z:
                    tr, te = z['dev_rows'], z['test']
                    validate(tr, te, db, pools[target], target, expected)
                    dev = view(z, amp, True)
                    choice = estimate(dev, y[tr], db['groups'][tr], policy, centre)
                    data = view(z, amp, False)
                    masks = decide(data, policy, choice)
                    np.testing.assert_array_equal(masks['original'], z['action_common_B'])
                # All decisions are now fixed. Test outcomes enter only the counts.
                pred, truth = data[0], y[te]
                tag = dict(mode=mode, arm=arm, rep=i, dev_n=len(tr))
                selected = masks['LOO95'] if centre == 'HZ' else masks['original']
                datasets['Additional_gate'].append(dict(**tag, rule=POLICY[centre],
                                                       **metrics(truth, pred, selected)))
                if centre == 'HZ':
                    for rule in H_RULES:
                        datasets['Huzhou_gate'].append(dict(**tag, rule=rule,
                                                            **metrics(truth, pred, masks[rule])))
                    intercept, slope = choice['fit']
                    require(slope > 0, 'Huzhou auxiliary slope')
                    margins.append(dict(**tag, dev_low=int((y[tr] < 50).sum()),
                                        **{k + '_mm': v for k, v in choice['margins'].items()},
                                        **{k + '_V': (50 + v - intercept) / slope
                                           for k, v in choice['margins'].items()}))
                elif centre == 'HB':
                    datasets['Hubei_low_check'].append(dict(**tag, rule='HB_high_low_Q90',
                                                             **metrics(truth, pred, masks['Q90'])))
                elif arm in PRIMARY:
                    final = np.where(selected, state(pred), -1)
                    transitions.append(first_to_final(root, arm, i, len(tr), te, truth, final))
        if (i + 1) % 20 == 0:
            print(f'Checked {i+1}/100 repeats.', flush=True)
    out.mkdir(parents=True)
    for name, rr in datasets.items():
        rr.sort(key=lambda r: (MODES.index(r['mode']), ARMS.index(r['arm']), r['rep']))
        write(out, name + '_repeats', rr)
        write(out, name + '_summary', summary(rr))
    transitions.sort(key=lambda r: (-r['budget'], r['rep'], PRIMARY.index(r['arm'])))
    write(out, 'First_report_destinations', first_summary(transitions))
    write(out, 'First_report_destinations_repeats', transitions)
    write(out, 'Huzhou_gate_margins', margins)

def read_table(folder, stem):
    def parse(key, v):
        if key in ('mode', 'arm', 'rule'):
            return v
        if key == 'meets_all':
            require(v in ('True', 'False'), key)
            return v == 'True'
        if key.endswith(('_pct', '_mm', '_V')):
            require(math.isfinite(float(v)), key)
            return float(v)
        return int(v)
    with (folder / (stem + '.csv')).open(encoding='utf-8-sig', newline='') as fh:
        return [{k: parse(k, v) for k, v in row.items()} for row in csv.DictReader(fh)]


def index(rows, keys):
    block = {tuple(row[k] for k in keys): row for row in rows}
    require(len(block) == len(rows), 'duplicate keys')
    return block


def match(rebuilt, table, key):
    a, b = index(rebuilt, key), index(table, key)
    require(a.keys() == b.keys(), 'group keys')
    for keys, row in a.items():
        require(row.keys() == b[keys].keys(), 'fields')
        for name, value in row.items():
            other = b[keys][name]
            require(math.isclose(value, other, rel_tol=0, abs_tol=1e-9)
                    if isinstance(value, float) else value == other, (keys, name))


def check(out):
    """Verify aggregates; individual decisions and calibration require controlled data."""
    results = {}
    for name, expected in (
        ('Additional_gate', {(a, POLICY[a[-2:]]) for a in ARMS}),
        ('Huzhou_gate', {(a, r) for a in ARMS[3:6] for r in H_RULES}),
        ('Hubei_low_check', {(a, 'HB_high_low_Q90') for a in ARMS[6:]})
    ):
        rows = read_table(out, name + '_repeats')
        require({(x['mode'], x['arm'], x['rule']) for x in rows} ==
                {(m, a, k) for a, k in expected for m in MODES}, name + ' design')
        for x in rows:
            centre = x['arm'][-2:]
            require(x['dev_n'] == ((60 if centre == 'SA' else 40)
                                     if x['mode'] == 'full_local' else (54 if centre == 'SA' else 36)),
                    'development size')
            require(x['n'] == {'SA': 220, 'HZ': 50, 'HB': 35}[centre], 'test size')
            require(x['abnormal_total'] == {'SA': 33, 'HZ': 15, 'HB': 21}[centre], 'abnormal count')
            require(all(x[k] >= 0 for k in TOTALS), 'negative count')
            require(x['FN'] == x['FN_low'] + x['FN_high'], 'FN')
            require(x['reported'] == x['correct'] + x['FN'] + x['FP'] + x['opposite'] <= x['n'], 'reported')
            require(x['normal_released'] == x['normal_correct'] + x['FP'] <= x['n'] - x['abnormal_total'], 'normal')
            require(x['correct'] == x['low_correct'] + x['normal_correct'] + x['high_correct'], 'correct')
            require(x['reported'] == x['normal_released'] + x['abnormal_released'], 'reports')
            require(x['abnormal_released'] + x['withheld_abnormal'] == x['abnormal_total'], 'abnormal')
            for k, val in rates(x).items():
                require(math.isclose(val, x[k], rel_tol=0, abs_tol=1e-9), k)
        match(summary(rows), read_table(out, name + '_summary'), ['mode', 'arm', 'rule'])
        results[name] = index(rows, ('mode', 'arm', 'rep', 'rule'))
        print('Checked', name, len(rows), 'repeat rows and all summaries.')
    base = results['Additional_gate']
    hz = results['Huzhou_gate']
    cut = index(read_table(out, 'Huzhou_gate_margins'), ['mode', 'arm', 'rep'])
    require(len(cut) == 600, 'margin rows')
    for (mode, arm, rep, rule), item in hz.items():
        ref = hz[mode, arm, rep, 'Q90']
        if rule == 'LOO95':
            fixed = base[mode, arm, rep, POLICY['HZ']]
            require(all(fixed[k] == item[k] for k in TOTALS), 'Huzhou decisions')
            d = cut[mode, arm, rep]
            require(d['dev_n'] == item['dev_n'] and 0 < d['dev_low'] < d['dev_n'] and
                    0 <= d['LOO90_mm'] <= d['LOO95_mm'] and d['LowMax_mm'] >= 0, 'margins')
        if rule in H_RULES[2:]:
            require(item['reported'] <= ref['reported'] and item['FN'] <= ref['FN'] and
                    item['normal_correct'] <= ref['normal_correct'] and
                    all(item[k] == ref[k] for k in ('low_correct', 'high_correct', 'FP', 'opposite')),
                    'unchanged abnormal predictions')
    records = read_table(out, 'First_report_destinations_repeats')
    require(len(records) == 400 and {(x['budget'], x['arm']) for x in records} ==
            {(n, arm) for n in (60, 54) for arm in PRIMARY}, 'first report design')
    for x in records:
        require(all(x[k] >= 0 for k in MOVES), 'negative transitions')
        require(x['first_fn'] == sum(x[k] for k in MOVES if k.startswith('fn_to_'))
                and x['first_fn'] <= x['first_abnormal'] <= 33, 'first FN count')
        require(x['final_fn'] == x['new_fn'] + x['fn_to_fn'], 'new FN count')
        ref = base[MODES[x['budget'] == 54], x['arm'], x['rep'], POLICY['SA']]
        require(x['final_fn'] == ref['FN'] and x['final_abnormal'] == ref['abnormal_released'],
                'final report check')
    match(first_summary(records), read_table(out, 'First_report_destinations'), ['budget', 'arm'])
    print('Checked 600 Huzhou margin rows and 400 first-report transitions across four groups.')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--work', type=Path, help='controlled reproduction work directory')
    mode.add_argument('--check', type=Path, help='directory with the nine exploratory CSVs')
    ap.add_argument('--out', type=Path, help='new output directory for --work')
    args = ap.parse_args()
    if (args.work is None) != (args.out is None):
        ap.error('--out is required only with --work')
    if args.work:
        replay(args.work.resolve(), args.out.resolve())
    check(args.check or args.out)
