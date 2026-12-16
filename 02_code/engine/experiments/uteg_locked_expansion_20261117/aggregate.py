import experiment as e
import numpy as np
import csv, hashlib
from pathlib import Path
from collections import defaultdict
O = e.O
S = O / 'summary'
S.mkdir(exist_ok=True)

def flatten(x, prefix=''):
    out = {}
    for k, v in x.items():
        key = prefix + k
        if isinstance(v, dict):
            out.update(flatten(v, key + '_'))
        elif not isinstance(v, list):
            out[key] = v
    return out

def csvwrite(path, rows):
    rows = [flatten(x) for x in rows]
    keys = list(dict.fromkeys((k for x in rows for k in x)))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

def summarize(rows, keys):
    bank = defaultdict(list)
    for x in rows:
        bank[tuple((x.get(k) for k in keys))].append(flatten(x.get('test', x)))
    ans = []
    for group, rr in bank.items():
        one = dict(zip(keys, group))
        one['rounds'] = len(rr)
        for name in dict.fromkeys((k for x in rr for k in x)):
            if name in keys or name in ['rep', 'time', 'budget', 'feasible', 'selection_alpha']:
                continue
            values = [x.get(name) for x in rr]
            valid = [float(v) for v in values if v is not None and isinstance(v, (int, float)) and (not isinstance(v, bool)) and np.isfinite(v)]
            if not valid:
                continue
            one[name] = dict(n=len(valid), mean=float(np.mean(valid)), sd=float(np.std(valid, ddof=1)) if len(valid) > 1 else None, min=float(np.min(valid)), max=float(np.max(valid)))
        ans.append(one)
    return ans

def write(name, rows, keys):
    sm = summarize(rows, keys)
    e.r.write(S / (name + '_rounds.json'), rows)
    csvwrite(S / (name + '_rounds.csv'), rows)
    e.r.write(S / (name + '_summary.json'), sm)
    csvwrite(S / (name + '_summary.csv'), sm)
    return sm
