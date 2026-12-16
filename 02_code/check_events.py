"""Cross-check Table 2 against per-record predictions and export each decision once."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

RULES = {"All_report":"All report", "Boundary":"Boundary distance", "Logistic":"Logistic",
         "HGB":"HGB", "common_B":"Class-specific reporting gate"}


def state(ma):
    return np.where(ma < 50, 0, np.where(ma > 70, 2, 1))


def check(data, run, out):
    folder = run / "runtime/experiments/uteg_sahzu_locked_completion_20261118/primary"
    with np.load(data / "analysis_inputs/DATA15_CURRENT.npz", allow_pickle=False) as db:
        reference = db["medical"][:, 2]
        ids, groups = db["ids"], db["groups"]
    with (out / "Table2_repeats.csv").open(encoding="utf-8-sig") as f:
        summary = {(int(r["dev_records"]), int(r["rep"]), r["arm"], r["rule"]):r for r in csv.DictReader(f)}
    if len(summary) != 2000:
        raise ValueError("Missing repeats")
    strata = {(x["budget"], x["rep"]):x["targets"]["SAHZU"] for x in
              json.loads((data / "splits/SAHZU.json").read_text(encoding="utf-8-sig"))}
    dest = out / "individual/Table2_events.csv"
    with dest.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dev_records", "rep", "arm", "record", "reference_MA", "prediction_MA",
                    *[f"released_{v}" for v in RULES.values()]])
        for budget in (60, 54):
            for rep in range(100):
                for arm in ("HZ_to_SA", "HZ+HB_to_SA"):
                    src = folder / f"dev{budget}/time900/round_{rep:02d}/{arm}.npz"
                    with np.load(src, allow_pickle=False) as z:
                        i, pred = z["test"], z["prediction"]
                        masks = [z["action_"+k] for k in RULES]
                    sp = strata[budget, rep]
                    if (not np.array_equal(i, sp["test"]) or len(np.unique(i)) != 220 or
                        len(sp["pool"]) != budget or np.intersect1d(groups[i], groups[sp["pool"]]).size or
                        not np.isfinite(pred).all() or not masks[0].all()):
                        raise ValueError(src)
                    ref = reference[i]
                    u, v = state(ref), state(pred)
                    for release, label in zip(masks, RULES.values()):
                        counts = np.bincount((3*u+v)[release], minlength=9).reshape(3, 3)
                        expected = dict(reported=counts.sum(), correct=counts.trace(),
                                        abnormal_released=counts[[0,2]].sum(), normal_released=counts[1].sum(),
                                        FN_low=counts[0,1], FN_high=counts[2,1], FN=counts[0,1]+counts[2,1],
                                        FP=counts[1,0]+counts[1,2], low_correct=counts[0,0],
                                        normal_correct=counts[1,1], high_correct=counts[2,2])
                        row = summary[budget, rep, arm, label]
                        if not all(int(row[k]) == n for k,n in expected.items()):
                            raise ValueError((src, label, expected, row))
                    for j in range(220):
                        w.writerow([budget, rep, arm, ids[i[j]], ref[j], pred[j], *[int(mask[j]) for mask in masks]])
    print("Checked 88000 predictions and 440000 reporting decisions against Table 2 repeat counts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    check(a.data, a.run, a.out)

