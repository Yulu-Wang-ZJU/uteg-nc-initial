"""Endpoint constraint comparison in the 15-minute SAHZU analysis.

Run alongside run.py after build_inputs.py has produced the private data folder.
Reuses the full 60-record local development pool, the same 100 sets of source
and test records, and all original development folds. The only intervention is
to call the unbounded-in-B predictor instead of its endpoint-limited version.
Every model retains the nonnegative MA limit. Both alternatives repeat the
same development-only gate selection. No individual observations are exported.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from importlib.util import spec_from_file_location, module_from_spec
import math
import multiprocessing
import os
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
SPEC = spec_from_file_location("study_driver", HERE / "run.py")
study = module_from_spec(SPEC)
SPEC.loader.exec_module(study)
import numpy as np

ARMS = ("target_only_SA", "HZ_to_SA", "HZ+HB_to_SA")
VARIANTS = ("With endpoint constraint", "Without endpoint constraint")
METRICS = ("MAE_mm", "R2", "pre_FN", "pre_FP", "pre_FNR_pct", "pre_FPR_pct",
           "pre_accuracy_pct", "reported", "correct", "FN", "FP",
           "abnormal_released", "normal_released", "accuracy_pct",
           "reporting_rate_pct", "FNR_pct", "FPR_pct")
COMP = ("predictions_changed", "states_changed", "decisions_changed")
WINDOW = 900


def init(work):
    study.initialize(work, "parent")


def select(m, d, z):
    # Identical to the two development-only passes of complete.finish_bundle.
    p = z["dev_prediction"]
    y = d["medical"][z["dev_rows"], 2]
    risks = z["dev_risk"]
    x = m.c.feature([], [], WINDOW, "four")[z["dev_rows"], 1]
    scores = {k: z["dev_score_" + k] for k in m.e.a.RULES}
    normal = m.r.state(p) == 1
    if normal.any():
        cap = float(np.quantile(risks[normal, 1], 0.9))
        base = m.e.cal.choose(p, y, risks, np.c_[-x, x], scores, cap)
    else:
        base = dict(feasible=False)
    return m.fit_policy(d, z, WINDOW, base)


def fit_one(m, d, item, arm, predict):
    saved = m.c.predict
    m.c.predict = predict
    try:
        z, _ = m.bundle(d, item, arm, WINDOW)
        policy = select(m, d, z)
        action = m.apply_policy(d, z, WINDOW, policy)
        if item["rep"] == 0:
            _, _, actions, _ = m.finish_bundle(d, z, WINDOW)
            np.testing.assert_array_equal(action, actions["common_B"])
    finally:
        m.c.predict = saved
    return z, action


def timing(work, calls=1000):
    # Fixed first split, single worker. One warm-up, then five repetitions.
    init(work)
    m, d = study.m, study.d
    item = m.INDEX[0, 60]
    res = []
    for i in range(6):
        m.q.f.activate(item, d)
        start = perf_counter_ns()
        z, _ = m.bundle(d, item, ARMS[-1], WINDOW)
        fit_end = perf_counter_ns()
        policy = select(m, d, z)
        selected = perf_counter_ns()
        for _ in range(calls):
            action = m.apply_policy(d, z, WINDOW, policy)
        end = perf_counter_ns()
        assert len(action) == 220
        _, _, actions, _ = m.finish_bundle(d, z, WINDOW)
        np.testing.assert_array_equal(action, actions["common_B"])
        if i:
            res.append(dict(run=i, split_index=0, development_n=60,
                            test_n=220, applications_per_run=calls,
                            fitting_and_scoring_s=(fit_end-start)/1e9,
                            rule_selection_s=(selected-fit_end)/1e9,
                            application_ms_per_batch=(end-selected)/(calls*1e6)))
    return res


def compare(rep):
    m, d = study.m, study.d
    item = m.INDEX[rep, 60]
    sp = item["targets"]["SAHZU"]
    training, test = np.asarray(sp["pool"]), np.asarray(sp["test"])
    assert len(training) == 60 and len(test) == 220
    m.q.separate(d, training, test)
    for part in sp["positions"]:
        m.q.separate(d, part["A"], part["B"])
        for sub in part["inner"]:
            m.q.separate(d, sub["T"], sub["V"])
    B = m.c.feature([], [], WINDOW, "B")[:, 0]
    below = B[test] < B[training].min()
    above = B[test] > B[training].max()
    truth = d["medical"][test, 2]
    assert np.array_equal(np.bincount(m.r.state(truth), minlength=3), [7, 187, 26])
    m.q.f.activate(item, d)
    protected = m.c.predict
    original = m.e.cal.support.original_predict
    assert protected is not original
    rows = []
    for arm in ARMS:
        alt = []
        for label, predict in zip(VARIANTS, (protected, original)):
            z, mask = fit_one(m, d, item, arm, predict)
            np.testing.assert_array_equal(test, z["test"])
            pred = z["prediction"]
            alt.append((pred, mask))
            pre = m.r.metrics(pred, truth, np.ones(len(test), bool))
            post = m.r.metrics(pred, truth, mask)
            pct = lambda x: float("nan") if x is None else x * 100
            row = dict(rep=rep, arm=arm, variant=label, development_n=60,
                       test_n=220, below_training_range=int(below.sum()),
                       above_training_range=int(above.sum()), MAE_mm=pre["MAE"],
                       R2=pre["R2"], pre_FN=pre["FN"], pre_FP=pre["FP"],
                       pre_FNR_pct=pct(pre["FNR"]), pre_FPR_pct=pct(pre["FPR"]),
                       pre_accuracy_pct=pct(pre["accuracy"]))
            row.update({k: post[k] for k in ("reported", "correct", "FN", "FP",
                                            "abnormal_released", "normal_released")})
            row.update({k+"_pct": pct(post[k]) for k in ("accuracy", "reporting_rate", "FNR", "FPR")})
            rows.append(row)
        (p, a), (q, b) = alt
        changed = abs(p - q) > 1e-9
        assert not np.any(changed & ~(below | above))
        assert np.all(p[below] <= q[below] + 1e-9)
        assert np.all(p[above] >= q[above] - 1e-9)
        for row in rows[-2:]:
            row.update(predictions_changed=int(changed.sum()),
                       states_changed=int((m.r.state(p) != m.r.state(q)).sum()),
                       decisions_changed=int((a != b).sum()))
    print("Completed paired repeat", rep+1, flush=True)
    return rows


def summarize(rows):
    result = []
    for arm in ARMS:
        for variant in VARIANTS:
            data = [r for r in rows if r["arm"] == arm and r["variant"] == variant]
            assert [q["rep"] for q in data] == list(range(len(rows)//6))
            row = dict(arm=arm, variant=variant, repeats=len(data))
            for name in METRICS:
                values = [q[name] for q in data if math.isfinite(q[name])]
                row[name+"_mean"] = mean(values) if values else None
                row[name+"_sd"] = stdev(values) if len(values)>1 else None
                if len(values) != len(data):
                    row[name+"_valid_repeats"] = len(values)
            for name in ("pre_FN", "pre_FP", "FN", "FP", "abnormal_released",
                         "normal_released", "below_training_range", "above_training_range", *COMP):
                row[name+"_events"] = sum(q[name] for q in data)
            row["repeats_with_FN"] = sum(q["FN"] > 0 for q in data)
            result.append(row)
    return result


def save(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def validate(rows, summary, reference):
    with (reference / "Table2_repeats.csv").open(encoding="utf-8-sig", newline="") as f:
        table = {(r["arm"], int(r["rep"]), r["rule"]): r for r in csv.DictReader(f)
                 if int(r["dev_records"]) == 60}
    for row in rows:
        if row["arm"] == ARMS[0] or row["variant"] != VARIANTS[0]:
            continue
        key = (row["arm"], row["rep"])
        before = table[(*key, "All report")]
        after = table[(*key, "Class-specific reporting gate")]
        for k, col in (("pre_FN", "FN"), ("pre_FP", "FP"), ("MAE_mm", "MAE"), ("R2", "R2")):
            assert math.isclose(row[k], float(before[col]), abs_tol=1e-9, rel_tol=0), (key, k)
        for k in ("reported", "correct", "FN", "FP", "abnormal_released", "normal_released"):
            assert row[k] == int(after[k]), (key, k)
    if len(rows) == 600:
        with (reference / "Supplement_reporting_by_time.csv").open(encoding="utf-8-sig", newline="") as f:
            all_arms = {(r["arm"], r["rule"]): r for r in csv.DictReader(f)
                        if int(r["budget"]) == 60 and int(r["time_min"]) == 15}
        for row in summary:
            if row["variant"] != VARIANTS[0]:
                continue
            before = all_arms[row["arm"], "All report"]
            after = all_arms[row["arm"], "Class-specific reporting gate"]
            for stat in ("mean", "sd"):
                for k in ("accuracy", "reporting_rate", "FNR", "FPR"):
                    assert math.isclose(row[k+"_pct_"+stat], float(after[k+"_"+stat+"_pct"]),
                                        rel_tol=0, abs_tol=1e-9), (row["arm"], k)
                for k in ("MAE", "R2", "FN", "FP"):
                    label = dict(MAE="MAE_mm", R2="R2", FN="pre_FN", FP="pre_FP")[k]
                    assert math.isclose(row[label+"_"+stat], float(before[k+"_"+stat]),
                                        rel_tol=0, abs_tol=1e-9), (row["arm"], k)
    print("Endpoint control matches published comparison tables.", flush=True)


def main():
    if not __debug__:
        raise ValueError("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "reference", "work", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    if args.workers < 1 or work.exists() or out.exists() or work == out:
        parser.error("Set positive workers and use separate, new output paths.")
    study.prepare(args.data.resolve(), work)
    reps = 1 if args.smoke else 100
    if args.workers == 1 or args.smoke:
        init(work)
        rows = [row for i in range(reps) for row in compare(i)]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=init, initargs=(work,)) as pool:
            rows = [row for sample in pool.map(compare, range(reps)) for row in sample]
    summary = summarize(rows)
    validate(rows, summary, args.reference)
    out.mkdir(parents=True)
    save(out / "Endpoint_ablation_repeats.csv", rows)
    save(out / "Endpoint_ablation_summary.csv", summary)
    if not args.smoke:
        save(out / "Current_gate_timing.csv", timing(work))
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
