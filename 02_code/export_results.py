"""Export aggregate U-TEG tables from fitted experiments.

Run python export_results.py RERUN_ROOT RESULTS_DIR [--smoke].
The default requires 100 repeats. Smoke exports repeat zero, leaving sample
standard deviations blank. All repeats are retained. A zero denominator
leaves the corresponding rate blank. Each summary counts the repeats with
a defined value for that metric. Counts across repeats are evaluation events.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ARMS = ("HZ_to_SA", "HZ+HB_to_SA")
RULES = {
    "All report": "All report", "Boundary": "Boundary distance",
    "Logistic": "Logistic", "HGB": "HGB", "common_B": "Class-specific reporting gate",
}
METHODS = {
    "RIDGE-10": "Ridge", "KRR-1": "Kernel Ridge", "PLS-2": "Partial least squares",
    "SVR-1": "Support-vector regression", "MLP-8": "Multilayer perceptron",
    "TT-SMALL": "TabTransformer",
}
MAES = ("R_MAE", "K_MAE", "MA_MAE", "angle_MAE")
RATES = ("accuracy", "reporting_rate", "FNR", "FPR")
PERCENT = {*RATES, "low_recall", "normal_recall", "high_recall",
           "error_rate", "withheld_rate", "fraction_within_3mm"}
REPORT = (*RATES, "FN", "FP", "abnormal_released", "normal_released",
          "reported", "correct", "MAE", "RMSE", "R2", "low_recall", "high_recall")
TABLE2 = (*RATES, "FN_low", "FN_high", "low_correct", "high_correct")
CLASSES = ("low", "normal", "high")


def load(path):
    with path.open(encoding="utf-8-sig") as source:
        return json.load(source)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_rates(test):
    """Distinguish an undefined rate from a missing or inconsistent measurement."""
    for metric, num, den in (("accuracy", "correct", "reported"),
                             ("reporting_rate", "reported", "n"),
                             ("FNR", "FN", "abnormal_released"),
                             ("FPR", "FP", "normal_released")):
        numerator, denominator = test[num], test[den]
        check(0 <= numerator <= denominator, f"Invalid counts for {metric}")
        value = test[metric]
        if denominator:
            check(value is not None and math.isclose(value, numerator / denominator),
                  f"Missing or inconsistent {metric} with a positive denominator")
        else:
            check(value is None, f"Undefined {metric} must remain blank")


def rounds(folder, n, filename="RESULTS.json"):
    for rep in range(n):
        file = folder / f"round_{rep:02d}" / filename
        for row in load(file):
            check(row["rep"] == rep, f"Wrong repeat in {file}")
            yield row


def groups(rows, keys, n, expected):
    """Reject missing or duplicated repeats, including missing whole groups."""
    bins = defaultdict(list)
    for row in rows:
        if n == 1 and row["rep"] != 0:
            continue
        bins[tuple(row[k] for k in keys)].append(row)
    check(len(bins) == expected, f"Expected {expected} groups for {keys}, found {len(bins)}")
    for key, items in bins.items():
        items.sort(key=lambda r: r["rep"])
        check([row["rep"] for row in items] == list(range(n)), f"Incomplete repeats for {key}")
    return bins


def stats(values, scale=1):
    v = [x for x in values if x is not None and math.isfinite(x)]
    if not v:
        return None, None, 0
    avg = math.fsum(v) / len(v)
    sd = math.sqrt(math.fsum((x - avg) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
    return avg * scale, sd * scale if sd is not None else None, len(v)


def summarize(items, metrics, *, valid=True):
    result = {}
    for metric in metrics:
        pct = metric in PERCENT
        avg, sd, count = stats((r[metric] for r in items), 100 if pct else 1)
        suffix = "_pct" if pct else ""
        result[metric + "_mean" + suffix] = avg
        result[metric + "_sd" + suffix] = sd
        if valid:
            result[metric + "_valid_n"] = count
        else:
            check(count == len(items), f"Missing observations for {metric}")
    return result


def label(key, value):
    if key == "rule":
        return RULES.get(value, value)
    if key == "method":
        return METHODS.get(value, value)
    return value


def aggregate(rows, keys, n, expected, metrics=REPORT):
    result = []
    for values, batch in groups(rows, keys, n, expected).items():
        info = {k: label(k, v) for k, v in zip(keys, values)}
        if "time" in info:
            info["time_min"] = info.pop("time") // 60
        data = [r.get("test", r) for r in batch]
        info["repeats"] = n
        if "FN" in metrics:
            info["repeats_with_FN"] = sum(x["FN"] > 0 for x in data)
            info["FN_events"] = sum(x["FN"] for x in data)
            info["abnormal_released_events"] = sum(x["abnormal_released"] for x in data)
        info.update(summarize(data, metrics))
        result.append(info)
    return result


def table_row(info, records, metrics, include_counts=False):
    numbers = summarize(records, metrics, valid=include_counts)
    counts = {k: v for k, v in numbers.items() if k.endswith("_valid_n")}
    display = {k: f"{v:.2f}" if v is not None else None
               for k, v in numbers.items() if k not in counts}
    return {**info, **display, "repeats": len(records), **counts}


def primary_tables(files, mappings, primary, n):
    mapped = groups(mappings, ("budget", "arm", "panel", "method"), n, 72)
    gates = groups(primary, ("budget", "time", "arm", "rule"), n, 144)
    for dev, suffix in [(60, ""), (54, "_sampled54")]:
        table1, table2 = [], []
        for panel in ("mapping", "calibration"):
            for arm in ARMS:
                for (b, a, p, method), data in mapped.items():
                    if (dev, arm, panel) == (b, a, p):
                        info = dict(panel=panel, arm=arm, method=label("method", method))
                        table1.append(table_row(info, data, MAES))
        for arm in ARMS:
            for rule, name in RULES.items():
                data = [x["test"] for x in gates[dev, 900, arm, rule]]
                table2.append(table_row(dict(arm=arm, rule=name), data, TABLE2, include_counts=True))
        check(len(table1) == 24 and len(table2) == 10, "Unexpected primary table size")
        files[f"Table1_mapping{suffix}"] = table1
        files[f"Table2_reporting{suffix}"] = table2
    files["Supplement_mapping"] = aggregate(
        mappings, ("budget", "arm", "panel", "method"), n, 72, MAES)
    time_metrics = (*REPORT, *TABLE2[4:], "reported_as_normal", "normal_correct",
                    "true_low_withheld", "true_normal_withheld", "true_high_withheld")
    files["Supplement_reporting_by_time"] = aggregate(
        primary, ("budget", "arm", "time", "rule"), n, 144, time_metrics)
    comparison, paired = [], []
    for (budget, time, arm, rule), batch in gates.items():
        if time != 900:
            continue
        data = [r["test"] for r in batch]
        if rule == "common_B":
            comparison.append(dict(
                dev_records=budget, arm=arm, test_per_repeat=data[0]["n"], repeats=n,
                repeats_with_FN=sum(t["FN"] > 0 for t in data),
                FN_events=sum(t["FN"] for t in data),
                abnormal_released_events=sum(t["abnormal_released"] for t in data),
                min_reported_as_normal=min(t["reported_as_normal"] for t in data),
                **summarize(data, RATES)))
        if rule != "All report":
            baseline = gates[budget, time, arm, "All report"]
            metrics = (*RATES, "correct", "incorrect", "FN", "FP")
            differences = [{k: x[k] - y["test"][k] if None not in (x[k], y["test"][k]) else None
                            for k in metrics} for x, y in zip(data, baseline)]
            paired.append(dict(budget=budget, arm=arm, rule=label("rule", rule), repeats=n,
                               **summarize(differences, metrics)))
    files["Supplement_class_specific_15min"] = comparison
    files["Supplement_paired_gate_minus_all_report"] = paired
    return gates


def fixed_reference(files, main):
    folder = main / "reference244"
    rows = load(folder / "RESULTS.json")
    association = load(folder / "B_MA_ASSOCIATION.json")
    check(association["n"] == 244 and association["descriptive_not_predictive"],
          "Expected a descriptive fit on the fixed set of 244")
    files["Fig2C_descriptive_B_MA"] = [
        {k: association[k] for k in ("n", "slope", "intercept", "R2")}]
    matrix = []
    for arm in ("target_only_SA", *ARMS):
        test, = [r["test"] for r in rows if r["arm"] == arm and r["rule"] == "All report"]
        check(test["n"] == test["reported"] == 244, f"Invalid fixed cohort for {arm}")
        for name, counts, total in zip(CLASSES, test["confusion"], (8, 207, 29)):
            check(sum(counts) == total, "Invalid class counts")
            for predicted, count in zip(CLASSES, counts):
                matrix.append(dict(arm=arm, reference=name, prediction=predicted, count=count,
                                   row_total=total, row_pct=100 * count / total))
    check(len(matrix) == 27, "Incomplete confusion matrices")
    files["Fig2F_confusion"] = matrix
    files["Supplement_fixed244"] = [
        dict(arm=r["arm"], rule=label("rule", r["rule"]),
             **{k + "_pct" if k in PERCENT else k:
                x * 100 if k in PERCENT and x is not None else x
                for k in ("n", *REPORT) for x in (r["test"][k],)}) for r in rows]


def fig3(files, main, gates, n):
    curves, points = [], []
    path = main / "primary/dev60/time900"
    rows = (r for r in rounds(path, n, "CURVES.json") if r["arm"] in ARMS)
    for (arm, rule, nominal), batch in groups(rows, ("arm", "rule", "nominal_rate"), n, 120).items():
        avg, sd, count = stats((r["test"]["accuracy"] for r in batch), 100)
        rate, _, rate_n = stats((r["test"]["reporting_rate"] for r in batch), 100)
        curves.append(dict(arm=arm, rule="Logistic regression" if rule == "Logistic" else RULES[rule],
                           nominal_pct=round(100 * nominal, 6), reporting_pct=rate,
                           accuracy_mean_pct=avg, accuracy_sd_pct=sd, valid_n=count,
                           reporting_valid_n=rate_n, repeats=n))
    for arm in ARMS:
        base = gates[60, 900, arm, "All report"]
        for rule, name in RULES.items():
            row = dict(arm=arm, rule="Logistic regression" if rule == "Logistic" else name,
                       repeats=n)
            batch = gates[60, 900, arm, rule]
            for field, key in [("FP_released_n", "FP"), ("FN_released_n", "FN"),
                               ("accuracy_pct", "accuracy"), ("reporting_pct", "reporting_rate"),
                               ("correct_retained_pct", "correct")]:
                if key == "correct":
                    values = (x["test"][key] / b["test"][key] if b["test"][key] else None
                              for x, b in zip(batch, base))
                else:
                    values = (x["test"][key] for x in batch)
                avg, sd, count = stats(values, 100 if field.endswith("_pct") else 1)
                row[field + "_mean"], row[field + "_sd"] = avg, sd
                row[field + "_valid_n"] = count
            points.append(row)
    files["Fig3AB_curves"] = sorted(curves, key=lambda r: (r["arm"], r["rule"], r["nominal_pct"]))
    files["Fig3CD_working_points"] = points


def fig4(files, summary, n):
    rows = load(summary / "Fig4_HGB_capability_rounds.json")
    keys = ("budget", "arm", "time", "condition", "level")
    bins = groups(rows, keys, n, 144)
    panels = []
    for panel, condition, metric in [
            ("A", "fixed_reporting_rate", "accuracy"),
            ("B", "matched_observed_accuracy", "reporting_rate"),
            ("C", "fixed_reporting_rate", "FNR"),
            ("D", "matched_observed_accuracy", "FNR")]:
        for (budget, arm, seconds, kind, level), batch in bins.items():
            if (budget, arm, kind) != (60, ARMS[1], condition):
                continue
            avg, sd, count = stats((x["test"][metric] for x in batch), 100)
            panels.append(dict(Fig4_panel=panel, condition=condition, level_pct=100 * level,
                               time_min=seconds // 60, metric=metric, mean_pct=avg, sd_pct=sd,
                               valid_n=count, repeats=n))
    panels.sort(key=lambda r: (r["Fig4_panel"], r["level_pct"], r["time_min"]))
    check(len(panels) == 36, "Missing capability points")
    files["Fig4_matched_comparisons"] = panels
    files["Fig1E_inset"] = [r for r in panels if (r["Fig4_panel"], r["level_pct"])
                            in (("A", 40), ("B", 90))]
    files["Supplement_HGB_capability"] = aggregate(rows, keys, n, 144, RATES)


def nine_configurations(files, main, n, mappings):
    data = [r for r in rounds(main / "nine", n) if not r["arm"].startswith("target_only")]
    keys = ("mode", "arm", "development_n", "rule")
    files["Supplement_nine_reporting"] = aggregate(data, keys, n, 108)
    abstract = []
    for (mode, arm, dev, rule), batch in groups(data, keys, n, 108).items():
        if mode != "full_local" or rule != "common_B":
            continue
        tests = [r["test"] for r in batch]
        test_n, = {x["n"] for x in tests}
        abstract.append(dict(arm=arm, dev_records=dev, test_per_repeat=test_n, repeats=n,
                             repeats_with_FN=sum(x["FN"] > 0 for x in tests),
                             **summarize(tests, RATES)))
    check(len(abstract) == 9, "Missing full-development configurations")
    files["Abstract_nine_configurations"] = abstract

    path = main / "nine/round_00/MAPPING.json"
    if n > 1 or path.exists():
        # Use the fitted Table 1 asymmetric correction for the SAHZU target.
        corrected = {(r["rep"], r["budget"], r["arm"]): r for r in mappings
                     if r["method"] == "Asymmetric correction"}
        items = []
        for row in rounds(main / "nine", n, "MAPPING.json"):
            if row["arm"].startswith("target_only"):
                continue
            row.setdefault("stage", "adapted")
            if row["arm"].endswith("_to_SA") and row["stage"] == "adapted":
                src = corrected[row["rep"], row["development_n"], row["arm"]]
                row.update({k: src[k] for k in MAES})
            items.append(row)
        files["Supplement_nine_mapping"] = aggregate(
            items, ("mode", "arm", "development_n", "stage"), n, 36, MAES)


def supplements(files, main, n, mappings):
    summary = main / "summary"
    for name, keys, count, fields in [
            ("gate_ablation", ("budget", "arm", "ablation"), 56, REPORT),
            ("boundary_associations", ("budget", "arm"), 8,
             ("errors", "within_2mm", "within_3mm", "within_5mm", "fraction_within_3mm")),
            ("early_growth_associations", ("budget", "arm", "rule", "growth_third"), 48,
             ("records", "errors", "withheld", "error_rate", "withheld_rate")),
            ("time_schedules", ("budget", "arm", "rule", "schedule", "mode", "time"), 480, REPORT)]:
        path = summary / (name + "_rounds.json")
        if n > 1 or path.exists():
            files["Supplement_" + name] = aggregate(load(path), keys, n, count, fields)
    if n > 1 or (main / "nine/round_00/RESULTS.json").exists():
        nine_configurations(files, main, n, mappings)
    for name, keys, count, fields in [
            ("budgets", ("budget", "arm"), 15, REPORT),
            ("internal301", ("arm", "rule"), 18, REPORT),
            ("internal_controls", ("arm", "panel", "method"), 22, MAES),
            ("nine_controls", ("mode", "arm", "panel", "method"), 144, MAES)]:
        if n > 1 or (main / name / "round_00/RESULTS.json").exists():
            batch = list(rounds(main / name, n))
            if name == "nine_controls":
                batch.extend(dict(row, mode="full_local" if row["budget"] == 60 else "sampled90")
                             for row in mappings)
                count += 72
            files["Supplement_" + name] = aggregate(batch, keys, n, count, fields)
            if name == "nine_controls" and "Supplement_nine_mapping" in files:
                companion = {(r["mode"], r["arm"]): r for r in files["Supplement_nine_controls"]
                             if r["method"] == "Asymmetric correction"}
                for row in files["Supplement_nine_mapping"]:
                    if row["stage"] == "adapted":
                        ref = companion[row["mode"], row["arm"]]
                        for output in MAES:
                            for suffix in ("_mean", "_sd"):
                                field = output + suffix
                                a, b = row[field], ref[field]
                                check(a == b or (a is not None and b is not None and abs(a - b) < 1e-8),
                                      f"Joint calibration mismatch: {row['mode']} {row['arm']} {field}")
    if n > 1 or (main / "linear/dev60/time900/round_00/RESULTS.json").exists():
        rows = (r for b in (60, 54) for r in rounds(main / f"linear/dev{b}/time900", n))
        files["Supplement_linear"] = aggregate(rows, ("budget", "arm", "rule"), n, 48)


def add_risk_checks(files):
    """Identify the checks on predicted normal states without changing scores."""
    for name in ("Supplement_nine_reporting", "Supplement_internal301"):
        for row in files[name]:
            checks = ""
            if row["rule"] == "Class-specific reporting gate":
                main = name == "Supplement_nine_reporting" and row["arm"].endswith("_to_SA")
                checks = "Low and high MA" if main else "High MA"
            row["risk_checks"] = checks


def export(root, destination, smoke=False):
    n = 1 if smoke else 100
    main = root / "runtime/experiments/uteg_sahzu_locked_completion_20261118"
    mappings = [r for folder in ("retrained", "supp_hb")
                for r in rounds(root / folder / "table1", n)]
    primary = [r for b in (60, 54) for time in (300, 600, 900)
               for r in rounds(main / f"primary/dev{b}/time{time}", n)]
    for row in primary:
        t = row["test"]
        check((t["n"], t["low_total"], t["normal_total"], t["high_total"]) == (220, 7, 187, 26),
              "Invalid primary cohort")
        check(t["FN_low"] + t["FN_high"] == t["FN"], "Inconsistent false-negative counts")
        check_rates(t)
    files = {}
    gates = primary_tables(files, mappings, primary, n)
    files["Table1_repeats"] = [
        dict(rep=r["rep"], dev_records=r["budget"], arm=r["arm"], panel=r["panel"],
             method=label("method", r["method"]), **{k:r[k] for k in MAES})
        for r in mappings if r["arm"] in ARMS]
    fields = ("n", "reported", "correct", "incorrect", "abnormal_released",
              "normal_released", "FN_low", "FN_high", "FN", "FP", *RATES,
              "low_correct", "normal_correct", "high_correct", "MAE", "RMSE", "R2")
    files["Table2_repeats"] = [
        dict(rep=r["rep"], dev_records=r["budget"], arm=r["arm"], rule=label("rule", r["rule"]),
             **{k:r["test"][k] for k in fields})
        for r in primary if r["time"]==900 and r["arm"] in ARMS and r["rule"] in RULES]
    check(len(files["Table1_repeats"])==48*n and len(files["Table2_repeats"])==20*n,
          "Missing repeat results")
    fixed_reference(files, main)
    fig3(files, main, gates, n)
    fig4(files, main / "summary", n)
    supplements(files, main, n, mappings)
    add_risk_checks(files)
    destination.mkdir(exist_ok=True, parents=True)
    for name, rows in files.items():
        with (destination / (name + ".csv")).open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Exported {len(files)} aggregate CSV files ({n} repeat{'s' if n > 1 else ''}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun_root", type=Path)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use only the first repeat")
    args = parser.parse_args()
    export(args.rerun_root, args.results_dir, args.smoke)
