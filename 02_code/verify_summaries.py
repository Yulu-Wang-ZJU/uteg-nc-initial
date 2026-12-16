"""Review the exported summaries with the Python standard library. No patient files are read."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from export_results import stats, MAES, TABLE2, RATES

ARMS = ("HZ_to_SA", "HZ+HB_to_SA")
RULES = ("All report", "Boundary distance", "Logistic", "HGB", "Class-specific reporting gate")


def check(ok, what):
    if not ok:
        raise ValueError(f"Summary check failed for {what}")


def compare(observed, expected, label):
    if expected is None:
        check(observed in ("", "nan"), label)
    else:
        check(math.isclose(float(observed), expected, rel_tol=1e-10, abs_tol=1e-10), label)


def read(root, name, expected_size=None):
    path = root / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if expected_size is not None:
        check(len(rows) == expected_size, name + " row count")
    return rows


def index(rows, *fields):
    result = {tuple(r[f] for f in fields): r for r in rows}
    check(len(result) == len(rows), "unique " + ", ".join(fields))
    return result


def check_tables(root):
    data = {}
    for name, summary, fields, metrics, size in (
        ("Table1_repeats", "Table1_mapping", ("arm", "panel", "method"), MAES, 24),
        ("Table2_repeats", "Table2_reporting", ("arm", "rule"), TABLE2, 10),
    ):
        groups = defaultdict(list)
        rows = read(root, name, 200 * size)
        for row in rows:
            key = (row["dev_records"], *(row[f] for f in fields))
            check(key[0] in ("60", "54") and key[1] in ARMS, key)
            groups[key].append(row)
            if name == "Table2_repeats":
                n, reported, correct, wrong, ab, normal, fn, fp = (
                    int(row[f]) for f in ("n", "reported", "correct", "incorrect",
                                         "abnormal_released", "normal_released", "FN", "FP"))
                check(n == 220 and 0 <= reported <= n and reported == correct + wrong == ab + normal, key)
                check(fn == int(row["FN_low"]) + int(row["FN_high"]) and fn + fp <= wrong, key)
                check(correct == sum(int(row[c + "_correct"]) for c in ("low", "normal", "high")), key)
                for metric, num, den in (("accuracy", correct, reported), ("reporting_rate", reported, n),
                                         ("FNR", fn, ab), ("FPR", fp, normal)):
                    check(0 <= num <= den, key)
                    compare(row[metric], num / den if den else None, (key, metric))
        for budget, suffix in (("60", ""), ("54", "_sampled54")):
            shown = index(read(root, summary + suffix, size), *fields)
            for key, row in shown.items():
                batch = groups[budget, *key]
                batch.sort(key=lambda x: int(x["rep"]))
                check([int(x["rep"]) for x in batch] == list(range(100)) and int(row["repeats"]) == 100, key)
                for metric in metrics:
                    values = [float(x[metric]) if x[metric] else None for x in batch]
                    avg, sd, valid = stats(values, 100 if metric in RATES else 1)
                    for label, value in (("mean", avg), ("sd", sd)):
                        column = metric + "_" + label + ("_pct" if metric in RATES else "")
                        compare(row[column], float(f"{value:.2f}") if value is not None else None,
                                (summary, budget, key, column))
                    if name == "Table2_repeats":
                        compare(row[metric + "_valid_n"], valid, (key, metric, "denominator"))
                    else:
                        check(valid == 100, (key, metric))
        check(len(groups) == 2 * size, name)
        if name == "Table2_repeats":
            data = groups
        print(f"Checked {name} ({len(rows)} rows) and both development settings.")
    return data


def check_fixed(root):
    fixed = index(read(root, "Supplement_fixed244"), "arm", "rule")
    cm = index(read(root, "Fig2F_confusion", 27), "arm", "reference", "prediction")
    levels = ("low", "normal", "high")
    for arm in ("target_only_SA", *ARMS):
        row = fixed[arm, "All report"]
        counts = []
        for state, total in zip(levels, (8, 207, 29)):
            cells = [cm[arm, state, k] for k in levels]
            values = [int(x["count"]) for x in cells]
            check(min(values) >= 0 and sum(values) == total, (arm, state))
            for cell in cells:
                compare(cell["row_total"], total, arm)
                compare(cell["row_pct"], 100 * int(cell["count"]) / total, arm)
            counts.append(values)
        correct = sum(counts[i][i] for i in range(3))
        fn = counts[0][1] + counts[2][1]
        fp = counts[1][0] + counts[1][2]
        for field, value in (("n", 244), ("reported", 244), ("correct", correct),
                             ("abnormal_released", 37), ("normal_released", 207),
                             ("FN", fn), ("FP", fp), ("accuracy_pct", 100 * correct / 244),
                             ("FNR_pct", 100 * fn / 37), ("FPR_pct", 100 * fp / 207)):
            compare(row[field], value, (arm, field))
    print("Checked the Figure 2F row percentages and fixed-cohort classification counts.")


def check_reporting(root, groups):
    points = index(read(root, "Fig3CD_working_points", 10), "arm", "rule")
    curves = read(root, "Fig3AB_curves", 120)
    for arm in ARMS:
        baseline = groups["60", arm, "All report"]
        for rule in RULES:
            batch = groups["60", arm, rule]
            name = "Logistic regression" if rule == "Logistic" else rule
            point = points[arm, name]
            for field, values in (
                ("FP_released_n", [int(x["FP"]) for x in batch]),
                ("FN_released_n", [int(x["FN"]) for x in batch]),
                ("accuracy_pct", [100 * float(x["accuracy"]) for x in batch]),
                ("reporting_pct", [100 * float(x["reporting_rate"]) for x in batch]),
                ("correct_retained_pct", [100 * int(x["correct"]) / int(b["correct"])
                                          for x, b in zip(batch, baseline)])):
                for suffix, val in zip(("_mean", "_sd", "_valid_n"), stats(values)):
                    compare(point[field + suffix], val, (arm, name, field))
            if rule in RULES[1:4]:
                curve = [x for x in curves if (x["arm"], x["rule"]) == (arm, name)]
                check(sorted(float(x["nominal_pct"]) for x in curve) == list(range(5, 101, 5)), name)
                for x in curve:
                    check(int(x["valid_n"]) == int(x["reporting_valid_n"]) == int(x["repeats"]) == 100, name)
                    compare(x["reporting_pct"], float(x["nominal_pct"]), name)
                end = max(curve, key=lambda x: float(x["reporting_pct"]))
                avg, sd, _ = stats([float(x["accuracy"]) for x in baseline], 100)
                compare(end["accuracy_mean_pct"], avg, name)
                compare(end["accuracy_sd_pct"], sd, name)
    print("Checked the Figure 3 quota grid, full-report endpoints and all ten working points.")


def check_timing(root):
    src = index(read(root, "Supplement_HGB_capability"), "arm", "budget", "time_min", "condition", "level")
    matched = read(root, "Fig4_matched_comparisons", 36)
    keys = set()
    for row in matched:
        panel, time, level = row["Fig4_panel"], int(row["time_min"]), float(row["level_pct"])
        metric = {"A": "accuracy", "B": "reporting_rate", "C": "FNR", "D": "FNR"}[panel]
        condition = "fixed_reporting_rate" if panel in "AC" else "matched_observed_accuracy"
        check(row["condition"] == condition and row["metric"] == metric, panel)
        check(time in (5, 10, 15) and level in ((10, 20, 40) if panel in "AC" else (85, 90, 95)), panel)
        keys.add((panel, time, level))
        detail = src[ARMS[1], "60", str(time), condition, str(level / 100)]
        check(int(row["repeats"]) == int(detail["repeats"]) == 100, panel)
        for k in ("mean_pct", "sd_pct", "valid_n"):
            compare(row[k], float(detail[metric + "_" + k]), (panel, time, level, k))
    check(len(keys) == 36, "unique timing points")
    inset = read(root, "Fig1E_inset", 6)
    selected = [x for x in matched if (x["Fig4_panel"], float(x["level_pct"])) in (("A", 40), ("B", 90))]
    check(index(inset, "Fig4_panel", "time_min") == index(selected, "Fig4_panel", "time_min"), "insets")
    print("Checked all 36 Figure 4 entries and the six Figure 1e inset values.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Directory containing the exported CSVs")
    root = parser.parse_args().results
    groups = check_tables(root)
    check_fixed(root)
    check_reporting(root, groups)
    check_timing(root)
