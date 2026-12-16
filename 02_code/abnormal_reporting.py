"""Reproduce the aggregate comparisons in Supplementary Data 1, 3 and 4.

Python 3.10+, standard library. The public results and Supplementary Data 4
are sufficient for all reporting summaries. Only the cohort-overlap table
requires --protocol, the directory of controlled split definitions. No step
exports record identifiers, individual signals or individual predictions.

python abnormal_reporting.py --results ../03_results --data4 Supplementary_Data_4.xlsx --out summaries
"""
import argparse
import csv
import json
import math
import statistics as st
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

GATE = "Class-specific reporting gate"
DUAL = "HZ+HB_to_SA"
# The SAHZU test subsets for Table 2 and Fig. 4 each have seven low and 26 high states.
N_ABNORMAL = 7 + 26


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(valid, description):
    if not valid:
        raise ValueError(description)


def cohort_overlap(protocol):
    """Count records by previous role, retaining predefined groups."""
    def load(name):
        return json.loads((protocol / "splits" / name).read_text(encoding="utf-8-sig"))
    old = load("ROLE_FREEZE.json")["roles"]["SAHZU"]
    previous_dev, previous_test = set(old["pool_full"]), set(old["test"])
    folds = load("FROZEN_SPLITS.json")
    internal = set().union(*(set(f["B"]) for f in folds))
    require(len(internal) == sum(len(f["B"]) for f in folds) == 301, "Internal fold overlap")
    full = [r["targets"]["SAHZU"] for r in load("SAHZU.json") if r["budget"] == 60]
    dev = set(full[0]["pool"])
    test = set().union(*(set(r["test"]) for r in full))
    samples = list(read_csv(protocol / "training_metadata.csv"))
    groups = lambda ix: {samples[i]["split_group"] for i in ix}
    require(len(full) == 100 and all(set(r["pool"]) == dev for r in full), "Development roles changed")
    require((len(dev), len(test)) == (60, 244) and not dev & test and not groups(dev) & groups(test), "Shared roles")
    require(dev | test == {i for i, rec in enumerate(samples) if rec["center"] == "SAHZU"}, "Incomplete inventory")
    require((previous_dev | previous_test) <= internal <= (dev | test) and not previous_dev & previous_test, "Original cohorts")
    return [dict(previous_role=label, current_development_n=len(group & dev),
                 current_test_n=len(group & test), records=len(group)) for label, group in [
        ("Original development", previous_dev), ("Original test", previous_test),
        ("Additional internal records", internal - previous_dev - previous_test),
        ("Outside the internal cohort", (dev | test) - internal)]]


def gate_by_target(root):
    rows = list(read_csv(root / "Supplement_nine_reporting.csv"))
    baseline = {(r["arm"], r["mode"]): r for r in rows if r["rule"] == "All report"}
    out = []
    for r in rows:
        if r["rule"] != GATE:
            continue
        control = baseline[(r["arm"], r["mode"])]
        n = int(r["repeats"])
        require(n == int(control["repeats"]) == 100, "Nine-direction comparison requires matched repeats")
        out.append(dict(arm=r["arm"], development=r["mode"], development_n=int(r["development_n"]),
            risk_checks="Low and high MA" if r["arm"].endswith("_to_SA") else "High MA",
            repeats=n, FN_before=int(control["FN_events"]), FN_after=int(r["FN_events"]),
            FP_before=round(float(control["FP_mean"]) * n), FP_after=round(float(r["FP_mean"]) * n),
            abnormal_before=int(control["abnormal_released_events"]), abnormal_after=int(r["abnormal_released_events"]),
            FNR_before_mean_pct=float(control["FNR_mean_pct"]), FNR_after_mean_pct=float(r["FNR_mean_pct"]),
            FNR_after_sd_pct=float(r["FNR_sd_pct"]), repeats_with_FN=int(r["repeats_with_FN"])))
    require(len(out) == 18, "Expected two budgets for each target and source configuration")
    return sorted(out, key=lambda r: (r["development"], r["arm"].split("_to_")[1], r["arm"]))


def pooled_events(released, missed, false_positive):
    """Count low or high calls together. A low/high swap is a binary true positive."""
    tp = released - missed
    predicted_abnormal = tp + false_positive
    require(min(tp, missed, false_positive) >= 0, "Invalid abnormal counts")
    return dict(TP=tp, FP=false_positive, reported_abnormal=predicted_abnormal,
                PPV_pooled_pct=100 * tp / predicted_abnormal if predicted_abnormal else None)


def table2(root):
    grouped = defaultdict(list)
    for r in read_csv(root / "Table2_repeats.csv"):
        grouped[int(r["dev_records"]), r["arm"], r["rule"]].append(r)
    out = []
    for (budget, arm, rule), rows in grouped.items():
        require({int(r["rep"]) for r in rows} == set(range(100)) and len(rows) == 100, "Table 2 repeats")
        low = [int(r["low_correct"]) for r in rows]
        high = [int(r["high_correct"]) for r in rows]
        counts = [a+b for a, b in zip(low, high)]
        for r, correct in zip(rows, counts):
            require(int(r["n"]) == 220 and correct + int(r["FN"]) <= int(r["abnormal_released"]) <= N_ABNORMAL,
                    "Abnormal report count")
            require(correct == int(r["correct"]) - int(r["normal_correct"]), "Class count reconciliation")
        rates = [100 * x / N_ABNORMAL for x in counts]
        out.append(dict(development_n=budget, arm=arm, rule=rule, repeats=len(rows),
            abnormal_n=N_ABNORMAL * len(rows), abnormal_released=sum(int(r["abnormal_released"]) for r in rows),
            correct_low=sum(low), correct_high=sum(high), correct_abnormal=sum(counts),
            correct_mean_pct=st.mean(rates), correct_sd_pct=st.stdev(rates), FN=sum(int(r["FN"]) for r in rows),
            **pooled_events(sum(int(r["abnormal_released"]) for r in rows),
                            sum(int(r["FN"]) for r in rows), sum(int(r["FP"]) for r in rows))))
    require(len(out) == 20, "Table 2 configuration count")
    return sorted(out, key=lambda x: (-x["development_n"], x["arm"] == DUAL,
                    ["All report","Boundary distance","Logistic","HGB",GATE].index(x["rule"])))


def first_final(root):
    out = []
    for r in read_csv(root / "Supplement_time_schedules.csv"):
        if r["budget"] != "60" or r["time_min"] != "15" or r["schedule"] != "5-10-15":
            continue
        if r["arm"] not in ("target_only_SA", "HZ_to_SA", DUAL):
            continue
        first = r["mode"] == "first_report_locked"
        if r["rule"] != GATE and not (r["rule"] == "B95" and first):
            continue
        out.append(dict(arm=r["arm"], rule=r["rule"], protocol="Locked first" if first else "Updated final",
            repeats=int(r["repeats"]), FN_events=int(r["FN_events"]),
            abnormal_released=int(r["abnormal_released_events"]), FNR_mean_pct=float(r["FNR_mean_pct"]),
            FNR_sd_pct=float(r["FNR_sd_pct"]), FNR_valid_n=int(r["FNR_valid_n"])))
    require(len(out) == 9, "Table S19 comparison count")
    return sorted(out, key=lambda x: (x["rule"], x["protocol"], ["target_only_SA","HZ_to_SA",DUAL].index(x["arm"])))


def matched_rows(data4):
    """Stream only the aggregate repeat data from the published workbook."""
    with zipfile.ZipFile(data4) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheet = next(node for node in wb.findall(".//{*}sheet") if node.get("name") == "All matched repeats")
        rel = sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        part = next(n.get("Target") for n in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")) if n.get("Id") == rel)
        part = part[1:] if part.startswith("/") else "xl/" + part
        shared = (["".join(i.itertext()) for i in ET.fromstring(z.read("xl/sharedStrings.xml"))]
                  if "xl/sharedStrings.xml" in z.namelist() else [])
        with z.open(part) as data:
            for _, row in ET.iterparse(data, events=["end"]):
                if not row.tag.endswith("}row"):
                    continue
                fields = {}
                for c in row.findall("{*}c"):
                    value = c.findtext("{*}v")
                    if c.get("t") == "s":
                        value = shared[int(value)]
                    elif c.get("t") == "inlineStr":
                        value = "".join(c.itertext())
                    fields[c.get("r").rstrip("0123456789")] = value
                if row.get("r") == "1":
                    header = fields
                else:
                    yield {name: fields.get(k) for k, name in header.items()}
                row.clear()


def matched(root, data4):
    original = {(r["condition"], float(r["level_pct"]), int(r["time_min"])): r
                for r in read_csv(root / "Fig4_matched_comparisons.csv") if r["metric"] == "FNR"}
    grouped = defaultdict(list)
    for r in matched_rows(data4):
        if float(r["budget"]) != 60 or r["arm"] != DUAL:
            continue
        key = (r["condition"], round(100 * float(r["level"]), 8), int(r["time_min"]))
        grouped[key].append(r)
    require(set(grouped) == set(original) and len(original) == 18, "Figure 4 operating points")
    detail, out = [], []
    for key, obs in sorted(grouped.items()):
        require(len(obs) == 100 and {int(r["rep"]) for r in obs} == set(range(100)), "Figure 4 repeats")
        hold = []
        for r in obs:
            # Matched predictions are interpolated on the original ranked curve.
            row = dict(condition=key[0], level_pct=key[1], time_min=key[2], rep=int(r["rep"]),
                       status=r["status"], abnormal_n=N_ABNORMAL, reported=None, abnormal_released=None,
                       correct_abnormal=None, FN=None, released_pct=None, correct_pct=None, FNR_pct=None)
            if r["status"] in ("integer_count", "interpolated_counts", "exact_integer_count"):
                # normal_correct = normal_released - FP. A low-to-high or high-to-low error is not correct.
                total = float(r["reported"])
                released = float(r["abnormal_released"])
                correct = float(r["correct"]) - (float(r["normal_released"]) - float(r["FP"]))
                fn = float(r["FN"])
                if abs(correct) < 1e-9:
                    correct = 0.0
                require(-1e-9 <= correct <= released - fn + 1e-9 and released <= N_ABNORMAL + 1e-9,
                        "Figure 4 class accounting")
                if key[0] == "fixed_reporting_rate":
                    require(all(abs(x - round(x)) < 1e-9 for x in (total, released, correct, fn)), "Non-integer count")
                row.update(reported=total, abnormal_released=released, correct_abnormal=correct,
                           FN=fn, released_pct=100 * released / N_ABNORMAL, correct_pct=100 * correct / N_ABNORMAL,
                           FNR_pct=100 * fn / released if released > 0 else None)
                hold.append(row)
            else:
                require(r["status"] in ("unattainable", "full_rate_above_target_no_exact_match"), "Unknown match status")
            detail.append(row)
        fnrs = [row["FNR_pct"] for row in hold if row["FNR_pct"] is not None]
        ref = original[key]
        require(len(fnrs) == int(ref["valid_n"]) and math.isclose(st.mean(fnrs), float(ref["mean_pct"]), abs_tol=1e-8)
                and math.isclose(st.stdev(fnrs), float(ref["sd_pct"]), abs_tol=1e-8), "Figure 4 FNR validation")
        record = dict(condition=key[0], level_pct=key[1], time_min=key[2], repeats=len(obs),
                      match_valid_n=len(hold), FNR_valid_n=len(fnrs), abnormal_n=len(hold) * N_ABNORMAL)
        for field in ("abnormal_released","correct_abnormal","FN"):
            record[field] = math.fsum(row[field] for row in hold)
        for field in ("released","correct"):
            rates = [row[field + "_pct"] for row in hold]
            record[field+"_mean_pct"] = st.mean(rates)
            record[field+"_sd_pct"] = st.stdev(rates)
        out.append(record)
    return out, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Unpacked aggregate CSV directory")
    parser.add_argument("--data4", type=Path, required=True, help="Supplementary_Data_4.xlsx")
    parser.add_argument("--protocol", type=Path, help="Optional controlled protocol directory for the cohort cross-tabulation")
    parser.add_argument("--out", type=Path, required=True, help="New summary directory")
    parser.add_argument("--repeat-table", type=Path, help="Optional per-repeat aggregate table for the supplement")
    args = parser.parse_args()
    comparisons, detail = matched(args.results, args.data4)
    save(args.out / "Supplement_Fig4_abnormal.csv", comparisons)
    save(args.out / "Supplement_gate_by_target.csv", gate_by_target(args.results))
    save(args.out / "Supplement_abnormal_reports.csv", table2(args.results))
    save(args.out / "Supplement_first_final.csv", first_final(args.results))
    if args.protocol:
        save(args.out / "Supplement_SAHZU_overlap.csv", cohort_overlap(args.protocol))
    if args.repeat_table:
        save(args.repeat_table, detail)


if __name__ == "__main__":
    main()
