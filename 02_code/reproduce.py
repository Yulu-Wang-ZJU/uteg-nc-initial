"""Run the local 478-record reconstruction and evaluate every saved split."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from collections import defaultdict
from private_inputs import check_files
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent



def require(ok, field):
    if not ok:
        raise ValueError(f"Unexpected data or incomplete computation: {field}")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_inputs(prepared, files):
    doc = json.loads((prepared / "inputs.json").read_text(encoding="utf-8"))
    require(doc["converged"] == [478] * 3 and doc["n_rows"] == 478, "fit counts")
    require(set(doc["source_sha256"]) == set(files), "input file set")
    for key, path in files.items():
        require(digest(path) == doc["source_sha256"][key], key)
    fits = records(prepared / "fit_check.csv")
    require(len(fits) == len({(r["record"], r["window_seconds"]) for r in fits}) == 1434, "fit keys")


def verify(result):
    t1 = records(result / "Table1_repeats.csv")
    t2 = records(result / "Table2_repeats.csv")
    for table, fields, n in ((t1, ["panel", "method"], 48), (t2, ["rule"], 20)):
        runs = defaultdict(list)
        for row in table:
            runs[tuple(row[k] for k in ["dev_records", "arm", *fields])].append(int(row["rep"]))
        require(len(runs) == n and all(sorted(v) == list(range(100)) for v in runs.values()), "repeats")
    grouped = defaultdict(list)
    for r in t2:
        n, rel, right, wrong, ab, normal, fn, fp = (int(r[k]) for k in
            ("n", "reported", "correct", "incorrect", "abnormal_released", "normal_released", "FN", "FP"))
        require(n == 220 and 0 <= rel <= n and rel == right + wrong == ab + normal, "counts")
        require(fn == int(r["FN_low"]) + int(r["FN_high"]) and fn + fp <= wrong, "errors")
        require(right == sum(int(r[k + "_correct"]) for k in ("low", "normal", "high")), "correct")
        for field, num, den in (("FNR", fn, ab), ("FPR", fp, normal), ("reporting_rate", rel, n),
                                ("accuracy", right, rel)):
            require(math.isclose(float(r[field]), num/den, abs_tol=1e-12) if den else
                    (num == 0 and r[field] in ("", "nan")), field)
        if r["rule"] == "Class-specific reporting gate":
            grouped[r["dev_records"], r["arm"]].append(r)
    require(len(grouped) == 4, "reporting arms")
    keys = set()
    for c in records(result / "Supplement_class_specific_15min.csv"):
        key = c["dev_records"], c["arm"]
        if key not in grouped:
            continue
        keys.add(key)
        d = grouped[key]
        for k, label in [("FN", "FN_events"), ("abnormal_released", "abnormal_released_events")]:
            require(sum(int(r[k]) for r in d) == int(c[label]), label)
        for metric in ["accuracy", "reporting_rate", "FNR", "FPR"]:
            values = [100*float(r[metric]) for r in d if r[metric] and math.isfinite(float(r[metric]))]
            for suffix, fn in [("_mean_pct", mean), ("_sd_pct", stdev)]:
                require(math.isclose(float(c[metric+suffix]), fn(values), abs_tol=1e-10), str(key) + metric)
    require(keys == set(grouped), "gate checks")

    print("Verified repeat counts, reporting denominators and class-specific summaries.")


def manifest(result, files):
    rows = [["input", key, path.stat().st_size, digest(path)] for key, path in files.items()]
    for prefix, files, base in [
        ("code", [*HERE.rglob("*.py"), *HERE.glob("*.txt"), HERE / "README.md"], HERE),
        ("result", result.rglob("*"), result)
    ]:
        for p in sorted(files):
            if not p.is_file() or p.name == "checksums.csv" or "__pycache__" in p.parts:
                continue
            rows.append([prefix, p.relative_to(base).as_posix(), p.stat().st_size, digest(p)])
    with (result / "checksums.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["area", "relative_path", "bytes", "sha256"])
        w.writerows(rows)


def command(script, *args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", str(HERE / script),
                    *map(str, args)], check=True)


def finish(prepared, run, result, files):
    check_inputs(prepared, files)
    for name in ("inputs.json", "fit_check.csv"):
        shutil.copyfile(prepared / name, result / name)
    command("check_events.py", "--data", prepared, "--run", run, "--out", result)
    verify(result)
    command("verify_summaries.py", "--results", result)
    manifest(result, files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--model-workers", type=int, default=1)
    a = p.parse_args()
    work, results = a.work.resolve(), a.results.resolve()
    if work.exists() or results.exists() or work.is_relative_to(results) or results.is_relative_to(work):
        p.error("Use two new, separate paths.")
    if a.workers < 1 or not 1 <= a.model_workers <= max(1, a.workers-1):
        p.error("Invalid worker counts.")
    inputs, protocol = a.inputs.resolve(), a.protocol.resolve()
    if any(folder.is_relative_to(parent) for folder in (work, results)
           for parent in (inputs, protocol, HERE)):
        p.error("Choose new output folders outside the code and input directories.")
    files = check_files(inputs, protocol)
    prepared = work / "data"
    command("build_inputs.py", "--inputs", inputs, "--protocol", protocol,
            "--out", prepared, "--workers", min(a.workers, 7))
    check_inputs(prepared, files)
    command("run.py", "--data", prepared, "--work", work / "run", "--results", results,
            "--workers", a.workers, "--model-workers", a.model_workers)
    finish(prepared, work / "run", results, files)


if __name__ == "__main__":
    main()
