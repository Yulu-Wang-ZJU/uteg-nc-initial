"""File names and presence checks only. The two input locations are supplied at run time."""
from pathlib import Path
import argparse

CENTRES = {"SAHZU": "浙二", "Huzhou": "湖州", "Hubei": "湖北"}
U_FILES = {c: f"U-TEG_{name}_第二版处理曲线_舍入值.csv" for c, name in CENTRES.items()}
TEG_TRACES = "TEG_逐点曲线_399条.csv"
TEG_READOUTS = "TEG_导出参数_79条.csv"
SPLITS = ("ROLE_FREEZE.json", "FROZEN_SPLITS.json", "SOURCE_PLAN.json", "SAHZU.json", "external.json")


def required_files(inputs, protocol):
    names = [*U_FILES.values(), TEG_TRACES, TEG_READOUTS]
    files = {"tables/" + n: inputs / n for n in names}
    files["protocol/training_metadata.csv"] = protocol / "training_metadata.csv"
    for name in SPLITS:
        files["protocol/splits/" + name] = protocol / "splits" / name
    return files


def check_files(inputs, protocol):
    files = required_files(inputs, protocol)
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing controlled input files (" +
                                str(len(missing)) + ")\n  " + "\n  ".join(missing))
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    a = parser.parse_args()
    print(f"Found {len(check_files(a.inputs, a.protocol))} files. Contents have not been checked.")
