"""Local paths and optional font substitution for the manuscript plots."""
import argparse
from pathlib import Path


def plot_arguments(description):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for plot validation.")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results", required=True, type=Path, help="Directory containing the original CSV names")
    parser.add_argument("--out", required=True, type=Path, help="New output directory for this figure script")
    opts = parser.parse_args()
    source, target = opts.results.resolve(), opts.out.resolve()
    if not source.is_dir():
        parser.error("The input directory does not exist.")
    if target.exists() or target.is_relative_to(source):
        parser.error("Use a new output directory outside the input directory.")
    target.mkdir(parents=True)
    return source, target


def font(name):
    from matplotlib import font_manager
    if name in {entry.name for entry in font_manager.fontManager.ttflist}:
        return name
    replacement = "DejaVu Serif" if name == "Times New Roman" else "DejaVu Sans"
    print(f"Substituting {replacement} for {name}. Text layout may differ.")
    return replacement
