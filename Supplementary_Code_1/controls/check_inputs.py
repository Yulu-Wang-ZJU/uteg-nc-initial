"""Validate the five approved tables before a controlled run, and compare the saved manifest after it."""
from pathlib import Path
import argparse, hashlib, json, re, stat
EXPECTED = frozenset(["U-TEG_"+c+"_第二版处理曲线_舍入值.csv" for c in ("浙二","湖州","湖北")] +
                     ["TEG_逐点曲线_399条.csv","TEG_导出参数_79条.csv"])
def require(ok, msg):
    if not ok:
        raise ValueError(msg)
def strict_pairs(pairs):
    result = dict(pairs)
    require(len(result)==len(pairs), "Duplicate key in manifest")
    return result
def plain(path):
    return not path.is_symlink() and not (getattr(path.lstat(),"st_file_attributes",0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as src:
        for part in iter(lambda: src.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()
def check(tables, trusted, run=None):
    require(plain(tables) and tables.is_dir(), "Expected a dedicated, ordinary tables directory")
    require(plain(trusted) and trusted.is_file(), "Approved manifest must be a regular file")
    require(not trusted.resolve().is_relative_to(tables.resolve()), "Keep approved manifest outside the inputs")
    refs = json.loads(trusted.read_text(encoding="utf-8-sig"), object_pairs_hook=strict_pairs)
    require(type(refs) is dict and set(refs)==EXPECTED, "Incorrect approved filename list")
    require(all(type(v) is str and re.fullmatch("[0-9a-f]{64}",v) for v in refs.values()), "Invalid SHA-256")
    paths = {x.name:x for x in tables.iterdir()}
    require(set(paths)==EXPECTED,"Unexpected or missing files in tables directory")
    require(all(plain(x) and x.is_file() and x.stat().st_size for x in paths.values()),"Unexpected link, empty file or subdirectory")
    for k,p in paths.items():
        require(digest(p)==refs[k], "Mismatch with approved files")
    if run is not None:
        require(run.resolve()!=trusted.resolve(), "Separate run and reference manifests required")
        inputs = json.loads(run.read_text(encoding="utf-8-sig"), object_pairs_hook=strict_pairs)["source_sha256"]
        actual = {k[7:]:v for k,v in inputs.items() if k.startswith("tables/")}
        require(actual==refs, "Analysis input digests differ from approved files")
    return len(refs)
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", required=True, type=Path)
    ap.add_argument("--approved", required=True, type=Path)
    ap.add_argument("--run-manifest", type=Path)
    args=ap.parse_args()
    print(check(args.tables,args.approved,args.run_manifest), "files match supplied digests.")
