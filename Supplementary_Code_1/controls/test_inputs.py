"""Tests use fabricated bytes in a fresh temporary directory, never participant files."""
from tempfile import TemporaryDirectory
from check_inputs import *
def run():
    if not __debug__:raise RuntimeError("Keep assertions enabled")
    with TemporaryDirectory() as f:
        base=Path(f)
        tables=base/"tables"
        tables.mkdir()
        approved=base/"approved.json"
        saved=base/"inputs.json"
        refs={}
        for i,k in enumerate(sorted(EXPECTED)):
            b=("synthetic sample "+str(i)).encode()
            (tables/k).write_bytes(b)
            refs[k]=hashlib.sha256(b).hexdigest()
        approved.write_text(json.dumps(refs))
        simulated={"tables/"+k:v for k,v in refs.items()}
        saved.write_text(json.dumps(dict(source_sha256=simulated)))
        assert check(tables,approved)==5 and check(tables,approved,saved)==5
        def reject():
            try:check(tables,approved,saved)
            except ValueError:return
            raise AssertionError("Invalid set accepted")
        key=next(k for k in sorted(EXPECTED) if k.startswith('U-TEG'))
        new=tables/key
        extra=tables/"unexpected.csv"
        extra.write_bytes(b"unapproved")
        reject()
        extra.unlink()
        content=new.read_bytes()
        new.unlink()
        reject()
        new.write_bytes(b"new content")
        reject()
        new.write_bytes(content)
        simulated["tables/"+key]="a"*64
        saved.write_text(json.dumps(dict(source_sha256=simulated)))
        reject()
        approved.write_text('{"duplicate":1,"duplicate":2}')
        reject()
    print("Verified before and after. Rejected extra, missing, changed, inconsistent and duplicate-key inputs.")
if __name__=="__main__":run()
