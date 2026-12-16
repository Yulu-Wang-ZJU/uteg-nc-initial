"""Verify a controlled analysis batch before or after reproduction.
A file match establishes version consistency only.
"""
import argparse, csv, json, hashlib, re
from pathlib import Path
from collections import Counter
from check_inputs import EXPECTED,plain,require,strict_pairs,digest
PLAN={'ROLE_FREEZE.json','FROZEN_SPLITS.json','SOURCE_PLAN.json','SAHZU.json','external.json'}
def manifest(path):
    require(plain(path) and path.is_file(), 'A separate version manifest is required')
    v=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=strict_pairs)
    raw=v['source_sha256']
    hashes={}
    for k,h in raw.items():
        key=k.replace('\\','/').removeprefix('02_code/')
        if key in EXPECTED: key='tables/'+key
        require(key not in hashes and re.fullmatch('[0-9a-f]{64}',h), 'Ambiguous entry or invalid digest')
        hashes[key]=h
    return hashes,v['UTEG_q_sha256']
def verify(tables,protocol,baseline,prepared=None):
    require(plain(tables) and plain(protocol) and plain(protocol/'splits'),'No linked input directories')
    require(not baseline.resolve().is_relative_to(tables.resolve()), 'Keep the version manifest separate')
    require({f.name for f in tables.iterdir()}==EXPECTED,'Expected only three U-TEG and two TEG files')
    require({f.name for f in (protocol/'splits').iterdir()}==PLAN,'Unexpected or missing split file')
    inputs={'tables/'+k:tables/k for k in EXPECTED}
    inputs.update({'protocol/splits/'+k:protocol/'splits'/k for k in PLAN})
    inputs['protocol/training_metadata.csv']=protocol/'training_metadata.csv'
    expected,qhash=manifest(baseline)
    require(set(inputs)==set(expected),'Manifest file set')
    for k,f in inputs.items():
        require(f.is_file() and plain(f) and f.stat().st_size>0 and digest(f)==expected[k], 'Controlled input mismatch: '+k)
    print('Verified five tables, training metadata and five partition files against the supplied version manifest.')
    if prepared is None:return
    import numpy as np
    run=prepared/'inputs.json'
    require(baseline.resolve()!=run.resolve(),'Do not compare a manifest to itself')
    require(manifest(run)==(expected,qhash),'The prepared inputs or model coefficients differ')
    def read(f):
        with f.open(encoding='utf-8-sig',newline='') as stream: return list(csv.DictReader(stream))
    rec=read(protocol/'training_metadata.csv'); fits=read(prepared/'fit_check.csv')
    require(len(rec)==478 and len(fits)==1434,'Sample and window counts')
    require(len({x['record'] for x in rec})==478,'Record uniqueness')
    for s in PLAN:require(digest(prepared/'splits'/s)==expected['protocol/splits/'+s],'Saved split mismatch')
    for i,x in enumerate(fits):
        b=rec[i%478]
        require((x['record'],x['center'],int(x['window_seconds']))==(b['record'],b['center'],[300,600,900][i//478]),'Record or window mismatch')
    q=np.array([[float(x[k]) for k in ('t0_s','B_V','k_s','mu')] for x in fits]).reshape(3,478,4)
    require(hashlib.sha256(q.tobytes()).hexdigest()==qhash,'Refitted coefficients')
    with np.load(prepared/'analysis_inputs/DATA15_CURRENT.npz',allow_pickle=False) as data:
        require(np.array_equal(data['x'],q[-1]),'15-minute coefficients')
        require(np.array_equal(data['centers'],[x['center'] for x in rec]),'Centre order')
        ci=data['ci']; ref=data['medical']; centres=data['centers']
        available=np.isfinite(ci)
        require(Counter(centres[available])=={'SAHZU':304,'Huzhou':93,'Hubei':79},'Auxiliary CI counts')
        pred=ref@np.array([-.6516,-.3772,.1224,.0759])-7.7922
        used=available&(centres!='Hubei')
        require(np.allclose(pred[used],ci[used],rtol=0,atol=1.e-10),'Auxiliary CI calculation')
        np.testing.assert_allclose(ci,[float(x['auxiliary_CI'] or 'nan') for x in rec],rtol=0,atol=0,equal_nan=True)
    print('Checked 478 records, 1,434 coefficient sets, the 15-minute array and the 476 available CI targets.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tables','protocol','baseline','prepared'):
        p.add_argument('--'+k,type=Path,required=(k!='prepared'))
    verify(**vars(p.parse_args()))
