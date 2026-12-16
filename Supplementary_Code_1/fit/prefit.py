"""Full 15-minute matched representation study, prefit. No reference values are read here."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
import sys,time,hashlib,importlib.util,json,csv
from pathlib import Path
import numpy as np
base=Path(sys.argv[1])
inputs=Path(sys.argv[2])
out=Path(sys.argv[3])
idx,parts=map(int,sys.argv[4:6])
sys.path.insert(0,str(base))
import build_inputs as bi
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sp=importlib.util.spec_from_file_location('candidate',Path(__file__).with_name('fitting_core.py'))
mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
prepared=Path(sys.argv[6])/'data'
info=json.loads((prepared/'inputs.json').read_text(encoding='utf-8-sig'))
for source in bi.ufiles.values():
    assert source.endswith('_第二版处理曲线_舍入值.csv')
    assert bi.digest(inputs/source)==info['source_sha256'].get('tables/'+source,info['source_sha256'].get(source))
ids=bi.record_order(inputs); y,mask,centers=bi.read_u(inputs,ids)
rows=list(csv.DictReader((prepared/'fit_check.csv').open(encoding='utf-8-sig')))
f4=np.array([[float(o[k]) for k in ['t0_s','B_V','k_s','mu']] for o in rows]).reshape(3,478,4)
assert hashlib.sha256(f4.tobytes()).hexdigest()==info['UTEG_q_sha256']
assert all(o['record']==ids[i%478] for i,o in enumerate(rows))
dest=out/('prefit%d.npz'%idx)
assert not dest.exists()
acc=[]
t=time.perf_counter()
for j in range(idx,len(ids),parts):
    u=y[j,mask[j]].copy()
    signal,factor=bi.prepare(centers[j],u,900)
    assert factor==1 and len(signal)==mask[j].sum()
    q4=f4[2,j]
    p4=bi.fit_simple(signal,'F4') if j in [0,1,304,305,399,400] else None
    if p4 is not None:np.testing.assert_allclose(q4,p4['q'],rtol=0,atol=1e-10)
    s=mod.fit_simple(signal,'F3')
    q=s['q']
    f3=mod.shape(q,np.arange(1,len(signal)+1.),'F3')
    base4=mod.shape(q4,np.arange(1,len(signal)+1.),'F4')
    assert len(q)==3 and np.isfinite(q).all()
    np.testing.assert_allclose(f3,mod.shape(np.r_[q,1.],np.arange(1,len(signal)+1.),'F4'),atol=0,rtol=0)
    acc.append([j,*q,1,float(bool(s['selected_converged'])),s['MAE'],np.mean(np.abs(base4-signal)),s['R2'],float(rows[956+j]['curve_R2'])])
    if len(acc)%80==0:print('EXP3 prefit',idx,len(acc),round(time.perf_counter()-t,1),flush=True)
np.savez_compressed(dest,a=np.array(acc))
print('done',len(acc),'converged',sum(x[5] for x in acc),round(time.perf_counter()-t,1),flush=True)
