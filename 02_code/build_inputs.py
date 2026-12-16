"""Refit the rounded U-TEG curves and prepare the paired study data."""
from pathlib import Path
import os,sys,json,hashlib,csv,shutil,argparse
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
from scipy.signal import savgol_filter
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from fitting_core import fit_simple,apply,preprocess
from teg_features import derive_trajectory
from private_inputs import U_FILES as ufiles, TEG_TRACES as tf, TEG_READOUTS as pf, SPLITS, check_files
def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()


def record_order(folder):
 # Resolve row positions from the three U-TEG files before any TEG data are read.
 # All saved index splits refer to this order.
 keys=[]
 for fn in ufiles.values():
  with (folder/fn).open(encoding='utf-8-sig',newline='') as fh:
   rows=csv.reader(fh);next(rows)
   for key,num,kind,v in rows:
    if num=='1':keys.append(key)
 assert len(keys)==len(set(keys))==478
 assert all(len(k)==21 and k.startswith('R') and all(c in '0123456789abcdef' for c in k[1:]) for k in keys)
 return np.array(keys)

def read_u(folder,ids=None):
 if ids is None:ids=record_order(folder)
 index={k:i for i,k in enumerate(ids)}
 y=np.full((478,900),np.nan);m=np.zeros(y.shape,bool);ct=np.full(478,'',dtype='<U6')
 for c,fn in ufiles.items():
  with (folder/fn).open(encoding='utf-8-sig',newline='')as f:
   r=csv.reader(f);assert len(next(r))==4
   for key,num,kind,v in r:
    i=index[key];t=int(num)-1;assert 0<=i<478 and 0<=t<900 and np.isnan(y[i,t])
    assert kind in ['保留点','末值补齐']
    assert ct[i] in ('',c);ct[i]=c;y[i,t]=float(v);m[i,t]=kind=='保留点'
    assert v==format(y[i,t],'.6G' if c=='Huzhou' else '.6f')
 assert np.isfinite(y).all() and m.sum()==384305
 assert all((mm==(np.arange(900)<mm.sum())).all() and (yy[mm.sum():]==yy[mm.sum()-1]).all() for mm,yy in zip(m,y))

 return y,m,ct

def read_reference(folder,ids=None):
 if ids is None:ids=record_order(folder)
 index={k:i for i,k in enumerate(ids)}
 pairs=set()
 traces=[[] for _ in range(399)]
 with (folder/tf).open(encoding='utf-8-sig',newline='') as f:
  r=csv.reader(f);assert len(next(r))==4
  for key,num,t,v in r:
   i=index[key];assert 0<=i<399 and int(num)==len(traces[i])+1 and float(t)==int(num)*5
   traces[i].append((float(t),float(v)));pairs.add(key)
 assert len(pairs)==399
 curves=np.concatenate([np.array(a) for a in traces]);offsets=np.cumsum([0]+list(map(len,traces)))
 params=[]
 with (folder/pf).open(encoding='utf-8-sig',newline='') as f:
  r=csv.reader(f);assert len(next(r))==5
  for i,(key,*v) in enumerate(r,400):
   assert index[key]==i-1 and key not in pairs
   pairs.add(key);params.append(list(map(float,v)))
 params=np.array(params)
 assert len(pairs)==478 and params.shape==(79,4) and curves.shape==(167864,2) and np.isfinite(curves).all() and np.isfinite(params).all()

 teg=np.full((304,540),np.nan);teg_time=np.tile(np.arange(5.,2701.,5.),(304,1))
 values=[]
 for i,t in enumerate(traces):
  arr=np.array(t,float); arr[:,1]*=.5
  result,method,used=derive_trajectory(arr)
  if i<304:teg[i,:used]=arr[:used,1]
  values.append(result)
 y=np.vstack((values,params));assert y.shape==(478,4) and np.isfinite(y).all()
 return y,teg,teg_time
def setup():
    global limits
    limits=threadpool_limits(limits=1)
def prepare(c,v,h):
    if h in (300,600):
        a=v[:h].copy()
        a-=np.median(a[:10])
        a=np.pad(a,(0,h-len(a)),mode='edge')
    elif h==900:
        a=v.copy()
        if c=='SAHZU':a=apply(a,.05)[0]
        elif c=='Huzhou':a-=np.median(a[:10])
        elif c=='Hubei':a=preprocess(a)[1]
        else:raise ValueError(c)
        return a,1.
    else:raise ValueError(h)
    amp=np.max(abs(a))
    assert amp>1.e-10
    return a/amp,amp
def fit(task):
    h,i,c,v=task
    assert len(v)<=min(h,900)
    y,amp=prepare(c,v,h)
    s=fit_simple(y,'F4')
    q=np.array(s['q']);q[1]*=amp
    return h,i,q,s['R2'],bool(s['selected_converged']),s['selected_start']

def main(target,workers,root,protocol):
    if not __debug__:raise RuntimeError("Run with assertions enabled")
    files=check_files(root,protocol)
    target=Path(target).resolve()
    target.mkdir(parents=True,exist_ok=False)
    out=target/'analysis_inputs';out.mkdir()
    ids=record_order(root)
    y,mask,centers=read_u(root,ids)
    n=mask.sum(1)
    print('U-TEG waveforms checked',y.shape,flush=True)
    modes=[300,600,900]
    tasks=[(h,i,str(c),y[i,:min(h,n[i])].copy()) for h in modes for i,c in enumerate(centers)]
    q=np.full((3,len(y),4),np.nan);r=np.full(q.shape[:2],np.nan)
    success=np.zeros_like(r,bool);starts=np.full_like(r,-10,dtype=int)
    with ProcessPoolExecutor(workers,initializer=setup) as pool:
        for j,(h,i,p,r2,ok,num) in enumerate(pool.map(fit,tasks,chunksize=4),1):
            t=modes.index(h)
            q[t,i],r[t,i],success[t,i],starts[t,i]=p,r2,ok,num
            if j%478==0:print('fitted',j,flush=True)
    assert np.isfinite(q).all() and np.isfinite(r).all()
    # Finalize before reading reference labels. Convergence is checked separately.
    qc=np.isfinite(q).all(axis=-1)
    np.savez_compressed(out/'CURRENT_UTEG_CURVES.npz',uteg_voltage=y,observed_mask=mask,prefix_parameters=q[:2],ids=ids,centers=centers,horizons=np.array([300,600],dtype=np.int32),qc=qc[:2])
    frozen=hashlib.sha256(q.tobytes()).hexdigest()
    with (target/'fit_check.csv').open('x',encoding='utf-8-sig',newline='') as fh:
        w=csv.writer(fh);w.writerow(['record','center','window_seconds','retained_points','fitted_points','t0_s','B_V','k_s','mu','curve_R2','optimizer_success','start'])
        for a,h in enumerate(modes):
            for i,c in enumerate(centers):
                w.writerow([ids[i],c,h,min(n[i],h),h if h<900 else n[i],*q[a,i],r[a,i],int(success[a,i]),int(starts[a,i])])
    medical,teg,teg_time=read_reference(root,ids)
    with (protocol/'training_metadata.csv').open(encoding='utf-8-sig') as f:
        recs=list(csv.DictReader(f))
    assert len(recs)==478 and all(o['record']==ids[i] and o['center']==centers[i] for i,o in enumerate(recs))
    groups=np.array([o['split_group'] for o in recs]);ci=np.array([float(o['auxiliary_CI'] or 'nan') for o in recs])
    assert len(set(groups))==460 and np.isfinite(ci).sum()==476
    assert frozen==hashlib.sha256(q.tobytes()).hexdigest()
    np.savez_compressed(out/'DATA15_CURRENT.npz',x=q[2],medical=medical,ci=ci,ids=ids,centers=centers,groups=groups,input_qc=qc[2])
    np.savez_compressed(out/'PAIRED_SIGNALS.npz',ids=ids[:304],teg=teg,teg_time=teg_time,teg_mask=np.isfinite(teg))
    (target/'splits').mkdir()
    for name in SPLITS:
        shutil.copyfile(protocol/'splits'/name,target/'splits'/name)
    meta={'source_sha256':{name:digest(path) for name,path in files.items()},'UTEG_q_sha256':frozen,'windows':modes,'converged':success.sum(1).tolist(),'median_curve_R2':np.median(r,axis=1).tolist(),'n_rows':478,'reference_sources':{'TEG_curve':399,'TEG_parameters':79},'numpy':np.__version__,'scipy':scipy.__version__}
    (target/'inputs.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    print('Prepared',meta['converged'],frozen,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    a=p.parse_args();main(a.out,a.workers,a.inputs.resolve(),a.protocol.resolve())
