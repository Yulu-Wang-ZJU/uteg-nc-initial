"""Current 15-min EXP3 and EXP4. Two fixed target budgets and two directions. Controlled execution."""
import os,sys,importlib.util,time,json,math,csv,zipfile,io,hashlib
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from metrics import stats, state
from threadpoolctl import threadpool_limits
threadpool_limits(1)
wk,agg,saved=map(Path,sys.argv[1:4])
i0,nw=map(int,sys.argv[4:6])
assert __debug__
lib=Path(sys.argv[6]).resolve()
mod=importlib.util.spec_from_file_location('study_driver',lib/'run.py')
study=importlib.util.module_from_spec(mod);mod.loader.exec_module(study)
def table(name):
    with zipfile.ZipFile(agg) as ar:
        path,=[x for x in ar.namelist() if x.endswith(name+'.csv')]
        return list(csv.DictReader(io.StringIO(ar.read(path).decode('utf-8-sig'))))
def write(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
t0=time.perf_counter()
print('part',i0,flush=True)
meta=study.read(saved/'data/inputs.json')
assert meta['UTEG_q_sha256']=='9a948e45ab7febef57240a8904635ee73a1393e7333c5759802ecf00428fdc6d'
assert all('第二版处理曲线' in k for k in meta['source_sha256'] if 'U-TEG_' in k)
ref1={(int(v['rep']),int(v['dev_records']),v['arm']):v for v in table('Table1_repeats') if v['method']=='Hybrid regression' and v['panel']=='mapping'}
ref2={(int(v['rep']),int(v['dev_records']),v['arm'],v['rule']):v for v in table('Table2_repeats')}
dest=wk/'paired'
dest.mkdir(exist_ok=True)
run=wk/('repr'+str(i0))
if not run.exists():study.prepare(saved/'data',run)
study.initialize(run,'report')
m,d=study.m,study.d
if i0==0:study.check_partitions()
fits=np.concatenate([np.load(wk/('prefit%d.npz'%part),allow_pickle=False)['a'] for part in (0,1)])
fits=fits[np.argsort(fits[:,0])];np.testing.assert_array_equal(fits[:,0],np.arange(478))
four=d['x'].copy()
three=fits[:,1:5];assert (three[:,3]==1).all() and np.isfinite(three).all()
assert np.array_equal(four,m.c._CONTEXT[1][900])
def select(z):
    dr=z['dev_risk'];tr=z['dev_rows'];dy=d['medical'][tr,2]
    dp=z['dev_prediction'];norm=state(dp)==1
    ds={k:z['dev_score_'+k] for k in m.e.a.RULES}
    x=m.c.feature([],[],900,'four')[tr,1]
    if norm.any():
        base=m.e.cal.choose(dp,dy,dr,np.c_[-x,x],ds,float(np.quantile(dr[norm,1],.9)))
    else:base={'feasible':False}
    pp=m.fit_policy(d,z,900,base)
    return pp,m.apply_policy(d,z,900,pp)
def loss(y,p):
    return np.mean(abs(y-p)),1.-np.sum((y-p)**2)/np.sum((y-y.mean())**2)
arms=['HZ_to_SA','HZ+HB_to_SA']
def evalone(rep,budget,arm,kind):
    item=m.INDEX[rep,budget];sp=item['targets']['SAHZU']
    a=four if kind=='F4' else three
    d['x'][:]=a;m.c._CONTEXT[1][900][:]=a
    m.q.f.activate(item,d)
    np.testing.assert_array_equal(a,m.c.feature([],[],900,'four'))
    test=np.array(sp['test']);pool=np.array(sp['pool'])
    src=m.c.source_rows(arm,900)
    m.q.separate(d,pool,test);m.q.separate(d,src,test)
    assert len(pool)==budget and len(test)==220
    # Re-use the same F4 MA predictions after an independent smoke check and validation against both published tables.
    if kind=='F4':
        last=(saved/('run' if (saved/'run').is_dir() else 'run1')/'runtime')/study.MAIN/f'primary/dev{budget}/time900/round_{rep:02d}'/(arm+'.npz')
        with np.load(last,allow_pickle=False) as fd:
            z={k:fd[k] for k in fd.files if k in ('test','dev_rows','dev_prediction','prediction','action_common_B','dev_risk','test_risk','score_Logistic') or k.startswith('dev_score_') or k.startswith('score_')}
        if rep==0:
            other,_=m.bundle(d,item,arm,900)
            for k in ['prediction','dev_prediction','dev_rows','test','score_Logistic']:
                np.testing.assert_allclose(other[k],z[k],atol=1e-9,rtol=0)
        act=z['action_common_B']
        if rep==0:
            _,check=select(z)
            np.testing.assert_array_equal(check,act)
    else:
        z,_=m.bundle(d,item,arm,900)
        rule,act=select(z)
        if rep==0:
            _,_,testgate,_=m.finish_bundle(d,z,900)
            np.testing.assert_array_equal(testgate['common_B'],act)
    np.testing.assert_array_equal(z['test'],test);assert set(z['dev_rows'])==set(pool)
    pred=z['prediction'];pred4,_=m.ad.primary_four(d,study.models,arm,sp,pred,900)
    true=d['medical'][test];truth=true[:,2]
    scores=m.r.four_metrics(pred4,true)
    _,scores['R2']=loss(truth,pred)
    pre=stats(truth,pred,np.ones(len(test),bool))
    post=stats(truth,pred,act)
    if kind=='F4':
        ref=ref1[rep,budget,arm]
        for k in ['R_MAE','K_MAE','MA_MAE','angle_MAE']:
            assert abs(scores[k]-float(ref[k]))<1.e-8,(rep,budget,arm,k,scores[k],ref[k])
        for rule,metrics in [('All report',pre),('Class-specific reporting gate',post)]:
            ref=ref2[rep,budget,arm,rule]
            for k in ['correct','issued','FN','FP','abnormal_released']:
                k2='reported' if k=='issued' else k
                assert metrics[k]==int(ref[k2]),(k,metrics[k],ref[k2])
            if rule=='All report':assert abs(scores['R2']-float(ref['R2']))<1e-9
    rec=dict(rep=rep,dev_n=budget,arm=arm,model=kind,**scores,pre_fn=pre['FN'],pre_fp=pre['FP'],pre_accuracy=pre['accuracy'],**post)
    return rec,z['score_Logistic'],truth,pred,src
def once(rep):
    rows=[];matched=[]
    for budget in [60,54]:
        for arm in arms:
            aa,bb=[evalone(rep,budget,arm,k) for k in ('F4','F3')]
            rows.extend([aa[0],bb[0]])
            np.testing.assert_array_equal(aa[2],bb[2]);np.testing.assert_array_equal(aa[4],bb[4])
            common=np.flatnonzero(np.isfinite(aa[1])&np.isfinite(bb[1]))
            assert len(common)>0
            for obj in (aa,bb):
                order=common[np.argsort(obj[1][common],kind='stable')]
                for percent in range(5,101,5):
                    k=max(1,int(math.floor(len(order)*percent/100+0.5)))
                    keep=np.zeros(220,bool);keep[order[:k]]=True
                    matched.append(dict(rep=rep,dev_n=budget,arm=arm,model=obj[0]['model'],percent=percent,ncommon=len(order),**stats(obj[2],obj[3],keep)))
    write(dest/('rank%02d.csv'%rep),matched)
    write(dest/('r%02d.csv'%rep),rows)
    return rows
for j,rep in enumerate(range(i0,int(sys.argv[7]) if len(sys.argv)>7 else 100,nw)):
    if (dest/('r%02d.csv'%rep)).exists():continue
    rows=once(rep)
    if j==0 or j%5==4:print('finished',i0,rep,round(time.perf_counter()-t0,2),flush=True)
print('done',i0,round(time.perf_counter()-t0,2),flush=True)
