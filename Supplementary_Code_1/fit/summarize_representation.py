"""Validate all 100 matched repeats and produce aggregate CSVs. No training and no trial selection."""
import os,math,sys,json,csv
from statistics import mean,stdev
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np
wk,dest=map(Path,sys.argv[1:3])
def rows(f):
    with f.open(encoding='utf-8-sig') as fh:return list(csv.DictReader(fh))
def out(name,rs):
    with (dest/name).open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rs[0]))
        w.writeheader();w.writerows(rs)
def paired(a,b,columns,label):
    z=dict(**label)
    for k,scale in columns:
        ids=[i for i,(l,r) in enumerate(zip(a,b)) if l[k] and r[k]]
        for tag,func in [('F3',lambda l,r:l),('F4',lambda l,r:r),('F4_minus_F3',lambda l,r:r-l)]:
            v=[scale*func(float(a[i][k]),float(b[i][k])) for i in ids]
            name=tag+'_'+k+('_pct' if scale==100 else '')
            z[name+'_mean']=mean(v) if v else None
            z[name+'_sd']=stdev(v) if len(v)>1 else None
        z[k+'_valid_pairs']=len(ids)
    return z
fits=np.concatenate([np.load(wk/('prefit%d.npz'%part),allow_pickle=False)['a'] for part in (0,1)])
fits=fits[np.argsort(fits[:,0])]
np.testing.assert_array_equal(fits[:,0],np.arange(478))
assert np.isfinite(fits).all()
centers=np.load(Path(sys.argv[3])/'data/analysis_inputs/DATA15_CURRENT.npz',allow_pickle=False)['centers']
sig=[]
for c in ['All','SAHZU','Huzhou','Hubei']:
    v=fits if c=='All' else fits[centers==c]
    row=dict(centre=c,records=len(v),f3_solver_success=int(v[:,5].sum()),f3_other=len(v)-int(v[:,5].sum()))
    for k,j in [('F3_signal_MAE_V',6),('F4_signal_MAE_V',7),('F3_signal_R2',8),('F4_signal_R2',9)]:
        row[k+'_median']=np.median(v[:,j])
        row[k+'_mean']=np.mean(v[:,j])
    sig.append(row)
print('Fit',sig[0])
out('08_fit_summary.csv',sig)
allr=[];rank=[]
for i in range(100):
    m=rows(wk/'paired'/('r%02d.csv'%i))
    r=rows(wk/'paired'/('rank%02d.csv'%i))
    assert len(m)==8 and len(r)==160
    assert all(int(t['rep'])==i and int(t['n'])==220 for t in m+r)
    allr.extend(m);rank.extend(r)
assert len({(x['rep'],x['arm'],x['dev_n'],x['model']) for x in allr})==800
assert len({(x['rep'],x['arm'],x['dev_n'],x['model'],x['percent']) for x in rank})==16000
out('09_fit_mapping_800_rows.csv',allr)
out('10_fit_matched_rank_16000_rows.csv',rank)
stats=[];contrasts=[];ranks=[]
for b in ['60','54']:
    for arm in ['HZ_to_SA','HZ+HB_to_SA']:
        def groups(rr):
            a,c=[[t for t in rr if t['dev_n']==b and t['arm']==arm and t['model']==f] for f in ['F3','F4']]
            assert all([int(t['rep']) for t in ar]==list(range(100)) for ar in (a,c))
            return a,c
        x,y=groups(allr)
        for block in [x,y]:
            q=dict(dev_n=b,arm=arm,model=block[0]['model'],repeats=len(block),no_FN_rounds=sum(int(t['FN'])==0 for t in block),
                no_normal_rounds=sum(int(t['normal_reports'])==0 for t in block),zero_abnormal_denominator_rounds=sum(int(t['abnormal_released'])==0 for t in block))
            for n in ['R_MAE','K_MAE','MA_MAE','angle_MAE','R2','pre_accuracy','accuracy','reporting_rate','FNR','FPR']:
                scalar=100 if n in ('accuracy','reporting_rate','FNR','FPR','pre_accuracy') else 1
                key=n+('_pct' if scalar==100 else '')
                v=[float(t[n])*scalar for t in block if t[n]]
                q[key+'_mean']=mean(v) if v else None
                q[key+'_sd']=stdev(v) if len(v)>1 else None
                q[key+'_valid_n']=len(v)
            for n in ['pre_fn','pre_fp','FN','FP','issued','normal_reports','correct','abnormal_released','withheld_error','withheld_correct','low_correct','high_correct','abnormal_total']:
                q[n]=sum(int(t[n]) for t in block)
            print(b,arm,q['model'],[round(q[x],4) for x in ['MA_MAE_mean','R2_mean','accuracy_pct_mean','reporting_rate_pct_mean','FNR_pct_mean','FPR_pct_mean','FN','abnormal_released','zero_abnormal_denominator_rounds']])
            stats.append(q)
        contrasts.append(paired(x,y,[(n,1) for n in ['R_MAE','K_MAE','MA_MAE','angle_MAE','R2','FN','FP']]+[(n,100) for n in ['accuracy','reporting_rate','FNR','FPR']],dict(dev_n=b,arm=arm)))
        for pct in range(5,101,5):
            a0,b0=groups([r for r in rank if int(r['percent'])==pct])
            assert all(aa['issued']==bb['issued'] and aa['ncommon']==bb['ncommon'] for aa,bb in zip(a0,b0))
            ranks.append(paired(a0,b0,[('accuracy',100),('reporting_rate',100),('FN',1),('FP',1)],dict(dev_n=b,arm=arm,matched_pct=pct,min_common=min(int(r['ncommon']) for r in a0))))
out('11_fit_summary_by_arm.csv',stats)
out('12_fit_paired_differences.csv',contrasts)
out('13_fit_matched_rank_summary.csv',ranks)
