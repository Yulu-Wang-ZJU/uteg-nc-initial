"""Independent checks of the supplementary aggregate files. No clinical data needed."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import math
import additional_gates

root = Path(__file__).resolve().parent
folder = root / 'aggregate'

def check(ok, message):
    if not ok:
        raise ValueError(message)

def read(n):
    with next(folder.glob(f'{n:02d}_*.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def compare(a,b):
    if b is None:
        check(a=='', 'Expected missing value')
    else:
        check(math.isclose(float(a),b,rel_tol=1e-10,abs_tol=1e-10), 'Mismatch in summary')

def paired(row, left, right, items):
    for k in items:
        percent=k in ('accuracy','reporting_rate','FNR','FPR')
        s=100 if percent else 1
        v=[(float(a[k]),float(b[k])) for a,b in zip(left,right) if a[k] and b[k]]
        check(int(row[k+'_valid_pairs'])==len(v),'paired denominator')
        for tag,f in [('F3',lambda x,y:x),('F4',lambda x,y:y),('F4_minus_F3',lambda x,y:y-x)]:
            values=[s*f(x,y) for x,y in v]
            name=tag+'_'+k+('_pct' if percent else '')
            compare(row[name+'_mean'],mean(values) if values else None)
            compare(row[name+'_sd'],stdev(values) if len(values)>1 else None)

def main():
    manifest=(root/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in manifest:
        sha,rel=line.split('  ',1)
        fn=(root/rel).resolve()
        check(fn.is_relative_to(root) and hashlib.sha256(fn.read_bytes()).hexdigest()==sha, 'Digest mismatch '+rel)
    check(len(list(folder.glob('*.csv')))==15,'Aggregate file count')
    additional_gates.check(folder)
    fits,raw,ranks,summaries,diffs,match=map(read,range(8,14))
    check([len(x) for x in (fits,raw,ranks,summaries,diffs,match)]==[4,800,16000,8,4,80],'Fit table lengths')
    check({x['centre']:int(x['records']) for x in fits}=={'All':478,'SAHZU':304,'Huzhou':95,'Hubei':79},'cohorts')
    for x in fits:
        check(int(x['f3_solver_success'])+int(x['f3_other'])==int(x['records']),'solver totals')
    grouped=defaultdict(dict)
    for x in raw+ranks:
        key=x['dev_n'],x['arm'],x['model'],int(x.get('percent',0))
        rep=int(x['rep'])
        check(rep not in grouped[key] and int(x['n'])==220,'duplicate or incorrect test count')
        grouped[key][rep]=x
        for k,n,d in [('reporting_rate','issued','n'),('accuracy','correct','issued'),('FNR','FN','abnormal_released'),('FPR','FP','normal_den')]:
            den=int(x[d]) if d!='normal_den' else int(x['issued'])-int(x['abnormal_released'])
            compare(x[k],int(x[n])/den if den else None)
    keys={(str(b),a,f,p) for b in (60,54) for a in ('HZ_to_SA','HZ+HB_to_SA') for f in ('F3','F4') for p in range(0,101,5)}
    check(set(grouped)==keys and all(set(x)==set(range(100)) for x in grouped.values()),'Missing fit or repeat')
    def get(row,model,pct=0):
        mapping=grouped[(row['dev_n'],row['arm'],model,pct)]
        return [mapping[i] for i in range(100)]
    for x in summaries:
        group=get(x,x['model'])
        for k in ['R_MAE','K_MAE','MA_MAE','angle_MAE','R2','pre_accuracy','accuracy','reporting_rate','FNR','FPR']:
            rate=k in ('accuracy','reporting_rate','FNR','FPR','pre_accuracy')
            v=[float(y[k])*(100 if rate else 1) for y in group if y[k]]
            name=k+('_pct' if rate else '')
            compare(x[name+'_mean'],mean(v) if v else None)
            compare(x[name+'_sd'],stdev(v) if len(v)>1 else None)
            compare(x[name+'_valid_n'],len(v))
        for k in ['pre_fn','pre_fp','FN','FP','issued','normal_reports','correct','abnormal_released','withheld_error','withheld_correct','low_correct','high_correct','abnormal_total']:
            compare(x[k],sum(int(z[k]) for z in group))
        compare(x['no_FN_rounds'],sum(int(z['FN'])==0 for z in group))
    for x in diffs:
        paired(x,get(x,'F3'),get(x,'F4'),['R_MAE','K_MAE','MA_MAE','angle_MAE','R2','FN','FP','accuracy','reporting_rate','FNR','FPR'])
    for x in match:
        pct=int(x['matched_pct'])
        left,right=[get(x,m,pct) for m in ('F3','F4')]
        check(all(a['issued']==b['issued'] and a['ncommon']==b['ncommon'] for a,b in zip(left,right)),'rank matching')
        compare(x['min_common'],min(int(y['ncommon']) for y in left))
        paired(x,left,right,['accuracy','reporting_rate','FN','FP'])
    print('Checked 800 paired-study rows and 16,000 matched-rank rows, including denominators and sample SDs.')

if __name__=='__main__':
    main()
