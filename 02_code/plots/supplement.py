"""Plot this rerun from its exported CSV tables, without access to any waveform."""
import numpy as np, csv, shutil
import pymupdf as fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_common import plot_arguments, font
D, F = plot_arguments(__doc__)
SANS = font("Arial")
plt.rcParams.update({'font.family':SANS,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
def read(name):
 with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def filt(rows,**kwargs):
 return [r for r in rows if all(r[k]==str(v) for k,v in kwargs.items())]
def one(rows,**kwargs):
 block=filt(rows,**kwargs)
 assert len(block)==1, (kwargs,len(block))
 r=block[0];assert r['repeats']=='100'
 return r
def save(fig,name):
 target=F/(name+'.pdf')
 fig.savefig(target,dpi=250,bbox_inches='tight')
 plt.close(fig)
 with fitz.open(target) as doc:
  assert len(doc)==1
  page=doc[0]
  assert all(page.rect.contains(fitz.Rect(b[:4])) for b in page.get_text('blocks'))
  print(name,page.rect)
def vals(rr,key,pct=False):
 suffix='_pct' if pct else ''
 ms=np.array([float(r[key+'_mean'+suffix]) for r in rr])
 sd=np.array([float(r[key+'_sd'+suffix]) for r in rr])
 assert all(r[key+'_valid_n']=='100' for r in rr)
 assert np.isfinite(ms).all() and np.isfinite(sd).all() and (sd>=0).all()
 return ms,sd
def eb(ax,rr,key,x=None,y=None,percent=False,**kwargs):
 ms,sd=vals(rr,key,percent)
 if y is None:
  pl=ax.errorbar(x,ms,yerr=sd,**kwargs); dim=1
 else:
  pl=ax.errorbar(ms,y,xerr=sd,**kwargs);dim=0
 np.testing.assert_allclose(pl.lines[0].get_data()[dim],ms)
 seg=np.array(pl.lines[-1][0].get_segments())[:,:,dim]
 np.testing.assert_allclose(seg[:,0],ms-sd)
 np.testing.assert_allclose(seg[:,1],ms+sd)
arms=['HZ_to_SA','HZ+HB_to_SA'];titles=['Single source','Dual source']
arm9=['SA_to_HZ','HB_to_HZ','SA+HB_to_HZ','SA_to_HB','HZ_to_HB','SA+HZ_to_HB','HZ_to_SA','HB_to_SA','HZ+HB_to_SA']
labels=[a.replace('_to_',' → ') for a in arm9]
rule='Class-specific reporting gate'
nine=read('Supplement_nine_reporting')
rr=[one(nine,mode='full_local',rule=rule,arm=a) for a in arm9]
abstr=read('Abstract_nine_configurations')
fig,axs=plt.subplots(1,3,figsize=(9,4),sharey=True)
for ax,key in zip(axs,['accuracy','reporting_rate','FNR']):
 for field in ['mean','sd']:
  k=key+'_'+field+'_pct'
  assert all(float(z[k])==float(one(abstr,arm=z['arm'])[k]) for z in rr)
 eb(ax,rr,key,y=range(9),percent=True,fmt='o',capsize=3)
 ax.set(yticks=range(9),yticklabels=labels,xlabel=key.replace('_',' ')+' (%)',xlim=(-2,105))
axs[0].invert_yaxis()
fig.tight_layout()
save(fig,'S2_nine_direction_report')
controls=read('Supplement_nine_controls');maps=read('Supplement_nine_mapping')
methods=['Ridge','Kernel Ridge','Partial least squares','Support-vector regression','Multilayer perceptron','TabTransformer']
short=['Ridge','KRR','PLS','SVR','MLP','TT'];keys=['R_MAE','K_MAE','MA_MAE','angle_MAE']
axis_labels=['R MAE (min)','K MAE (min)','MA MAE (mm)','Angle MAE (deg)']
rawmap=read('Table1_repeats')
for page in range(3):
 fig,axs=plt.subplots(3,4,figsize=(9,7))
 fig.subplots_adjust(hspace=.65,wspace=.4,left=.10,right=.98,bottom=.10,top=.95)
 for row,a in enumerate(arm9[page*3:page*3+3]):
  rr=[one(controls,mode='full_local',arm=a,panel='mapping',method=m) for m in methods]
  for col,k in enumerate(keys):
   if a in arms:
    for r in rr:
     sub=filt(rawmap,dev_records=60,arm=a,panel='mapping',method=r['method'])
     assert sorted(int(z['rep']) for z in sub)==list(range(100))
     x=np.array([float(z[k]) for z in sub])
     np.testing.assert_allclose([x.mean(),x.std(ddof=1)],[float(r[k+'_mean']),float(r[k+'_sd'])])
   ax=axs[row,col]
   eb(ax,rr,k,x=range(6),fmt='o',capsize=2,ms=3)
   ax.set(xticks=range(6),xticklabels=short,ylabel=axis_labels[col])
   ax.tick_params(axis='x',rotation=60,labelsize=6)
   if col==0:ax.set_title(a.replace('_to_',' → '),loc='left',fontsize=8)
 save(fig,f'S3_mapping_{page+1}')
fig,axs=plt.subplots(1,4,figsize=(10,4.5),sharey=True)
deltas=[]
for col,k in enumerate(keys):
 ax=axs[col]
 for i,a in enumerate(arm9):
  rr=[one(maps,mode='full_local',arm=a,stage=st) for st in ['unadapted','adapted']]
  ms,_=vals(rr,k)
  if k=='MA_MAE':deltas.append(ms[0]-ms[1])
  ax.plot(ms,[i,i],color='#aaaaaa')
  for j,c in enumerate(['#b57b31','#3978A8']):
   eb(ax,rr[j:j+1],k,y=[i],fmt='o',color=c,capsize=2)
 ax.set(yticks=range(9),yticklabels=labels,xlabel=axis_labels[col])
fig.text(.60,.99,'Orange: source prediction    Blue: after local correction',ha='center',fontsize=9)
fig.tight_layout(rect=[0,0,1,.96]);save(fig,'S4_paired_adaptation')
print('MA error reduction',min(deltas),max(deltas))
rounds=read('Table2_repeats')
fig,axs=plt.subplots(1,2,figsize=(7.2,3.4))
for ax,b in zip(axs,[54,60]):
 for arm,title,c in zip(arms,titles,['#3978A8','#B17636']):
  rr=sorted(filt(rounds,dev_records=b,arm=arm,rule=rule),key=lambda r:int(r['rep']))
  assert [int(r['rep']) for r in rr]==list(range(100))
  values=np.array([[100*float(r['reporting_rate']),100*float(r['accuracy'])] for r in rr])
  np.testing.assert_allclose(values,[[100*int(r['reported'])/int(r['n']),100*int(r['correct'])/int(r['reported'])] for r in rr])
  other=one(nine,arm=arm,mode='full_local' if b==60 else 'sampled90',rule=rule)
  for i,k in enumerate(['reporting_rate','accuracy']):
   np.testing.assert_allclose([values[:,i].mean(),values[:,i].std(ddof=1)],[float(other[k+'_mean_pct']),float(other[k+'_sd_pct'])])
  obj=ax.scatter(*values.T,s=12,alpha=.6,label=title,color=c)
  np.testing.assert_allclose(obj.get_offsets(),values)
 ax.set(xlabel='Reporting rate (%)',ylabel='Accuracy (%)',title='90% development sampling' if b==54 else 'Full development pool')
 ax.legend(fontsize=7,loc='best')
fig.tight_layout();save(fig,'S9_seed_stability')
lb=read('Supplement_budgets')
fig,axs=plt.subplots(1,2,figsize=(7.2,3.3),sharey=True)
for ax,arm,title in zip(axs,arms,titles):
 for a,l,c in [(arm,title,'#3978A8'),('target_only_Ridge','Target-only Ridge','#B17636'),('target_only_SA','Target-only RBF','#348976')]:
  rr=[one(lb,arm=a,budget=b) for b in [20,40,60]]
  eb(ax,rr,'MAE',x=[20,40,60],marker='o',capsize=3,label=l,color=c)
 ax.set(xlabel='Local development records',ylabel='MAE (mm)',xticks=[20,40,60],title=title);ax.legend(fontsize=7)
fig.tight_layout();save(fig,'S12_label_budget')
shutil.copyfile(F/'S12_label_budget.pdf',F/'S8_adaptation_budget.pdf')
