"""Draw Figure 3 after checking the working points against the repeat summaries."""
from plot_common import plot_arguments, font
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv, math

R, F = plot_arguments(__doc__)
SERIF = font("Times New Roman")
SANS = font("Arial")
def load(n):
 with (R / f'{n}.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rule_id(k):return {'Boundary distance':'Boundary','Logistic regression':'Logistic','Class-specific reporting gate':'common_B'}.get(k,k)
def choose(rows,**kw):return [x for x in rows if all(x.get(k)==v for k,v in kw.items())]
def one(rows,**kw):
 a=choose(rows,**kw);assert len(a)==1,(kw,len(a));return a[0]
plt.rcParams.update({'font.family':SANS,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
def save(fig,n):
 if n=='Figure3_reporting':
  from matplotlib.text import Text
  for item in fig.findobj(match=Text):
   item.set_fontfamily(SERIF)
   if item.get_text():item.set_fontsize(max(6.5,item.get_fontsize()))
 fig.savefig(F/f'{n}.pdf',dpi=250,bbox_inches='tight')
 plt.close(fig)
arms=['HZ_to_SA','HZ+HB_to_SA'];titles=['Single source','Dual source']
colors={'All report':'#666666','Boundary':'#396F9D','Logistic':'#2A8D7A','HGB':'#BA7D28','common_B':'#9B528F'}
labels={'All report':'All','Boundary':'Boundary','Logistic':'Logistic','HGB':'HGB','common_B':'Class-specific\nreporting gate'}
rules=list(colors)
# Figure 3: all quantities summarize the same 100 repeats, budget=60.
cur=load("Fig3AB_curves")
ops=load("Fig3CD_working_points")
table=load("Table2_reporting")
details=load("Table2_repeats")
for data in (cur,ops,table,details):
 for r in data:r["rule"]=rule_id(r["rule"])
assert len(cur)==120 and len(ops)==10
for arm in arms:
 before={int(r["rep"]):int(r["correct"]) for r in choose(details,arm=arm,dev_records="60",rule="All report")}
 assert sorted(before)==list(range(100))
 for rule in rules:
  row=one(ops,arm=arm,rule=rule)
  t=one(table,arm=arm,rule=rule)
  rr=choose(details,arm=arm,dev_records="60",rule=rule)
  assert sorted(int(r['rep']) for r in rr)==list(range(100))
  for name,get in [('FP_released_n',lambda r:int(r['FP'])),('FN_released_n',lambda r:int(r['FN'])),('reporting_pct',lambda r:100*int(r['reported'])/int(r['n'])),('accuracy_pct',lambda r:100*int(r['correct'])/int(r['reported'])),('correct_retained_pct',lambda r:100*int(r['correct'])/before[int(r['rep'])])]:
   v=np.array([get(r) for r in rr])
   assert int(row[name+'_valid_n'])==100
   for key,value in [('mean',v.mean()),('sd',v.std(ddof=1))]:
    assert math.isclose(float(row[name+'_'+key]),value,abs_tol=1e-10)
    if name in ('reporting_pct','accuracy_pct'):
     field=('reporting_rate' if name=='reporting_pct' else 'accuracy')+'_'+key+'_pct'
     assert float(t[field])==float(f"{float(row[name+'_'+key]):.2f}")
  if rule=='common_B':assert all(int(r['FN'])==0 for r in rr)
  if rule in ('Logistic','Boundary','HGB'):
   points=choose(cur,arm=arm,rule=rule)
   assert sorted(float(x['nominal_pct']) for x in points)==list(range(5,101,5))
   assert all(int(x['valid_n'])==int(x['reporting_valid_n'])==100 for x in points)
print('Validated 2 arms x 5 rules x 100 repeats and 120 points.')
fig=plt.figure(figsize=(7.2,7.0));gs=fig.add_gridspec(3,2,height_ratios=[1.5,1,1],hspace=.65,wspace=.30)
for col,arm in enumerate(arms):
 ax=fig.add_subplot(gs[0,col])
 for rule in ['Boundary','Logistic','HGB']:
  rows=sorted(choose(cur,arm=arm,rule=rule),key=lambda x:float(x['nominal_pct']))
  x=np.array([float(r['reporting_pct']) for r in rows]);y=np.array([float(r['accuracy_mean_pct']) for r in rows]);sd=np.array([float(r['accuracy_sd_pct']) for r in rows])
  ax.plot(x,y,label=labels[rule],color=colors[rule]);ax.fill_between(x,np.maximum(0,y-sd),np.minimum(100,y+sd),color=colors[rule],alpha=.08)
 for rule in ['All report','Boundary','Logistic','HGB']:
  r=one(ops,arm=arm,rule=rule)
  ax.scatter(float(r['reporting_pct_mean']),float(r['accuracy_pct_mean']),color=colors[rule],edgecolors='white',s=35,marker='D' if rule=='common_B' else 'o',zorder=4)
 ax.set(xlim=(45,102),ylim=(70,102),xlabel='Reporting rate (%)',ylabel='Accuracy (%)',title=titles[col]);ax.text(-.18,1.08,'AB'[col],transform=ax.transAxes,fontweight='bold',fontsize=11)
 if col==0:ax.legend(fontsize=7,loc='lower left')
 else:ax.text(.03,.05,'Points: Table 2 operating points',transform=ax.transAxes,fontsize=7)
 for sub in [0,1]:
  ax=fig.add_subplot(gs[sub+1,col])
  ys=[float(one(ops,arm=arm,rule=k)['correct_retained_pct_mean']) for k in rules]
  es=[float(one(ops,arm=arm,rule=k)['correct_retained_pct_sd']) for k in rules]
  if sub==0:
   for offset,metric,hatch in [(-.19,'FP',None),(.19,'FN','///')]:
    vv=[one(ops,arm=arm,rule=r) for r in rules]
    xx=np.arange(5)+offset; yy=[float(r[metric+'_released_n_mean']) for r in vv]; ee=[float(r[metric+'_released_n_sd']) for r in vv]
    ax.bar(xx,yy,color=[colors[k] for k in rules],width=.36,hatch=hatch,edgecolor='white',label={'FP':'False positives','FN':'False negatives'}[metric])
    ax.errorbar(xx,yy,yerr=ee,fmt='none',ecolor='#333333',capsize=1,lw=.6)
    for i,v in enumerate(yy):ax.text(xx[i],v+ee[i]+.8,'0' if v==0 else f'{v:.1f}',ha='center',fontsize=6,fontweight='bold' if v==0 and metric=='FN' and rules[i]=='common_B' else 'normal')
   ax.legend(fontsize=6,loc='lower center',bbox_to_anchor=(.5,1.025),ncol=2)
  else:
   ax.bar(range(5),ys,color=[colors[k] for k in rules],width=.68);ax.errorbar(range(5),ys,yerr=es,fmt='none',ecolor='#333333',capsize=2,lw=.7)
   for i,v in enumerate(ys):ax.text(i,v+es[i]+1.1,f'{v:.1f}',ha='center',fontsize=7)
  ticklabels=[labels[k]+('\n'+f"{float(one(ops,arm=arm,rule=k)['reporting_pct_mean']):.1f}%" if sub==1 else '') for k in rules]
  ax.set(xticks=range(5),xticklabels=ticklabels,ylabel='Incorrect predictions released (count)' if sub==0 else 'Correct predictions retained (%)',ylim=(0,45) if sub==0 else (0,112))
  ax.tick_params(axis='x',labelsize=7,rotation=25)
  if sub==0:ax.text(-.25,1.08,'CD'[col],transform=ax.transAxes,fontweight='bold',fontsize=11)
fig.subplots_adjust(left=.12,right=.99,bottom=.08,top=.96);save(fig,'Figure3_reporting')
