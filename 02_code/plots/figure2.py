"""Rebuild Figure 2 from the controlled single-evaluation files and fit diagnostics."""
from plot_common import plot_arguments, font
import csv
import numpy as np
import figure2_panels as mod

R, W = plot_arguments(__doc__)
SERIF = font("Times New Roman")
plt=mod.plt
def read(name):
 with (R/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
ex=mod.load(R/'individual/TEN_EXAMPLES.npz')
sel=[list(ex['arms']).index(a) for a in mod.ARMS]
zz=[mod.load(R/f'individual/{a}.npz') for a in mod.ARMS]
rows=zz[0]['test'];y=zz[0]['truth_four'][:,2]
assert len(rows)==244==len(set(rows))
pp=[z['prediction'][None] for z in zz]
ms=[mod.metrics(y,p) for p in pp]
examples=ex['rows'];jex=np.array([list(rows).index(i) for i in examples])
np.testing.assert_array_equal(y[jex],ex['reference_readouts'][:,2])
np.testing.assert_array_equal(ex['predicted_readouts'][sel],np.stack([z['prediction_four'][jex] for z in zz]))
t=ex['time_minutes'];curves=ex['predicted_curves'][sel]
computed,_=mod.reconstruct_teg(ex['predicted_readouts'][sel],t)
np.testing.assert_allclose(curves,computed,atol=1e-10)
for arm,z,m in zip(mod.ARMS,zz,ms):
 np.testing.assert_array_equal(z['test'],rows);np.testing.assert_array_equal(z['truth_four'][:,2],y)
 s=next(r for r in read('Supplement_fixed244.csv') if r['arm']==arm and r['rule']=='All report')
 for k1,k2,scale in [('mae','MAE',1),('r2','R2',1),('fnr','FNR_pct',100),('fpr','FPR_pct',100),('agreement','accuracy_pct',100)]:
  np.testing.assert_allclose(float(s[k2]),m[k1]*scale,atol=1.e-10)
 cm=np.array(m['confusion'])
 for x in [r for r in read('Fig2F_confusion.csv') if r['arm']==arm]:
  a,b=[['low','normal','high'].index(x[k]) for k in ['reference','prediction']]
  assert int(x['count'])==cm[a,b] and int(x['row_total'])==sum(cm[a])
  np.testing.assert_allclose(float(x['row_pct']),100*cm[a,b]/sum(cm[a]))
 print(arm, m['mae'],m['r2'],m['confusion'])
u=[mod.states(z['prediction']) for z in zz]
assert np.array_equal(u[1],u[2]) and np.sum(u[0]!=u[1])==1
def metric(y,p):return [mod.metrics(y,z) for z in p]
mod.record_metrics=metric
d={'x':np.zeros((478,4)),'medical':np.zeros((478,4))}
full=[r for r in read('fit_check.csv') if r['window_seconds']=='900']
assert len(full)==len({r['record'] for r in full})==478
# fit_check is written in the same protocol order as the indexed test arrays.
d['x'][:,1]=[float(row['B_V']) for row in full]
d['medical'][rows,2]=y
B=d['x'][rows,1]
coef=np.linalg.lstsq(np.c_[np.ones(len(B)),B],y,rcond=None)[0];fit=coef[0]+coef[1]*B;r2=1-((y-fit)**2).sum()/((y-y.mean())**2).sum()
c=read('Fig2C_descriptive_B_MA.csv')[0]
np.testing.assert_allclose([float(c[k]) for k in ['intercept','slope','R2']],[*coef,r2])
def rebuild(data):
 out=np.zeros((478,data.shape[1]),dtype=data.dtype);out[examples]=data
 return out
signals={k:rebuild(ex[z]) for k,z in [('observed_mask','uteg_mask'),('uteg_voltage','uteg')]}
teg={k:rebuild(ex[z]) for k,z in [('teg_mask','reference_mask'),('teg_time','reference_time'),('teg','reference_teg')]}
mod.STYLE.update({'font.family':SERIF,'mathtext.fontset':'custom',
                  'mathtext.rm':SERIF,'mathtext.it':SERIF+':italic',
                  'mathtext.bf':SERIF+':bold','mathtext.fallback':None})
def save(fig,name):
 from matplotlib.text import Text
 scatter=[a for a in fig.axes if a.get_title() in ('Target-only','Single-source','Dual-source') and not len(a.images)]
 mats=[a for a in fig.axes if len(a.images)]
 assert len(scatter)==3 and len(mats)==2
 for a,x in zip(scatter,[.066,.239,.412]):
  a.set_position([x,.245,.140,.117])
 for j,(a,x) in enumerate(zip(mats,[.640,.818])):
  a.set_position([x,.245,.163,.117])
  if j:a.set_yticklabels([])
  a.set_title(a.get_title(),fontsize=7.1,pad=5)
 for item in list(fig.texts):
  s=item.get_text()
  if s=='E':item.set_position((.018,.393))
  elif s=='F':item.set_position((.572,.393))
  elif s=='TEG MA (mm)':item.set_position((.309,.210))
  elif s=='Predicted state':item.set_position((.8105,.210))
  elif s.startswith('Agreement '):item.remove()
 for item in fig.findobj(match=Text):
  item.set_fontfamily(SERIF)
  if item.get_text():item.set_fontsize(max(6.5,item.get_fontsize()))
 fig.savefig(W/f'{name}.pdf',dpi=400,bbox_inches='tight',pad_inches=.04)
 plt.close(fig)
mod.save=save
with plt.rc_context(mod.STYLE):mod.main_figure(d,rows,y,pp,ms,teg,examples,B,coef,r2,t,curves,signals)
