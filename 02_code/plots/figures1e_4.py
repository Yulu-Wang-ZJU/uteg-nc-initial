"""Draw Figure 4 and the two data plots in Figure 1e as a separate file."""
from plot_common import plot_arguments, font
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

r, out = plot_arguments(__doc__)
SERIF = font("Times New Roman")
f4 = "Figure4_main_pair.pdf"
def rows(n):
 with (r/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
cap=rows('Fig4_matched_comparisons.csv')
mini=rows('Fig1E_inset.csv')
assert len(mini)==6 and len(cap)==36 and all(row in cap for row in mini)
figstyle={'font.family':SERIF,'font.size':8.3,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False}
plt.rcParams.update(figstyle)
fig,axes=plt.subplots(2,2,figsize=(7.2,5.5));fig.subplots_adjust(hspace=.55,wspace=.32,bottom=.14)
for j,(cond,metric,levels) in enumerate([('fixed_reporting_rate','accuracy',[10,20,40]),('matched_observed_accuracy','reporting_rate',[85,90,95]),('fixed_reporting_rate','FNR',[10,20,40]),('matched_observed_accuracy','FNR',[85,90,95])]):
 ax=axes.flat[j]
 for k,l in enumerate(levels):
  data=sorted([t for t in cap if t['condition']==cond and t['metric']==metric and float(t['level_pct'])==l],key=lambda t:int(t['time_min']))
  assert len(data)==3 and [int(t['time_min']) for t in data]==[5,10,15]
  assert all(t['Fig4_panel']=='ABCD'[j] and int(t['valid_n'])>0 for t in data)
  y=np.array([float(t['mean_pct']) for t in data]);sd=np.array([float(t['sd_pct']) for t in data])
  obj=ax.errorbar([5,10,15],y,yerr=sd,color=['#3978A8','#B17636','#348976'][k],marker=['o','s','^'][k],capsize=2,lw=1.3,label=f'{l:g}% '+('reporting rate' if cond=='fixed_reporting_rate' else 'accuracy'))
  assert np.array_equal(obj[0].get_ydata(),y)
  assert np.allclose(np.array(obj[2][0].get_segments())[:,:,1],np.column_stack((y-sd,y+sd)))
  lim=(74,103) if j==0 else (-22,118)
  assert min(y-sd)>lim[0] and max(y+sd)<lim[1]
 ax.set(xticks=[5,10,15],xlim=(4,16),ylim=lim,xlabel='Observation time (min)',ylabel={'accuracy':'Accuracy (%)','reporting_rate':'Reporting rate (%)','FNR':'FNR (%)'}[metric])
 ax.legend(fontsize=7.1,loc='lower right' if j<2 else 'lower left')
 ax.text(-.18,1.07,'ABCD'[j],transform=ax.transAxes,fontweight='bold',fontsize=11)
# Effective repeats for each conditional FNR, in the order used by each legend.
for j,levels in [(2,(10,20,40)),(3,(85,90,95))]:
 ax=axes.flat[j]
 col=['#3978A8','#B17636','#348976']
 label='Reporting rate' if j==2 else 'Accuracy'
 table_rows=[]
 for v in levels:
  sel=sorted([t for t in cap if t['Fig4_panel']=='ABCD'[j] and int(float(t['level_pct']))==v],key=lambda t:int(t['time_min']))
  assert len(sel)==3
  table_rows.append([str(v)+'%']+[t['valid_n'] for t in sel])
 ax.text(.5,-.395,'Repeats contributing to FNR (out of 100)',ha='center',va='center',fontsize=8.1,transform=ax.transAxes)
 tab=ax.table(cellText=table_rows,colLabels=[label,'5 min','10 min','15 min'],colWidths=[.376,.208,.208,.208],cellLoc='center',bbox=[-.03,-1.033,1.06,.542])
 tab.auto_set_font_size(False)
 tab.set_fontsize(8.1)
 for (row,c),cell in tab.get_celld().items():
  cell.set_edgecolor('#CCD3DB')
  cell.set_linewidth(.45)
  cell.visible_edges='horizontal' if not row else 'B'
  if not row: cell.set_text_props(weight='bold')
  if not c and row: cell.set_text_props(color=col[row-1],weight='bold')
fig.savefig(out/f4,dpi=250,bbox_inches='tight')
plt.close(fig)

# The workflow artwork is separate. These insets show the six means in its data panels.
fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.1))
for ax, panel, title, label, lower, color in (
    (axes[0], "A", "At 40% reporting rate", "Accuracy (%)", 80, "#4B866D"),
    (axes[1], "B", "At 90% accuracy", "Reporting rate (%)", 0, "#A06072"),
):
    points = sorted((x for x in mini if x["Fig4_panel"] == panel), key=lambda x: int(x["time_min"]))
    assert [int(x["time_min"]) for x in points] == [5, 10, 15]
    ax.plot([5, 10, 15], [float(x["mean_pct"]) for x in points], marker="o", color=color)
    ax.set(title=title, ylabel=label, xlabel="Observation time (min)", xticks=[5, 10, 15],
           xlim=(2.5, 17.5), ylim=(lower, 102), yticks=[lower, (lower + 100) / 2, 100])
    ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(out / "Figure1e_insets.pdf", bbox_inches="tight")
plt.close(fig)
