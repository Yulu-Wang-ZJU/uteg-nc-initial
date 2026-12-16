"""Draw Figure S2b from the Huzhou aggregate table. No record-level data."""
from pathlib import Path
import argparse, csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.font_manager import FontProperties
def draw(source, output):
    with source.open(encoding='utf-8-sig', newline='') as f:
        data = {(x['arm'], x['rule']): x for x in csv.DictReader(f)
                if x['mode'] == 'full_local' and x['rule'] in ('original', 'LOO95')}
    assert len(data) == 6
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = 'Times New Roman' if 'Times New Roman' in available else 'DejaVu Serif'
    plt.rcParams.update({'font.family': family, 'font.size':10.5,'pdf.fonttype':42, 'axes.linewidth':.6,
                         'axes.labelcolor':'#182e3d','xtick.color':'#263c4c','ytick.color':'#263c4c'})
    fig, axs = plt.subplots(1,3,figsize=(7.8,2.42))
    fig.subplots_adjust(left=.184,right=.977,bottom=.175,top=.691,wspace=.24)
    targets=['SA_to_HZ','HB_to_HZ','SA+HB_to_HZ']
    specs=[('accuracy','Accuracy (%)',81,98,5),('reporting_rate','Reporting rate (%)',76,102,5),
           ('FNR','FNR (%)',-2.6,23,5)]
    colors=['#8c572a','#006b6b']
    for i,(ax,(metric,title,start,end,step)) in enumerate(zip(axs,specs)):
        ax.set(xlim=(start,end), ylim=(-.52,2.52))
        ax.set_title(title,fontsize=11,pad=5,fontweight='bold',color='#162e3b')
        ax.set_yticks([2,1,0],['SAHZU','Hubei','SAHZU + Hubei'] if not i else ['','',''])
        ax.tick_params(axis='y',length=0,pad=6)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.tick_params(axis='x',labelsize=9.5,length=2.5)
        ax.spines[['left','top','right']].set_visible(False)
        ax.spines['bottom'].set_color('#a4b3bb')
        ax.grid(axis='x', color='#dee4e8',linewidth=.55)
        ax.set_axisbelow(True)
        for j,arm in enumerate(targets):
            ax.axhline(2-j,color='#e6ebee',linewidth=.6,zorder=0)
            for n,k in enumerate(('original','LOO95')):
                rec=data[arm,k]
                x=float(rec[metric+'_mean_pct'])
                err=float(rec[metric+'_sd_pct'])
                ax.errorbar(x,2-j+(.115 if not n else -.115),xerr=err,fmt=['o','s'][n],color=colors[n],
                           mfc='white' if not n else colors[n],mew=1.2,ms=5.3,elinewidth=1,capsize=2.6)
    fig.text(.17,.762,'Source',ha='right',va='center',fontsize=11,fontweight='bold',color='#162e3b')
    handles=[Line2D([],[],marker=mk,mfc=face,color=co,linestyle='none',ms=5.6,mew=1.2)
             for mk,co,face in [('o',colors[0],'white'),('s',colors[1],colors[1])]]
    fig.legend(handles,['Original gate','Gate with additional low-MA checks'],loc='upper center',
               bbox_to_anchor=(.52,1.015),ncol=2,frameon=False,handletextpad=.25,columnspacing=2.8)
    fig.savefig(output,metadata={'CreationDate': None,'Title':'Additional low-MA checks at Huzhou'})
    plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('table',type=Path)
    ap.add_argument('output',type=Path)
    a=ap.parse_args()
    draw(a.table,a.output)
