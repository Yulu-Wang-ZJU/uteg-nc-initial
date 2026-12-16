"""Figure 2 drawing and consistency checks. The current runner supplies examples and predictions."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ARMS=['target_only_SA','HZ_to_SA','HZ+HB_to_SA']

TITLES=['Target-only','Single-source transfer','Dual-source transfer']

MODEL_COLORS=['#4477AA','#CC6677','#228833']

MODEL_STYLES=['--',':','-.']

EXAMPLE_COLORS=['#4477AA','#EE6677','#228833','#CCBB44','#66CCEE',
                '#AA3377','#666666','#332288','#44AA99','#882255']

STYLE={'font.family':'Arial','font.size':7,'axes.titlesize':7.5,'axes.labelsize':7,
       'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.spines.top':False,
       'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,
       'svg.fonttype':'none','legend.frameon':False,'savefig.facecolor':'white'}

def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def states(y):return np.where(y<50,0,np.where(y>70,2,1))

def metrics(y,p):
    y=np.broadcast_to(y,np.asarray(p).shape).ravel();p=np.asarray(p).ravel()
    assert np.isfinite(y).all() and np.isfinite(p).all()
    t,h=states(y),states(p);cm=np.bincount(3*t+h,minlength=9).reshape(3,3)
    fn=int(cm[0,1]+cm[2,1]);fp=int(cm[1,0]+cm[1,2]);support=cm.sum(1)
    return dict(events=len(y),mae=float(np.mean(abs(p-y))),
        r2=float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)),
        rmse=float(np.sqrt(np.mean((p-y)**2))),agreement=float(np.trace(cm)/len(y)),
        fn=fn,fn_denominator=int(support[0]+support[2]),fnr=float(fn/(support[0]+support[2])),
        fp=fp,fp_denominator=int(support[1]),fpr=float(fp/support[1]),
        low_recall=float(cm[0,0]/support[0]),high_recall=float(cm[2,2]/support[2]),confusion=cm.tolist())

def axis_style(ax):
    ax.tick_params(length=3,width=.65,pad=2)
    ax.grid(False)

def letter(ax,value):ax.text(-.23,1.10,value,transform=ax.transAxes,fontsize=9,fontweight='bold',va='top')

def prediction_panels(fig,axes,y,pred,stats,labels='abcdef'):
    for j in range(3):
        a,b=axes[0,j],axes[1,j];p=pred[j]
        ref=np.broadcast_to(y,p.shape).ravel();flat=p.ravel()
        assert min(ref.min(),flat.min())>=30 and max(ref.max(),flat.max())<=90
        a.axvspan(50,70,color='#f1f3f4',zorder=0)
        a.plot([30,90],[30,90],color='#3E4A53',lw=.8,zorder=1)
        for cut in [50,70]:
            a.axvline(cut,color='#ADB4BA',lw=.55,ls='--');a.axhline(cut,color='#ADB4BA',lw=.55,ls='--')
        a.scatter(ref,flat,s=5,alpha=.32,color='#396B91',edgecolors='none',rasterized=False)
        a.set(xlim=(30,90),ylim=(30,90),xticks=[30,50,70,90],yticks=[30,50,70,90],
              xlabel='TEG MA (mm)',ylabel='Predicted MA (mm)',title=TITLES[j])
        a.text(.04,.96,f"MAE = {stats[j]['mae']:.2f} mm\n$R^2$ = {stats[j]['r2']:.3f}",
               transform=a.transAxes,va='top',fontsize=7,bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=1.5))
        cm=np.array(stats[j]['confusion']);norm=cm/cm.sum(1)[:,None]
        b.imshow(norm,cmap='Blues',vmin=0,vmax=1,aspect='auto',interpolation='nearest')
        for r in range(3):
            for c in range(3):
                b.text(c,r,f'{cm[r,c]:,}\n({norm[r,c]*100:.1f}%)',ha='center',va='center',fontsize=6.5,
                       color='white' if norm[r,c]>.58 else '#17283E')
        b.set(xticks=[0,1,2],yticks=[0,1,2],xticklabels=['Low','Normal','High'],
              yticklabels=['Low','Normal','High'],xlabel='Predicted state',ylabel='Reference state')
        b.tick_params(length=0)
        for spine in b.spines.values():spine.set_visible(False)
        b.text(.5,-.35,f"Agreement {100*stats[j]['agreement']:.2f}%\nFNR {100*stats[j]['fnr']:.2f}%  |  FPR {100*stats[j]['fpr']:.2f}%",
               ha='center',va='top',transform=b.transAxes,fontsize=7,linespacing=1.45)
        letter(a,labels[j]);letter(b,labels[3+j])
        axis_style(a)

def reconstruct_teg(readouts,time_minutes):
    """Invert the manuscript's delayed exponential using predicted R, K and MA.

    MA is the asymptote A. R and R+K are the 2 and 20 mm crossings.
    The three-parameter model has no independent angle or lysis parameter.
    No measured reference trajectory enters this function.
    """
    v=np.asarray(readouts,dtype=float);R,K,A=v[...,0],v[...,1],v[...,2]
    assert np.isfinite(v).all() and np.all(K>0) and np.all(A>20)
    beta=K/np.log((A-2)/(A-20))
    tau=R+beta*np.log1p(-2/A)
    assert np.all(tau>=0) and np.all(beta>0)
    t=np.asarray(time_minutes,dtype=float)
    curve=A[...,None]*(-np.expm1(-np.maximum(t-tau[...,None],0)/beta[...,None]))
    return curve,np.stack([tau,beta,A],axis=-1)

def measured_with_display_tail(ax,t,v,color,lw=1.,ls='-',zorder=4,tail_alpha=.40):
    """Extend short traces horizontally for display without modifying the measurements."""
    ax.plot(t,v,color=color,lw=lw,ls=ls,zorder=zorder)
    if t[-1]<45:
        ax.plot([t[-1],45],[v[-1],v[-1]],color=color,lw=lw,ls=ls,
                alpha=tail_alpha,zorder=zorder)

def main_figure(d,rows,y,pp,ms,teg,examples,B,coef,assoc_r2,time,curves,signals):
    """Six groups: paired signals, amplitude association, cases, mapping and states."""
    fig=plt.figure(figsize=(183/25.4,194/25.4))
    fig.text(.5,.988,'U-TEG mapping and MA-state classification',
             ha='center',va='top',fontsize=9.3,fontweight='bold')
    # A–C: introduce the paired signal observations and descriptive association.
    g,h,i=[fig.add_axes([x,.842,.235,.105]) for x in [.085,.405,.725]]
    for k,row in enumerate(examples):
        col=EXAMPLE_COLORS[k];ls='-' if k<5 else '--'
        um=signals['observed_mask'][row];tm=teg['teg_mask'][row]
        g.plot((np.arange(900)[um]+1)/60,signals['uteg_voltage'][row,um],lw=.9,color=col,ls=ls)
        measured_with_display_tail(h,teg['teg_time'][row,tm]/60,teg['teg'][row,tm],col,lw=.9,ls=ls,tail_alpha=1.)
    g.set(xlabel='Time (min)',ylabel='U-TEG (V)',xlim=(0,15),xticks=[0,5,10,15])
    h.set(xlabel='Time (min)',ylabel='TEG (mm)',xlim=(0,45),xticks=[0,15,30,45],ylim=(0,85))
    i.scatter(B,y,s=6,color='#A8B3BC',alpha=.55,edgecolors='none')
    grid=np.linspace(B.min(),B.max(),100);i.plot(grid,coef[0]+coef[1]*grid,color='#333333',lw=.9)
    for k,row in enumerate(examples):
        i.scatter(d['x'][row,1],d['medical'][row,2],s=12,color=EXAMPLE_COLORS[k],edgecolors='white',linewidths=.3,zorder=3)
    i.set(xlabel='U-TEG MA (V)',ylabel='TEG MA (mm)')
    i.text(.04,.96,f'OLS $R^2$ = {assoc_r2:.3f}',transform=i.transAxes,va='top',fontsize=6.5)
    for ax,ch in zip([g,h,i],'ABC'):
        letter(ax,ch);axis_style(ax);ax.tick_params(labelsize=6.)
        ax.xaxis.label.set_fontsize(6.3);ax.yaxis.label.set_fontsize(6.3)
    handles=[Line2D([],[],color=col,lw=1.2,ls='-' if k<5 else '--',label=str(k+1)) for k,col in enumerate(EXAMPLE_COLORS)]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.793),ncol=10,
               handlelength=1.5,columnspacing=1.05,handletextpad=.4,fontsize=6.2)
    # D: one group letter and one shared legend for all ten cases.
    fig.text(.018,.765,'D',fontsize=9,fontweight='bold',va='top')
    fig.text(.5,.765,'Measured and reconstructed TEG',ha='center',va='top',fontsize=7.5)
    handles=[Line2D([],[],color='#252525',lw=1.1,label='Measured')]
    handles += [Line2D([],[],color=col,ls=ls,lw=1.2,label=title.replace(' transfer',''))
                for col,ls,title in zip(MODEL_COLORS,MODEL_STYLES,TITLES)]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.740),ncol=4,
               handlelength=2.5,columnspacing=1.3,fontsize=6.5)
    for k,row in enumerate(examples):
        rr,cc=divmod(k,5)
        ax=fig.add_axes([.075+cc*.187,.605 if rr==0 else .450,.140,.095])
        mask=teg['teg_mask'][row]
        measured_with_display_tail(ax,teg['teg_time'][row,mask]/60,teg['teg'][row,mask],'#252525',lw=1.05,tail_alpha=1.)
        for j in range(3):ax.plot(time,curves[j,k],color=MODEL_COLORS[j],ls=MODEL_STYLES[j],lw=1.)
        ax.set(xlim=(0,45),ylim=(0,85),xticks=[0,15,30,45],yticks=[0,40,80],
               xlabel='Time (min)',ylabel='TEG (mm)')
        ax.set_title(f'{k+1} | MA {d["medical"][row,2]:.1f}',fontsize=6.3,pad=3)
        ax.tick_params(labelsize=5.6);axis_style(ax)
        ax.xaxis.label.set_size(5.8);ax.yaxis.label.set_size(5.8)
        ax.xaxis.labelpad=2;ax.yaxis.labelpad=2
    # E retains three continuous-prediction panels; F shares identical source states.
    axes=np.empty((2,3),dtype=object)
    for j,x in enumerate([.085,.405,.725]):
        axes[0,j]=fig.add_axes([x,.266,.235,.117])
        axes[1,j]=fig.add_axes([x,.076,.235,.103])
    prediction_panels(fig,axes,y,pp,ms,labels='      ')
    for j in range(3):
        a,b=axes[:,j]
        a.set_xlabel('');b.set_xlabel('')
        if j:a.set_ylabel('');b.set_ylabel('')
        for ax in [a,b]:
            ax.xaxis.label.set_fontsize(6.4);ax.yaxis.label.set_fontsize(6.4)
            ax.tick_params(labelsize=6.)
            for t in list(ax.texts):
                if t.get_text().startswith('Agreement'):t.remove()
                elif len(t.get_text().strip())>1:t.set_fontsize(6.4)
        a.set_title(TITLES[j].replace(' transfer',''),fontsize=7.3,pad=5)
        b.remove()
    unique=record_metrics(y,pp)
    for x,j,title in [(.085,0,'Target-only'),(.565,1,'Single- and dual-source')]:
        b=fig.add_axes([x,.076,.235,.103]);cm=np.asarray(unique[j]['confusion']);norm=cm/cm.sum(1)[:,None]
        b.imshow(norm,cmap='Blues',vmin=0,vmax=1,aspect='auto',interpolation='nearest')
        for r in range(3):
            for c in range(3):
                b.text(c,r,f'{cm[r,c]:,}\n({norm[r,c]*100:.1f}%)',ha='center',va='center',fontsize=6.4,
                       color='white' if norm[r,c]>.58 else '#17283E')
        b.set(xticks=[0,1,2],yticks=[0,1,2],xticklabels=['Low','Normal','High'],
              yticklabels=['Low','Normal','High'],ylabel='Reference state' if j==0 else '')
        b.tick_params(length=0,labelsize=6.)
        b.yaxis.label.set_fontsize(6.4)
        for spine in b.spines.values():spine.set_visible(False)
        b.set_title(title,fontsize=7.3,pad=5)
        fig.text(x+.1175,.030,
                 f"Agreement {100*unique[j]['agreement']:.2f}%\nFNR {100*unique[j]['fnr']:.2f}% | FPR {100*unique[j]['fpr']:.2f}%",
                 ha='center',va='top',fontsize=6.5,linespacing=1.3)
    fig.text(.018,.399,'E',fontsize=9,fontweight='bold',va='top')
    fig.text(.5,.231,'TEG MA (mm)',ha='center',fontsize=6.5)
    fig.text(.018,.196,'F',fontsize=9,fontweight='bold',va='top')
    fig.text(.5,.048,'Predicted state',ha='center',fontsize=6.5)
    save(fig,'Figure2_translation')
