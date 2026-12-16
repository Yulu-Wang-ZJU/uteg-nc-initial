"""Three-parameter comparator with shape exponent fixed at one. Unchanged F4 parameterisation. No data or runner imports."""
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter


def shape(q,t,family='F4'):
    if family == 'F3':
        t0, b, k = np.asarray(q, float)
        nu = 1.0
    elif family == 'F4':
        t0, b, k, nu = np.asarray(q, float)
    else:
        raise ValueError("Select F3 or F4")
    z=np.maximum(np.asarray(t)-t0,0.);v=np.zeros(len(z));ok=z>0
    power=nu*(np.log(z[ok])-np.log(k))
    v[ok]=b*(-np.expm1(-np.exp(np.minimum(power,700.))))
    return v-np.median(v[:10])


def fit_simple(y,family):
    t=np.arange(1,len(y)+1.);scale=max(float(y.std()),1e-8);n=len(y);H=np.median(y[-30:]);hit=np.flatnonzero(y>=.05*H);on=float(t[hit[0]]) if len(hit) else 0.;maxon=min(899,n-2.)
    if family not in ("F3", "F4"):
        raise ValueError("Select F3 or F4")
    # Same starting delays and time constants. F3 holds the shape exponent at one.
    specs=[(0,300,2),(.5*on,180,2),(on,360,4),(1.5*on,600,2),(0,900,5)]
    lo=np.array([0,0,0,np.log(.2)])
    hi=np.array([maxon,np.inf,np.log(900),np.log(12)])
    if family=='F3':
        lo,hi=lo[:3],hi[:3]
    def unpack(v):
        return np.array([v[0],v[1],np.exp(v[2]),np.exp(v[3])]) if family=='F4' else np.array([v[0],v[1],np.exp(v[2])])
    def pack(q):
        return np.array([q[0],q[1],np.log(q[2]),np.log(q[3])]) if family=='F4' else np.array([q[0],q[1],np.log(q[2])])
    logs=[];best=np.inf;bestq=None;selected=None
    for si,(t0,k,nu) in enumerate(specs):
        t0=min(t0,maxon);q=np.array([t0,1.,k,nu] if family=='F4' else [t0,1.,k]);basis=shape(q,t,family);B=max(0.,float(basis@y/max(basis@basis,1e-20)));q[1]=B;v=np.minimum(np.maximum(pack(q),lo+1e-10),hi-1e-10);q=unpack(v);sse=float(np.square(shape(q,t,family)-y).sum())
        if sse<best:best=sse;bestq=q;selected=-(si+1)
        calls=0;begin=time.time()
        def residual(v):
            nonlocal calls
            calls+=1
            if family == 'F4' and calls>2000:raise RuntimeError('residual cap')
            return (shape(unpack(v),t,family)-y)/scale
        try:
            sol=least_squares(residual,v,bounds=(lo,hi),method='trf',max_nfev=300,ftol=1e-8,xtol=1e-8,gtol=1e-8,x_scale='jac');q=unpack(sol.x);sse=float(np.square(shape(q,t,family)-y).sum());row=dict(start=si,success=bool(sol.success),status=int(sol.status),message=sol.message,nfev=int(sol.nfev),calls=calls,sse=sse,active_mask=sol.active_mask,seconds=time.time()-begin)
            if np.isfinite(sse) and sse<best:best=sse;bestq=q;selected=si
        except RuntimeError as e:row=dict(start=si,success=False,status='call_cap',calls=calls,seconds=time.time()-begin)
        logs.append(row)
    pred=shape(bestq,t,family);return dict(q=bestq,SSE=best,MSE=best/n,MAE=float(np.mean(abs(pred-y))),R2=1-best/max(float(np.square(y-y.mean()).sum()),1e-30),selected_start=selected,selected_converged=logs[selected]['success'] if selected>=0 else None,starts=logs,n=n)


# outputs/uteg_platform_filter_pilot_20261006_124636/process.py
def apply(y,q=None):
    y=np.asarray(y,float)[:900];assert len(y)>=11 and np.isfinite(y).all()
    base=float(np.median(y[:10]));zero=y-base;sm=savgol_filter(zero,11,2,mode='interp');offset=float(np.median(sm[:10]));sm=sm-offset;z=sm.copy();H=float(np.median(sm[-30:]));k=None
    if q is not None and H>0:
        for i in range(9,len(y)-9):
            if np.all(sm[i:i+10]>=q*H):k=i;z[:i]=0.;break
    return z,dict(baseline=base,filter_rezero=offset,amplitude=H,k=k,threshold=(q*H if q is not None else None),status='filter_only' if q is None else ('applied' if k is not None else 'no_valid_crossing'))


# outputs/uteg_hubei_qc_repair_20261021_171418/run.py
def preprocess(y):
    n=len(y);win=np.lib.stride_tricks.sliding_window_view(np.pad(y,5,mode='edge'),11)
    med=np.median(win,axis=1);mad=np.median(abs(win-med[:,None]),axis=1)
    flagged=abs(y-med)>np.maximum(4.5*1.4826*mad,max(.01*float(np.ptp(y)),1e-8))
    replace=np.zeros(n,bool);starts=np.flatnonzero(flagged & ~np.r_[False,flagged[:-1]])
    for start in starts:
        end=start
        while end<n and flagged[end]:end+=1
        if end-start<=2:replace[start:end]=True
    despiked=y.copy();despiked[replace]=med[replace]
    smooth=savgol_filter(despiked,11,2,mode='interp');shift=float(np.median(smooth[:10]));den=smooth-shift
    H=float(np.median(den[-30:]));cut=None
    if H>max(1e-8,1e-6*float(np.ptp(den))):
        for k in range(9,n-9):
            if np.all(den[k:k+10]>=.05*H):cut=k;break
    p5=den.copy()
    if cut is not None:p5[:cut]=0
    diff=np.diff(y);j=int(np.argmin(diff));amp=max(float(np.ptp(y)),1e-8)
    sigma=1.4826*float(np.median(abs(diff-np.median(diff))))
    before=float(np.median(y[max(0,j-19):j+1]));after=float(np.median(y[j+1:min(n,j+21)]))
    broken=bool(-diff[j]>.2*amp and before-after>.3*amp and -diff[j]>10*max(sigma,1e-8))
    info=dict(n=n,despike_points=np.flatnonzero(replace),despike_candidate_points=np.flatnonzero(flagged),baseline_shift=shift,
      net_tail_median=H,p5_cut_index=cut,p5_cut_seconds=cut+1 if cut is not None else None,p5_fraction=cut/n if cut is not None else 0,
      max_negative_jump_seconds=j+2,max_negative_jump=float(diff[j]),jump_relative_to_range=float(-diff[j]/amp),
      suspected_discontinuity=broken,denoise_MAE_change=float(np.mean(abs(den-(y-shift)))),p5_MAE_change=float(np.mean(abs(p5-(y-shift)))))
    return den,p5,info
