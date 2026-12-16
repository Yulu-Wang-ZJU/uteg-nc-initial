import numpy as np

def need(ok,label):
    if not ok:
        raise ValueError(label)

def state(y):
    y=np.asarray(y)
    need(np.isfinite(y).all(),'missing MA')
    return np.where(y<50,0,np.where(y>70,2,1))

def stats(true,pred,act):
    t=state(true)
    u=state(pred)
    need(act.shape==t.shape==u.shape and act.dtype==bool,'shape or mask')
    def count(mask):return int(mask.sum())
    def ratio(n,d):return n/d if d else None
    n=len(t)
    issued=count(act)
    hits=count(act&(t==u))
    fn=count(act&(t!=1)&(u==1))
    fp=count(act&(t==1)&(u!=1))
    ab=count(act&(t!=1))
    return dict(n=n,issued=issued,correct=hits,normal_reports=count(act&(u==1)),
                FN=fn,FP=fp,abnormal_released=ab,abnormal_total=count(t!=1),
                correct_abnormal=count(act&(t!=1)&(u==t)),
                low_correct=count(act&(t==0)&(u==0)),high_correct=count(act&(t==2)&(u==2)),
                low_n=count(t==0),high_n=count(t==2),
                withheld_correct=count(~act&(t==u)),withheld_error=count(~act&(t!=u)),
                reporting_rate=ratio(issued,n),accuracy=ratio(hits,issued),
                FNR=ratio(fn,ab),FPR=ratio(fp,issued-ab))
