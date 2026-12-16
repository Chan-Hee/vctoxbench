"""Weighted statistics on held-out scores. Index zero is the observed sample."""
import numpy as np,pandas as pd
from numba import njit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
class Resample:
    def __init__(self,groups,n=5000,seed=20261218):
        self.index=pd.Index(np.unique(np.asarray(groups,str)))
        k=len(self.index);self.n=n
        self.w=np.ones((n+1,k),dtype=np.int16)
        rng=np.random.default_rng(seed)
        for r in range(1,n+1):
            self.w[r]=np.bincount(rng.integers(0,k,size=k),minlength=k)
    def __call__(self,groups):
        pos=self.index.get_indexer(groups)
        assert pos.min()>=0
        return np.ascontiguousarray(self.w[:,pos])
def ci(x,name='estimate'):
    a=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(a,[.025,.975]) if len(a)>0 else [np.nan,np.nan]
    return {name:float(x[0]),name+'_lo':float(lo),name+'_hi':float(hi),name+'_B':len(a)}
@njit(cache=True)
def _aucs(y,order,bounds,w):
    out=np.empty((len(w),2))
    for r in range(len(w)):
        tp=0.;fp=0.;auc=0.;ap=0.;last=0
        for end in bounds:
            a=0.;b=0.
            for j in range(last,end):
                k=order[j]
                if y[k]:a+=w[r,k]
                else:b+=w[r,k]
            auc+=(tp+.5*a)*b
            tp+=a;fp+=b
            if tp+fp>0:ap+=a*tp/(tp+fp)
            last=end
        if tp==0 or fp==0:
            out[r,0]=np.nan;out[r,1]=np.nan
        else:
            out[r,0]=auc/tp/fp;out[r,1]=ap/tp
    return out
def aucs(y,x,w):
    y=np.ascontiguousarray(y,dtype=np.int8);x=np.asarray(x,'float64')
    assert np.isfinite(x).all() and set(y)=={0,1} and len(y)==len(x)
    order=np.argsort(-x,kind='stable')
    ends=np.r_[1+np.flatnonzero(np.diff(x[order])),len(x)]
    z=_aucs(y,order,ends,w)
    assert np.allclose(z[0],[roc_auc_score(y,x),average_precision_score(y,x)],atol=1.e-12,rtol=0)
    return z
def corr_rows(x,y):
    a=rankdata(x,axis=-1,method='average');a-=a.mean(axis=-1,keepdims=True)
    b=rankdata(y,axis=-1,method='average');b-=b.mean(axis=-1,keepdims=True)
    scale=np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
    return np.divide((a*b).sum(axis=-1),scale,out=np.zeros_like(scale),where=scale>0)

