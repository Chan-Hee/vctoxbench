"""Scaffold-weighted Spearman rank recovery, from benchmark/src/signature_recovery.py."""
import numpy as np
from numba import njit,prange
from scipy.stats import rankdata
@njit(parallel=True,cache=True)
def rankboot(sortorder,ends,weights,nref):
    # Arrays ordered by signature, source, compound. Reference columns are first.
    # Each centroid below is twice the weighted midrank minus n + 1.
    ns,na,n=sortorder.shape
    nb=weights.shape[0]
    result=np.zeros((ns,na-nref,nref,nb))
    for p in prange(ns):
        r=np.empty((na,n),dtype=np.float64)
        norms=np.empty(na,dtype=np.float64)
        for draw in range(nb):
            w=weights[draw]
            total=w.sum()
            if total<2:continue
            for a in range(na):
                idx=sortorder[p,a]
                tie=ends[p,a]
                shift=-total
                k=0
                sq=0.
                while k<n:
                    b=tie[k]
                    weight=w[idx[k]]
                    if b==k+1:
                        v=weight+shift
                        r[a,idx[k]]=v
                    else:
                        for l in range(k+1,b):
                            weight+=w[idx[l]]
                        v=weight+shift
                        for l in range(k,b):
                            r[a,idx[l]]=v
                    shift+=2*weight
                    sq+=v*v*weight
                    k=b
                norms[a]=np.sqrt(sq)
            for j in range(nref):
                if norms[j]==0:continue
                for l in range(n):
                    r[j,l]*=w[l]
                for a in range(nref,na):
                    if norms[a]==0:continue
                    prod=0.
                    for l in range(n):
                        prod+=r[j,l]*r[a,l]
                    result[p,a-nref,j,draw]=prod/(norms[a]*norms[j])
    return result
def refcheck(x,nr):
    r=rankdata(x,axis=-1,method='average')-(x.shape[-1]+1.)/2
    norm=np.linalg.norm(r,axis=-1,keepdims=True)
    z=np.divide(r,norm,out=np.zeros_like(r),where=norm>0)
    return z[:,nr:]@z[:,:nr].transpose(0,2,1)
def recovery(ix,refs,tests,w,strata=None):
    nr=len(refs)
    t=np.stack(list(refs.values())+list(tests.values()),axis=0).transpose(2,0,1)
    assert np.isfinite(t).all() and len(ix)==w.shape[1]==t.shape[-1]
    out=0.
    total=np.zeros(len(w),dtype='f8')
    assert strata is not None
    for o in np.unique(strata):
        part=strata==o
        a=np.ascontiguousarray(t[:,:,part])
        sel=np.ascontiguousarray(w[:,part])
        order=np.argsort(a,axis=-1,kind='stable').astype('i4')
        v=np.take_along_axis(a,order,axis=-1)
        n=v.shape[2]
        end=np.broadcast_to(np.arange(1,n+1,dtype='i4'),order.shape).copy()
        end[:,:,:-1][v[:,:,:-1]==v[:,:,1:]]=n
        end=np.minimum.accumulate(end[:,:,::-1],axis=-1)[:,:,::-1].copy()
        raw=rankboot(order,end,sel,nr)
        for j in range(min(3,len(w))):
            if np.count_nonzero(sel[j])<2:continue
            calc=refcheck(np.repeat(a,sel[j].astype(int),axis=-1),nr)
            assert np.allclose(calc,raw[:,:,:,j],atol=2e-12,rtol=1e-12)
        # No rank ordering exists if a resample contains fewer than two different compounds.
        nm=sel.sum(axis=1)*(np.count_nonzero(sel,axis=1)>=2)
        out=out+raw*nm
        total+=nm
    # Empty folds carry zero weight in the caller.
    total[total==0]=1.
    out/=total
    assert np.abs(out).max()<=1+1e-12
    return {(name,ref):out[:,i,j] for i,name in enumerate(tests) for j,ref in enumerate(refs)}
