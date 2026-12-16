"""Fold budgets, test selection and paired weights shared with the main benchmark."""
import numpy as np
from numba import njit
GRID=np.arange(101)/100
@njit(cache=True)
def simulate(w,y,order,slots,grid):
    n=len(y)
    hits=np.zeros((len(w),len(order)),np.int32)
    expanded=np.zeros((len(w),len(grid)))
    measured=np.zeros(len(w),np.int32)
    # Maximum possible number of ordered copies, including duplication by the resample.
    temp=np.empty(w.sum(axis=1).max()+2,np.int32)
    allow=np.empty(n,np.int32)
    for i in range(len(w)):
        k=slots[i]
        if k==0:continue
        lock=k//2
        nuse=0
        temp[0]=0
        for t in order[0]:
            start=nuse
            for m in range(w[i,t]):
                nuse+=1
                temp[nuse]=temp[nuse-1]+y[t]
            allow[t]=max(0,min(nuse,lock+k)-max(start,lock))
        assert k<=nuse
        measured[i]=min(nuse-lock,k)
        hits[i,0]=temp[k]
        for g in range(len(grid)):
            x=min(float(nuse),k+grid[g]*measured[i])
            low=int(np.floor(x))
            expanded[i,g]=temp[low]+(x-low)*(temp[min(nuse,low+1)]-temp[low])
        for j in range(1,len(order)):
            active=temp[lock]
            vacant=k-lock
            for t in order[j]:
                use=min(allow[t],vacant)
                active+=y[t]*use
                vacant-=use
                if vacant==0:break
            assert vacant==0
            hits[i,j]=active
    return hits,expanded,measured

def quota(sizes):
    # Largest remainders, ties resolved by ascending test-fold identifier.
    n=sizes.sum(1).astype(int)
    k=(n+9)//10
    assert n.min()>0
    v=sizes*k[:,None]
    rem=v%n[:,None]
    per=v//n[:,None]
    order=np.argsort(-rem,axis=1,kind='stable')
    delta=k-per.sum(1)
    for i in range(sizes.shape[1]):
        select=delta>i
        per[select,order[select,i]]+=1
    assert np.all(per.sum(1)==k)
    return per
@njit(cache=True)
def bootstrap_pairs(w,a,b,val):
    z=np.zeros((len(w),val.shape[1]))
    for r in range(len(w)):
        u=0
        for k in range(len(a)):
            m=w[r,a[k]]*w[r,b[k]]
            u+=m
            for j in range(val.shape[1]):
                z[r,j]+=m*val[k,j]
        for j in range(val.shape[1]):
            z[r,j]=z[r,j]/u if u else np.nan
    return z
