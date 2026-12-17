"""Recompute measures reported for the two ancillary comparisons from held-out scores."""
import sys,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(sys.argv[1])
def read(s):return pd.read_table(root/s,float_precision='round_trip')
def close(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
# 3 training positions, 2 other culture positions for each.
A=read('revision/inputs/culture_pairs.tsv.gz')
assert len(A)==1102 and (A.y>A.y_other).all()
keys=['context','endpoint','outer_fold','parent_key']
scores=read('revision/inputs/culture_scores.tsv.gz').rename(columns={'setting':'context','assay':'endpoint','outer':'outer_fold'}).set_index(keys).term_eight
def lookup(s):
    return scores.loc[pd.MultiIndex.from_frame(A[keys[:-1]+['parent_key'+s]])].to_numpy()
def logit(s):return np.log(s/(1-s)).to_numpy()
g=logit(A.QS)-logit(A.QS_other)
assert (g!=0).all()
def credit(x):return (np.sign(x)+1)*.5
pred=credit(g+lookup('')-lookup('_other'))
cols=[f'rna_{i}_{j}' for i in range(1,4) for j in range(1,4) if j!=i]
diff=(A[cols].to_numpy()-A[[k+'_other' for k in cols]].to_numpy()+g[:,None]).reshape(-1,3,2)
assert (diff!=0).all()
obs=credit(diff).mean(axis=(1,2))
out=[]
for pair,rows in A.groupby(keys[:2]):
    ix=rows.index
    both=expected=0
    for fold,chunk in rows.groupby('outer_fold'):
        j=chunk.index[g[chunk.index]<0]
        if not len(j):continue
        fixed=diff[j]>0
        both+=fixed.all(axis=-1).sum(axis=0).mean()
        expected+=len(j)*fixed.mean(axis=0).prod(axis=1).mean()
    out.append([obs[ix].mean(),pred[ix].mean(),both/len(ix),expected/len(ix)])
assert len(out)==12
m,v,o,e=np.mean(out,axis=0)
assert [round(t*100,1) for t in (m,v,m-v,o,e)]==[61.5,54.3,7.2,14.3,12.6]
print('One-culture accuracy, predicted accuracy, gain, repeated corrections, independent expectation (%)',np.round([m*100,v*100,(m-v)*100,o*100,e*100],5))
# Replicate task-macro confidence interval with joint scaffold resampling.
d=read('additional/results/imaging_scores.tsv.gz')
d['tie']=d.parent_key.map(lambda k:hashlib.sha256(k.encode('ascii')).hexdigest())
d=d.sort_values(keys[:3]+['QS','tie'],ascending=[True,True,True,False,True]).reset_index(drop=True)
y=d.y.to_numpy()
first=np.concatenate([ix[:len(ix)//2*2:2] for ix in d.groupby(keys[:3]).indices.values()])
first=first[y[first]!=y[first+1]]
assert len(first)==769 and set(d.context)=={'MCF7'}
a=first+1-y[first].astype(int)
b=first+y[first].astype(int)
def ranked(arm):
    s=d['QS+Image+'+arm].to_numpy()
    return credit(s[a]-s[b])
delta=ranked('M')-ranked('V8')
sc,idx=np.unique(d.split_group,return_inverse=True)
rng=np.random.default_rng(20261218)
w=np.ones((5001,len(sc)),dtype=np.int16)
for z in range(1,5001):w[z]=np.bincount(rng.integers(len(sc),size=len(sc)),minlength=len(sc))
out=[]
for k,ix in d.iloc[a].groupby('endpoint').indices.items():
    weight=w[:,idx[a[ix]]]*w[:,idx[b[ix]]]
    out.append((weight*delta[ix]).sum(1)/weight.sum(1))
assert len(out)==6
full=np.mean(out,axis=0)
ans=np.r_[full[0],np.quantile(full[1:],[.025,.975])]
saved=read('additional/results/pair_contrasts.tsv')
ref=saved[(saved.arm=='QS+Image+M') & (saved.reference=='QS+Image+V8')].iloc[0]
close(ans,ref[['estimate','lower','upper']].to_numpy(float))
assert np.round(ans*100,1).tolist()==[8.0,0.3,14.9]
print('769 MCF-7 pairs, 6 tasks, 5,000 joint draws, measured minus predicted (pp, with CI)',np.round(100*ans,5))
print('PASS')
