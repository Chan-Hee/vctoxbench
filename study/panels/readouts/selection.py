"""Joint validation of eight virtual cells and eight toxicity classifiers.
For every candidate, calibrate only within the outer training set. Keep each validation
block out of all chemical, profile, classifier and calibration fits that score it.
"""
import os,sys
from pathlib import Path
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd
from contextlib import ExitStack
from sklearn.metrics import roc_auc_score as auc
from multiprocessing import get_context
from refit import b,FROZEN,solvers,tags,R
sys.path.insert(0,str(R.parent/'model_choice'))
from more_models import BASIC,take,setup,validate_chem
OUT=R/'runs'/'calibration'
def solve(job):
    c,e,i,m=job
    s=b.Split(c,e,i)
    name=b.contexts(c)+m
    path=OUT/(s.key+'_'+m+'.tsv')
    if path.exists():return
    t=b.Stacker(s,['chemical','core']+([] if m in FROZEN else [m]))
    t.choose()
    assert np.all(s.y[s.test]==-1)
    rec=[]
    with ExitStack() as stack:
        chem=setup(s,t,stack,False)
        for j,valid in s.blocks.items():
            train,v=s.parts([j])
            assert np.array_equal(v,valid)
            assert np.intersect1d(b.groups[train],b.groups[np.r_[v,s.test]]).size==0
            group={k:s.fold[train]==k for k in s.blocks if k!=j}
            raw,qs=validate_chem(s,j,train,group,chem)
            y=s.y[train]; yv=s.y[v]
            q=raw[:,[t.choices['Q']['idx'][j]]]
            qv=t.pred['Q'][t.source==j,None]
            qsv=chem[-1][t.source==j]
            baseline=[auc(yv,b.logit(a,y,z)) for a,z in ((q,qv),(qs,qsv))]
            if m in FROZEN:
                def fixed(ex,at):
                    with np.load(b.W/'flex'/s.key/(name+'_'+b.key(ex)+'.npz')) as z:
                        return z['raw'][b.local_index(z['test'],at)]
                read=fixed((j,),v)
                fit=np.empty((len(train),len(tags)))
                for k,pos in group.items():
                    fit[pos]=fixed((j,k),train[pos])
            else:
                cache=R/'runs/cache'/(s.key+'_'+m+'_'+b.key((j,))+'.npz')
                xv=take(b.response(s,name,(j,)),v)
                x=np.empty((len(train),969),dtype=xv.dtype)
                for k,pos in group.items():x[pos]=take(b.response(s,name,(j,k)),train[pos])
                if cache.exists():
                    with np.load(cache) as z:
                        assert np.array_equal(z['train'],train) and np.array_equal(z['test'],v)
                        read=z['raw']
                else:
                    read=solvers(x,y,xv)
                    b.save_npz(cache,train=train,test=v,raw=read)
                # Cross-fit calibration inputs inside the common RNA matrix made without j.
                fit=np.empty((len(train),len(tags)))
                for k,pos in group.items():
                    saved=OUT/(s.key+'_'+m+'_'+str(j)+'_'+str(k)+'.npz')
                    if not saved.exists():
                        pred=solvers(x[~pos],y[~pos],x[pos])
                        b.save_npz(saved,train=train[~pos],test=train[pos],raw=pred)
                    with np.load(saved) as z:
                        assert np.array_equal(z['train'],train[~pos]) and np.array_equal(z['test'],train[pos])
                        fit[pos]=z['raw']
            assert np.isfinite(fit).all() and np.isfinite(read).all()
            np.testing.assert_allclose(read[:,0],t.pred[name][t.source==j],rtol=0,atol=1e-7)
            for k,tag in enumerate(tags):
                g=[]
                for n,(a,z) in enumerate(((q,qv),(qs,qsv))):
                    score=b.logit(np.c_[a,fit[:,k]],y,np.c_[z,read[:,k]])
                    g.append(auc(yv,score)-baseline[n])
                rec.append(dict(setting=c,assay=e,outer=i,inner=j,source=m,learner=tag,
                                n_fit=len(train),n_valid=len(valid),active=yv.sum(),
                                standalone=auc(yv,read[:,k]),Q=g[0],QS=g[1]))
    tmp=Path(str(path)+'.tmp')
    pd.DataFrame(rec).to_csv(tmp,sep='\t',index=False)
    tmp.replace(path)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[(*r,m) for m in BASIC+['M'] for r in b.tasklist(b.cells)]
    jobs=[j for j in jobs if not (OUT/('_'.join(str(v) for v in j)+'.tsv')).exists()]
    jobs.sort(key=lambda x: x[-1] not in FROZEN)
    jobs=jobs[:int(os.environ.get('LIMIT','540'))]
    if '--test' in sys.argv:jobs=[('HepaRG','Ames',1,m) for m in ['PR','DIC','M','CG','CPA']]
    if not jobs:return
    with get_context('fork').Pool(min(int(os.environ.get('JOBS','20')),len(jobs)),maxtasksperchild=18) as p:
        for k,v in enumerate(p.imap_unordered(solve,jobs,chunksize=1),1):
            if k%20==0 or k==len(jobs):print(k,len(jobs),flush=True)
if __name__=='__main__':main()

