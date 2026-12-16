"""Cross-fit classifiers on exactly the same response profiles for all eight common models and measurements.
The learner is fixed across all outer folds in each analysis. No choice uses test outcomes.
"""
import os,sys,time
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import multiprocessing as mp
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ['W'])/'src'))
import combine as b
from flex import solvers,tags
FROZEN=['PR','LDM','DIC','M']
MODELS=FROZEN+['CPA','ExPO','LPM','DCE','CG']
def learned(s,h,m,ex):
    # Each training block k is predicted without k and without the block that will be scored.
    tr,te=s.parts(ex)
    def take(ii,x,j):return x[b.local_index(ii,j)]
    rows=[];mats=[]
    for k,v in s.blocks.items():
        if k in ex:continue
        assert not np.intersect1d(b.groups[v],b.groups[te]).size
        rows.append(v)
        mats.append(take(*b.response(s,h+m,tuple(sorted(ex+(k,)))),v))
    ids=np.concatenate(rows)
    assert np.array_equal(np.sort(ids),tr)
    x=np.vstack(mats)[np.argsort(ids)]
    xt=take(*b.response(s,h+m,ex),te)
    return solvers(x,s.y[tr],xt)
def task(job):
    c,e,i,m=job
    s=b.Split(c,e,i)
    h=b.contexts(c)
    path=R/'runs'/(s.key+'_'+m+'.tsv.gz')
    if path.exists():return 0.
    st=time.time()
    t=b.Stacker(s,['chemical','core']+([] if m in FROZEN else [m]))
    t.choose()
    p=np.full((b.N,len(tags)),np.nan)
    for ex in b.exclusions[:5]:
        train,test=s.parts(ex)
        assert np.all(s.y[train]>=0)
        if m in FROZEN:
            with np.load(b.W/'flex'/s.key/(h+m+'_'+b.key(ex)+'.npz')) as z:
                assert np.array_equal(train,z['train']) and np.array_equal(test,z['test'])
                raw=z['raw']
        else:
            cache=R/'runs/cache'/(s.key+'_'+m+'_'+b.key(ex)+'.npz')
            if cache.exists():
                with np.load(cache) as z:
                    assert np.array_equal(z['train'],train) and np.array_equal(z['test'],test)
                    raw=z['raw']
            else:
                raw=learned(s,h,m,ex)
                b.save_npz(cache,train=train,test=test,raw=raw)
        p[test]=raw
    p=p[t.order]
    np.testing.assert_allclose(p[:,0],t.pred[h+m],atol=1.e-7,rtol=0)
    assert np.isfinite(p).all()
    out=pd.DataFrame(dict(setting=c,assay=e,outer=i,idx=s.test,source=m))
    n=len(s.tr)
    def dec(xx):return b.logit(xx[:n],s.y[s.tr],xx[n:])
    qq=t.pred['Q'][:,None]
    qs=np.stack([t.pred[x] for x in b.qfams],axis=1)
    for j,tag in enumerate(tags):
        out['single_'+tag]=dec(p[:,[j]])
        out['Q_'+tag]=dec(np.column_stack([qq,p[:,j]]))
        out['QS_'+tag]=dec(np.column_stack([qs,p[:,j]]))
    temp=Path(str(path)+'.tmp')
    out.to_csv(temp,index=False,sep='\t',compression={'method':'gzip','mtime':0})
    temp.replace(path)
    return time.time()-st
def run():
    (R/'runs').mkdir(exist_ok=True)
    jobs=[(*job,m) for job in b.tasklist(b.cells) for m in MODELS]
    if '--test' in sys.argv:jobs=[('HepaRG','Ames',1,m) for m in ['PR','CG','M']]
    jobs=[u for u in jobs if not (R/'runs'/('_'.join(map(str,u))+'.tsv.gz')).exists()]
    jobs.sort(key=lambda u:u[-1] not in FROZEN)
    jobs=jobs[:int(os.environ.get('LIMIT','1000'))]
    if not jobs:return
    with mp.get_context('fork').Pool(min(int(os.environ.get('JOBS','16')),len(jobs)),maxtasksperchild=10) as p:
        for i,v in enumerate(p.imap_unordered(task,jobs,chunksize=1)):
            if (i+1)%10==0 or (i+1)==len(jobs):print(i+1,len(jobs),round(v,2),flush=True)
if __name__=='__main__':run()
