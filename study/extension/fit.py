"""Train extra Tox21 tasks and an all-label structural reference on the unchanged scaffold folds.
Pass the location of the unpacked analysis bundle. No modification of the original source tree.
Use env/structure.txt for graph fits and env/analysis.txt for other steps, on Linux.
"""
from pathlib import Path
import argparse, json, os, sys, time, multiprocessing as mp
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
import pandas as pd
from itertools import product
from hashlib import sha256

AUX = ['p53','HSE','ATAD5','AR','AR_LBD','ER_LBD','Aromatase','PPARg']
MAIN = ['LDH','Ames','ARE','MMP','AhR','ERa']
CELLS = ['HepaRG','MCF7']
ALL = 'AllLabels'
AUX_JOBS = list(product(CELLS,AUX,range(1,6)))
LARGE_JOBS = list(product([ALL],MAIN,range(1,6)))
PAIRED = list(product(CELLS,MAIN,range(1,6)))

def setup(archive,output):
    global b,root,out,c,r,comb
    root=Path(archive).resolve()
    out=Path(output).resolve()
    assert root!=out and (root/'study/analysis/panel/manifest.json').is_file()
    out.mkdir(exist_ok=True,parents=True)
    for name in ('qfit','outofsample','scores','meta'):
        (out/name).mkdir(exist_ok=True)
    for v,folder in [('MS','study'),('DD','design'),('PR','upstream')]:
        os.environ[v]=str(root/folder)
    sys.path.insert(0,str(root/'src'))
    import base as b
    assert b.W==root
    assert b.eps==MAIN
    class Partition(b.Split):
        """Retain the original outer folds. Only correct one-class internal validation sets.
        For AllLabels the entire held-out block is scored. Its outcomes are masked.
        """
        def __init__(self, cohort, ep, i):
            self.cohort=cohort
            self.ep=ep
            self.i=i
            self.key=f'{cohort}_{ep}_{i}'
            self.fold=b.folds[:,i].copy()
            eligible=b.cohort_mask('screening' if cohort==ALL else cohort,ep)
            self.sel=np.flatnonzero(eligible)
            self.tr=np.flatnonzero(eligible & (self.fold>0))
            self.test=np.flatnonzero(eligible & (self.fold==0))
            self.y=np.full(b.N,-1,dtype=int)
            self.y[self.tr]=b.f.iloc[self.tr][ep].to_numpy(int)
            self.moves=[]
            tr=self.tr
            for j in range(1,5):
                yy=self.y[tr[self.fold[tr]==j]]
                if len(np.unique(yy))==2:
                    continue
                assert len(yy)>0 and yy.sum()==0 and ep in AUX
                cand=[]
                for g in np.unique(b.groups[tr[self.y[tr]==1]]):
                    rows=tr[b.groups[tr]==g]
                    donor=int(self.fold[rows[0]])
                    assert donor!=j and np.all(self.fold[rows]==donor)
                    keep=tr[(self.fold[tr]==donor)&(b.groups[tr]!=g)]
                    if len(np.unique(self.y[keep]))<2:
                        continue
                    npos=int(self.y[tr[self.fold[tr]==donor]].sum())
                    cand.append((len(rows),int(self.y[rows].sum()),-npos,
                                 str(b.f.split_group.iloc[rows[0]]),int(g),donor))
                n,p,neg,group,g,donor=min(cand)
                assert np.all(self.fold[b.groups==g]>0)
                self.fold[b.groups==g]=j
                self.moves.append(dict(context=cohort,endpoint=ep,outer=i,recipient=j,donor=donor,
                                       donor_before=-neg,group=group,n=n,active=p))
            self.blocks={j:tr[self.fold[tr]==j] for j in range(1,5)}
            assert np.array_equal(self.fold==0,b.folds[:,0]==i)
            assert (self.y[self.test]==-1).all() and len(self.test)>0
            for j,rows in self.blocks.items():
                assert set(self.y[rows])=={0,1}
                assert not np.intersect1d(b.groups[rows], b.groups[np.r_[self.test,tr[self.fold[tr]!=j]]]).size
            assert np.array_equal(np.sort(np.concatenate(list(self.blocks.values()))), tr)
    # Original modules obtain their output location and split constructor at import.
    b.W=out
    b.Split=Partition
    import matrices
    matrices.matpath=lambda tag:root/'matrix'/(tag+'.npz')
    import qclassical as c
    import readout as r
    import combine as comb

def inventory():
    rows=[]
    moves=[]
    for job in AUX_JOBS+LARGE_JOBS+PAIRED:
        s=b.Split(*job)
        moves+=s.moves
        rows.append(dict(context=job[0],endpoint=job[1],outer=job[2],
                         n_train=len(s.tr),n_test=len(s.test),
                         groups_train=len(np.unique(b.groups[s.tr])),
                         groups_test=len(np.unique(b.groups[s.test])),
                         smallest_inner_positive=min(int(s.y[ix].sum()) for ix in s.blocks.values()),
                         training_key_hash=sha256('\n'.join(b.ids[s.tr]).encode()).hexdigest(),
                         query_key_hash=sha256('\n'.join(b.ids[s.test]).encode()).hexdigest()))
    pd.DataFrame(rows).to_csv(out/'partitions.tsv',sep='\t',index=False)
    pd.DataFrame(moves).to_csv(out/'inner_moves.tsv',sep='\t',index=False)
    assert len(moves)==7 and len(rows)==170

def read_scores(job):
    s=b.Split(*job)
    r.read_chemical(s)
    parts=['chemical']
    if s.cohort!=ALL:
        r.read_features(s,'core')
        parts.append('core')
    obj=comb.Stacker(s,parts)
    obj.process()
    obj.finish(out/'scores')
    result={'key':s.key,'training':len(s.tr),'test':len(s.test)}
    if s.cohort==ALL:
        # Calibration on every available training label. Verify the previously scored subset.
        path=root/'scores/all'/f'screening_{s.ep}_{s.i}.npz'
        with np.load(path) as z:
            ix=z['index']
            assert np.array_equal(ix,s.test[b.f.screening.values[s.test]==1])
            # Adding queries can change CUDA reductions due to batching. Replay
            # the original graph probabilities in a diagnostic copy only.
            legacy=out/'results'/'screening_reference.tsv'
            if legacy.exists():
                keys=pd.read_table(legacy,float_precision='round_trip').query('context==@s.key')
                assert np.array_equal(keys.position.values,ix)
                diag=comb.Stacker(s,['chemical'])
                old=len(s.tr)+np.searchsorted(s.test,ix)
                delta=np.max(abs(diag.pred['DMP'][old]-keys.original.values))
                assert delta<=1.e-6
                result['batch_max']=float(delta)
                diag.pred['DMP'][old]=keys.original.values
                diag.process()
            for col in ['Q','QS','RF','SVM','KNN','LR','DMP']:
                arr=z['pred'][:,list(z['columns']).index(col)]
                new=obj.scores[col][np.searchsorted(s.test,ix)]
                result['err_'+col]=float(np.max(abs(arr-new)))
                tol=1.e-5 if col in ('DMP','QS','Q') else 1.e-10
                assert np.allclose(arr,new,atol=tol,rtol=0),(job,col,result)
                if legacy.exists():
                    check=diag.scores[col][np.searchsorted(s.test,ix)]
                    result['original_batch_err_'+col]=float(np.max(abs(arr-check)))
                    assert np.allclose(arr,check,atol=1e-10,rtol=1e-10),(job,col,result)
            result['n_screen']=len(ix)
    b.save_json(out/'meta'/(s.key+'.json'),result)
    return result

def fit_bridge(job):
    """Match calibration and target rows. Only the structure training pool changes."""
    z=b.Split(*job)
    s=b.Split(ALL,z.ep,z.i)
    v=comb.Stacker(s,['chemical'])
    v.process()
    r.read_features(z,'core')
    u=comb.Stacker(z,['core'])
    u.choose()
    h=r.contexts(z.cohort)
    ix=pd.Index(v.order).get_indexer(u.order)
    assert (ix>=0).all() and np.array_equal(v.source[ix],u.source)
    assert np.array_equal(v.order[ix],u.order)
    n=len(z.tr)
    assert np.all(ix[:n]<len(s.tr)) and np.all(ix[n:]>=len(s.tr))
    for name in comb.qfams+['Q']:
        u.pred[name]=v.pred[name][ix]
    for name in ['QS','Q']:
        u.add(name)
        for m in ['M','V','DIC','PR','LDM']:
            u.add(name,h+m)
        u.scores[name+'_fullcal']=v.scores[name][ix[n:]-len(s.tr)]
    for m in ['M','V','PR','LDM']:
        u.add(h+m)
    # Independent agreement with the original predictors for identical training and query sets.
    path=root/'scores/all'/(z.key+'.npz')
    with np.load(path) as orig:
        assert np.array_equal(orig['index'],z.test)
        for m in ['V','M','PR','LDM']:
            target=orig['pred'][:,list(orig['columns']).index(h+m)]
            assert np.max(abs(target-u.scores[h+m]))<1e-11
    u.finish(out/'scores')
    return (z.key,len(z.test),len(z.tr),len(s.tr))

def job_rna(job):
    s=b.Split(*job)
    r.read_features(s,'core')
    return s.key

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['inventory','classic','graph','rna','score','bridge'])
    parser.add_argument('--archive',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--block',choices=['extra','labels','both'],default='both')
    parser.add_argument('--slice',nargs=2,type=int,default=[0,1],help='worker index and worker count')
    parser.add_argument('-j',type=int,default=4)
    cfg=parser.parse_args()
    setup(cfg.archive,cfg.out)
    tic=time.time()
    if cfg.step=='inventory':
        inventory()
        return
    jobs={'extra':AUX_JOBS,'labels':LARGE_JOBS,'both':AUX_JOBS+LARGE_JOBS}[cfg.block]
    if cfg.step=='bridge':jobs=PAIRED
    if cfg.step=='rna':jobs=AUX_JOBS+PAIRED
    ix,k=cfg.slice
    assert 0<=ix<k
    jobs=jobs[ix::k]
    if cfg.step=='graph':
        import qgraph as g
        run=g.Runner(g.GraphData(g.training.graph_table(b.f.smiles)))
        run.check(np.random.default_rng(1234).permutation(b.N))
        for j,job in enumerate(jobs):
            g.job(run,*job)
            print(j+1,len(jobs),job,round(time.time()-tic,2),flush=True)
        return
    fn={'classic':c.job,'rna':job_rna,'score':read_scores,'bridge':fit_bridge}[cfg.step]
    with mp.get_context('fork').Pool(cfg.j,maxtasksperchild=10) as pool:
        for j,rec in enumerate(pool.imap_unordered(fn,jobs,chunksize=1)):
            print(j+1,len(jobs),rec,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
    main()
