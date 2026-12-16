"""Hold out a full inner fold when choosing an RNA source for each structural baseline.
This stage produces validation gains and calibrated outer predictions without test labels.
Run from the benchmark environment with W and X set as described in README.
"""
import os,sys
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from contextlib import ExitStack
import multiprocessing as mp
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ['W'])/'src'))
import combine as b
X=Path(os.environ['X'])
BASIC=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
UPDATE=['RPR','RLDM','RDIC','TunePR','TuneLDM','TuneDIC','LoRA']
OTHER=['sL','sLPM']
ALL=BASIC+UPDATE+OTHER
CAND={8:BASIC,15:BASIC+UPDATE,17:ALL}
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
def ind(x,y):
    return b.local_index(x,y)
def take(t,at):
    i,a=t
    return a[ind(i,at)]
def setup(s,t,stack,expanded):
    k=f'AllLabels_{s.ep}_{s.i}' if expanded else s.key
    root=X if expanded else b.W
    p=root/'qfit'/k
    cl=stack.enter_context(np.load(str(p)+'_classic.npz'))
    gr=stack.enter_context(np.load(str(p)+'_graph.npz'))
    with np.load(root/'outofsample/chemical'/(k+'.npz')) as z:
        ix,raw,u=z['index'],z['raw'],z['utility']
        assert list(z['columns'])==b.qnames+['DMP']
    assert np.isfinite(u).all() and (u>=0).all()
    assert not np.intersect1d(b.groups[ix[s.fold[ix]>0]],b.groups[s.test]).size
    assert np.array_equal(np.sort(ix),np.unique(ix))
    kept=np.array([j+u[:,j:j+3].argmax(1) for j in [0,3,6,9]]+[np.full(5,12,int)]).T
    pos=pd.Index(ix).get_indexer(t.order)
    assert pos.min()>=0 and np.array_equal(s.fold[ix[pos]],t.source)
    chem=raw[pos[:,None],kept[t.source]]
    if not expanded:
        np.testing.assert_allclose(chem,np.stack([t.pred[m] for m in b.qfams],1),atol=1e-12,rtol=0)
    return ix,cl,gr,kept,chem
def validate_chem(s,j,train,groups,data):
    ix,cl,gr,kept,chem=data
    raw=np.empty((len(train),13),float)
    assert (s.fold[train]!=j).all()
    for k,pos in groups.items():
        pair=b.key((j,k));idx=train[pos]
        raw[pos,:12]=take((cl[pair+'_ix'],cl[pair]),idx)
        gi=ix[s.fold[ix]==k]
        assert np.array_equal(gi,np.sort(gi))
        raw[pos,12]=take((gi,gr[b.key((j,))+'v'+str(k)].mean(0)),idx)
        assert np.isin(idx,cl[pair+'_ix']).all()
    return raw,raw[:,kept[j]]
def choose(job):
    c,e,i=job
    s=b.Split(c,e,i)
    t=b.Stacker(s,['chemical','core']+ALL[3:])
    t.choose()
    h=b.contexts(c)
    assert len(h)==1 and np.all(s.y[s.test]==-1)
    n=len(s.tr)
    records=[]; choices=[]; tab=pd.DataFrame({'setting':c,'assay':e,'outer':i,'idx':s.test})
    with ExitStack() as ctx:
        chem=setup(s,t,ctx,False); full=setup(s,t,ctx,True)
        basemat={'Q':t.pred['Q'][:,None],'QS':chem[-1],'QS_full':full[-1]}
        for j,val in s.blocks.items():
            train,v=s.parts([j])
            assert np.array_equal(val,v) and np.array_equal(val,t.order[t.source==j])
            assert not np.intersect1d(b.groups[train],b.groups[np.r_[val,s.test]]).size
            a=s.y[train];y=s.y[val]
            split={k:(s.fold[train]==k) for k in s.blocks if k!=j}
            for k,pos in split.items():assert np.array_equal(train[pos],s.blocks[k])
            raw,st=validate_chem(s,j,train,split,chem)
            _,wide=validate_chem(s,j,train,split,full)
            training={'Q':raw[:,[t.choices['Q']['idx'][j]]],'QS':st,'QS_full':wide}
            validation={z:a0[t.source==j] for z,a0 in basemat.items()}
            base={z:roc_auc_score(y,b.logit(training[z],a,validation[z])) for z in basemat}
            for tag in ALL:
                name=h+tag
                if tag in BASIC[:3]:
                    x=take(b.read_x(name),train)
                    xv=take(b.read_x(name),val)
                else:
                    x=np.empty((len(train),969),dtype=b.response(s,name,(j,))[1].dtype)
                    for k,pos in split.items():x[pos]=take(b.response(s,name,(j,k)),train[pos])
                    xv=take(b.response(s,name,(j,)),val)
                assert x.shape==(len(train),969) and xv.shape==(len(val),969)
                vv=t.pred[name][t.source==j]
                chk=np.max(np.abs(vv-b.logit(x,a,xv)))
                assert chk<1.e-7,(job,j,tag,chk)
                vf=np.empty(len(a))
                for pos in split.values():vf[pos]=b.logit(x[~pos],a[~pos],x[pos])
                for z in basemat:
                    pred=b.logit(np.column_stack([training[z],vf]),a,np.column_stack([validation[z],vv]))
                    gain=roc_auc_score(y,pred)-base[z]
                    records.append((c,e,i,j,z,tag,len(y),base[z],gain,chk))
        result=pd.DataFrame(records,columns=['setting','assay','outer','inner','base','candidate','n_val','base_auc','gain','readout_error'])
        for ref,xx in basemat.items():
            gain=result[result.base==ref].pivot(index='inner',columns='candidate',values='gain')[ALL]
            assert gain.shape==(4,17) and gain.notna().all().all()
            gain=gain.mean()
            tab[ref]=b.logit(xx[:n],s.y[s.tr],xx[n:])
            def score(name):
                x=np.column_stack((xx,t.pred[h+name]))
                return b.logit(x[:n],s.y[s.tr],x[n:])
            for tag in ALL:tab[ref+'_'+tag]=score(tag)
            for size,pool in CAND.items():
                v=gain.loc[pool].round(12)
                sel=v.idxmax()
                choices.append((c,e,i,ref,size,sel,gain[sel],np.sum(v==v.max())))
                tab[ref+'_choose'+str(size)]=tab[ref+'_'+sel]
                tab[ref+'_gate'+str(size)]=tab[ref+'_'+sel] if v.max()>0 else tab[ref]
    return result,choices,tab
def main():
    jobs=b.tasklist(b.cells)
    if '--test' in sys.argv: jobs=[('HepaRG','ARE',1)]
    with mp.get_context('fork').Pool(min(int(os.getenv('JOBS','6')),len(jobs))) as pool:
        results=[]
        for idx,part in enumerate(pool.imap(choose,jobs,chunksize=1)):
            results.append(part)
            if idx%5==0:print(idx+1,len(jobs),flush=True)
    allval=pd.concat([z[0] for z in results])
    choices=pd.DataFrame([x for z in results for x in z[1]],columns=['setting','assay','outer','base','size','selected','gain','ties'])
    tab=pd.concat([z[2] for z in results],ignore_index=True)
    saved=pd.read_table(ROOT/'input/selections.tsv',float_precision='round_trip')
    rv=choices.query('base=="Q" and size==8').merge(saved,on=['setting','assay','outer'],validate='one_to_one')
    assert len(rv)==len(jobs) and (rv.selected_x==rv.selected_y).all()
    np.testing.assert_allclose(rv.gain,rv.inner_gain,atol=1.e-10,rtol=0)
    z=pd.read_table(ROOT/'../ranking/input/outer.tsv.gz',float_precision='round_trip')
    keys=['setting','assay','outer','idx']
    merged=tab.merge(z,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    for ref in ('Q','QS','QS_full'):
        for met in ['']+['_'+m for m in BASIC]:
            p=ref+met
            np.testing.assert_allclose(merged[p+'_new'],merged[p+'_old'],atol=1.e-9,rtol=0)
    print('Validation/selection/score records',len(allval),len(choices),len(tab),'Largest readout error',allval.readout_error.max(),flush=True)
    if '--test' in sys.argv:return
    assert (len(allval),len(choices),len(tab))==(12240,540,11097)
    for name,z in [('validation',allval),('choices',choices),('outer',tab)]:
        z.to_csv(OUT/(name+'.tsv.gz'),sep='\t',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':main()
