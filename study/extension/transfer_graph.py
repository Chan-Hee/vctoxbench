"""Score the 93 external structures with strictly source-trained graph models."""
from pathlib import Path
import argparse,sys,os,json
import numpy as np
import pandas as pd
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
out=a.out.resolve()
root=a.archive.resolve()
graph=out/'transfer/graph'
graph.mkdir(exist_ok=True,parents=True)
os.environ.update(MS=str(root/'study'),PR=str(root/'upstream'),DD=str(root/'design'))
sys.path.insert(0,str(root/'src'))
from base import f,groups,seeds,Split,save_npz,cohort_mask
import qgraph as g
ext=pd.read_table(root/'validation/transfer/eligibility.tsv',index_col=0)
ix=ext.pos.to_numpy()
assert len(ix)==93 and np.array_equal(ext.index,f.loc[ix,'parent_key'])
assert not (cohort_mask('HepaRG') | cohort_mask('MCF7'))[ix].any()
smi=f.smiles.copy()
smi.iloc[ix]=ext.external_smiles.values
f.loc[ix,['ARE','MMP','p53']]=np.nan
run=g.Runner(g.GraphData(g.training.graph_table(smi)))
run.check(np.random.default_rng(1234).permutation(len(f)))
for e in ['ARE','MMP','p53']:
    jobroot=out if e=='p53' else root
    for i in range(1,6):
        split=Split('HepaRG',e,i)
        assert not np.intersect1d(groups[ix],groups[split.sel]).size
        assert (split.y[ix]==-1).all() and (split.y[split.test]==-1).all()
        path=jobroot/'qfit'/(split.key+'_graph')
        record_file=path.with_suffix('.json') if e=='p53' else out/'transfer'/'refits'/(split.key+'_graph.json')
        dur=json.loads(record_file.read_text())['x'][-3:]
        with np.load(path.with_suffix('.npz')) as z:
            assert np.array_equal(z['x_ix'],split.test)
            original=z['x']
        run.y[:-1].copy_(g.torch.as_tensor(split.y,dtype=g.torch.float32))
        vals=[]
        errors=[]
        for seed,m,ref in zip(seeds,dur,original):
            assert seed==m['seed'] and m['reason']=='refit'
            record=run.learn(split.tr,np.empty(0,np.int64),seed,int(m['selected_epoch']))
            p=run.predict(split.test)
            errors.append(float(np.max(np.abs(p-ref))))
            assert record['history']==m['history'] and errors[-1]<1e-6,(split.key,seed,errors[-1])
            vals.append(run.predict(ix))
        save_npz(graph/(split.key+'.npz'),ix=ix,pred=np.array(vals),error=errors)
        print(split.key,len(ix),errors,flush=True)
