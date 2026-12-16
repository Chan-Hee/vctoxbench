"""Working-archive reconciliation for the expanded structural comparison.
The complete 550-block evaluation uses fit.py graph. This separate provenance
check compares all 150 expanded-label blocks with the earlier screening run.
Access to that earlier run's unpacked training directory is optional.
"""
from metrics import *
import fit,json
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def array_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def run():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('archive','out','original'):
        p.add_argument('--'+x,type=Path,required=True)
    cfg=p.parse_args()
    data=Data(cfg)
    fit.setup(data.root,data.out)
    b=fit.b
    ledger=[]
    original_batch=[]
    for job in fit.LARGE_JOBS:
        s=b.Split(*job)
        trained=b.f[s.ep].notna().to_numpy()&b.f.any_primary.eq(1).to_numpy()&(b.folds[:,s.i]!=0)
        assert np.array_equal(np.flatnonzero(trained),s.tr)
        assert not s.moves
        legacy=cfg.original/'qfit'/f'screening_{s.ep}_{s.i}_graph'
        new=data.out/'qfit'/(s.key+'_graph')
        old_history=json.loads(legacy.with_suffix('.json').read_text())
        records={};arrays={}
        with np.load(legacy.with_suffix('.npz')) as full:
            for j in range(5):
                k='x'+(str(j) if j else '')
                train,query=s.parts([j] if j else [])
                assert not set(train)&set(s.test)
                if j:assert not set(query)&set(s.test)
                folder=new
                source=folder/(k+'.npz')
                log=folder/(k+'.json')
                history=json.loads(log.read_text())
                assert history==old_history[k],(s.key,k)
                for r in history:
                    v=r.get('validation_fold',0)
                    valid=(s.fold[train]==v)
                    assert r['train_n']==sum(~valid) and r['val_n']==sum(valid)
                records[k]=history
                with np.load(source) as f:
                    assert np.array_equal(query,f[k+'_ix'])
                    assert np.isfinite(f[k]).all()
                    for key in f.files:
                        if j or key.startswith('xv'):assert np.array_equal(full[key],f[key])
                        arrays[key]=f[key]
                    q=full[k+'_ix']
                    assert np.array_equal(q,query if j else query[b.f.screening.to_numpy()[query]==1])
                    ix=np.searchsorted(query,q)
                    if j==0:
                        original_batch.append(pd.DataFrame(dict(context=s.key,position=q,original=full[k].mean(0).astype('f8'))))
                    delta=float(np.max(np.abs(full[k]-f[k][:,ix])))
                    assert delta<=1e-6 and (not j or delta==0),(s.key,k,delta)
                ledger.append(dict(endpoint=s.ep,fold=s.i,block=k,origin='new fit',
                    train=len(train),query=len(query),compared=len(q),histories=len(history),same_history=True,largest_score_difference=delta,
                    training_indices_sha256=array_hash(train),test_indices_sha256=array_hash(query),source_npz_sha256=sha(source),
                    source_json_sha256=sha(log),prior_aggregate_sha256=sha(legacy.with_suffix('.npz'))))
        with np.load(new.with_suffix('.npz')) as f:
            for k,v in arrays.items():assert np.array_equal(f[k],v)
        assert records==json.loads(new.with_suffix('.json').read_text())
    t=pd.DataFrame(ledger)
    assert len(t)==150 and t.origin.eq('new fit').all()
    data.write('graph_provenance',t)
    data.write('screening_reference',pd.concat(original_batch,ignore_index=True))
    print(t.groupby(['block','origin']).agg({'histories':['size','sum'],'compared':'sum','largest_score_difference':'max'}))
if __name__=='__main__':run()
