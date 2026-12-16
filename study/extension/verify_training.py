"""Independent reconstruction of exclusion blocks, model selection and training durations.
The graph history, candidate probabilities and calibration records must all agree.
"""
from metrics import *
import json,os,sys
import fit
def audit(job):
    c,e,o=job
    s=fit.b.Split(*job)
    h=output/'qfit'/s.key
    q=np.load(str(h)+'_classic.npz')
    g=np.load(str(h)+'_graph.npz')
    hist=json.loads(Path(str(h)+'_graph.json').read_text())
    assert len(hist)==5 and len(fit.c.exclusions)==11
    seeds=(101,202,303)
    rows=[]
    err=0.
    checks=0
    for exc in fit.c.exclusions:
        k='x'+''.join(map(str,exc))
        a,v=s.parts(exc)
        assert not set(a)&set(s.test) and not np.intersect1d(fit.b.groups[a],fit.b.groups[v]).size
        assert np.array_equal(q[k+'_ix'],v) and q[k].shape==(len(v),12)
        assert np.isfinite(q[k]).all() and (q[k]>=0).all() and (q[k]<=1).all()
        cache=Path(str(h)+'_classic')/(k+'.npz')
        if cache.is_file():
            with np.load(cache) as z:
                assert np.array_equal(z['train'],a) and np.array_equal(z['rows'],v)
                assert np.array_equal(q[k],z['pred'])
            checks+=1
        if len(exc)>1:continue
        assert g[k].shape==(3,len(v)) and np.array_equal(g[k+'_ix'],v)
        assert np.isfinite(g[k]).all() and (g[k]>=0).all() and (g[k]<=1).all()
        blocks=[j for j in range(1,5) if j not in exc]
        logs=hist[k]
        assert len(logs)==3*(1+len(blocks))
        ids=set()
        selected={seed:[] for seed in seeds}
        for row in logs:
            trace=row['history']
            t=row.get('validation_fold',0)
            seed=row['seed']
            assert (seed,t) not in ids
            ids.add((seed,t))
            assert row['epochs_run']==len(trace)
            assert [it[0] for it in trace]==list(range(1,len(trace)+1))
            assert all(np.isfinite([h[1],h[3]]).all() for h in trace)
            length=row['selected_epoch']
            if t:
                assert t in blocks and seed in seeds
                assert row['val_n']==len(s.blocks[t]) and row['train_n']==len(a)-len(s.blocks[t])
                assert row['reason']=='patience'
                crit=[z[2] for z in trace]
                assert np.isfinite(crit).all()
                assert np.argmin(crit)+1==length and row['best_loss']==min(crit)
                err=max(err,abs(row['best_loss']-row['restored_loss']))
                anchor=np.inf
                last=0
                for step,value in enumerate(crit,1):
                    assert step-last<=10
                    if value<anchor-1e-4:
                        anchor=value
                        last=step
                assert len(crit)-last==10
                selected[seed].append(length)
            else:
                assert row['reason']=='refit' and row['train_n']==len(a) and row['val_n']==0
                assert all(z[2] is None for z in trace)
                assert len(selected[seed])==len(blocks)
                assert length==len(trace)==int(np.ceil(np.median(selected[seed])))
            rows.append(dict(context=c,endpoint=e,outer=o,excluded=sum(exc),validation=t,seed=seed,
                     training_n=row['train_n'],validation_n=row['val_n'],chosen=length,epochs=len(trace),
                     stop=row['reason'],restored_difference=None if not t else abs(row['restored_loss']-min(crit))))
    assert err<=1e-6 and len(rows)==63 and set(s.y[s.test])=={-1}
    assert checks in [0,11]
    if (output/'scores'/(s.key+'.json')).exists():
        js=json.loads((output/'scores'/(s.key+'.json')).read_text())
        assert js['n']==len(s.tr)
        selected_rows=[]
        for rule,sel in js['selection'].items():
            labels=sel['columns']
            vals=np.stack([js['inner_auc'][k] for k in labels],axis=1)
            assert vals.shape==(5,len(labels)) and vals.min()>=0 and vals.max()<=1
            best=np.argmax(vals,axis=1)
            assert np.array_equal(best,sel['idx'])
            assert np.array_equal(np.asarray(labels)[best],sel['selected'])
            for m in range(5):
                selected_rows.append(dict(context=c,endpoint=e,outer=o,omitted=m,rule=rule,choice=labels[best[m]],
                                      mean_inner_auc=vals[m,best[m]],candidates=len(labels),tied=(vals[m]==vals[m,best[m]]).sum()))
        with np.load(output/'scores'/(s.key+'.npz')) as z:
            assert np.array_equal(z['index'],s.test) and np.isfinite(z['pred']).all()
    else:
        selected_rows=[]
    if c==fit.ALL:
        with np.load(data.root/f'scores/all/screening_{e}_{o}.npz') as z:
            assert (fit.b.f.screening.iloc[z['index']]==1).all()
    q.close();g.close()
    return rows,selected_rows
def main():
    global data,output
    cfg=parse(__doc__,['extra','labels'])
    data=Data(cfg)
    output=data.out
    fit.setup(data.root,output)
    jobs=fit.AUX_JOBS if cfg.step=='extra' else fit.LARGE_JOBS
    logs,selected=[],[]
    for job in jobs:
        a,b=audit(job)
        logs+=a
        selected+=b
    df=pd.DataFrame(logs)
    ids=pd.DataFrame(selected)
    assert len(ids)==len(jobs)*(35 if cfg.step=='extra' else 25),(len(ids),ids.rule.value_counts())
    meta=pd.DataFrame([json.loads((output/'meta'/('_'.join(map(str,job))+'.json')).read_text()) for job in jobs])
    data.write('fit_checks_'+cfg.step,meta)
    data.write('durations_'+cfg.step,df)
    data.write('selection_'+cfg.step,ids)
    print(df.groupby('stop').epochs.agg(['size','sum','min','median','max']))
    print(ids.loc[ids.omitted.eq(0)].groupby(['rule','choice']).size().to_string())
    if cfg.step=='labels':
        print('Outside studies',int(meta.n_screen.sum()),'maximum deviation',meta.filter(regex='^err_').max().max())
if __name__=='__main__':main()
