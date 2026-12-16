"""Give the frozen RNA readouts all training labels at common nominal exposures."""
import os,sys,hashlib,multiprocessing as mp
import pandas as pd
import numpy as np
from metrics import parse,Data,read
import fit
from pathlib import Path

def load_features(tag):
    return matrices[tag]

def nominal(cohort,part):
    assert part=='nominal'
    fields='HF' if cohort=='screening' else ('H' if cohort=='HepaRG' else 'F')
    return {h+m:'S'+h+m for h in fields for m in ('PR','LDM')}

def check_screen(v,task):
    # Fit on all labelled training compounds, compare only the earlier unprofiled queries.
    p=v.s
    z=data.root/'scores/all'/f'screening_{p.ep}_{p.i}.npz'
    with np.load(z) as ref:
        idx=ref['index']
        assert np.array_equal(idx,p.test[fit.b.f.screening.values[p.test]==1])
        rows=np.searchsorted(p.test,idx)
        checks={}
        for k in ['Q','QS','HV','FV','OneV','Q+HV','Q+FV','Q+OneV','QS+HV','QS+FV','QS+OneV']:
            original=ref['pred'][:,ref['columns'].tolist().index(k)]
            err=np.max(np.abs(v.scores[k][rows]-original))
            assert err<(1e-10 if '+' not in k and k.endswith('V') else 1e-6),(task,k,err)
            checks[k]=err
    return len(idx),checks

def train(job):
    b,r,comb=fit.b,fit.r,fit.comb
    _,e,i=job
    split=b.Split(*job)
    r.read_chemical(split)
    # The selector uses the two baseline cell contexts. The masked split and
    # qfit key continue to cover the entire held-out block for this assay.
    split.cohort='screening'
    r.read_features(split,'nominal')
    v=comb.Stacker(split,['chemical','nominal'])
    v.choose()
    for field in ['Q','QS']:
        v.add(field)
        for k in ['HV','FV','OneV']:
            v.add(k)
            v.add(field,k)
    n,errors=check_screen(v,job)
    records=[]
    details=[]
    for cell,h in zip(['HepaRG','MCF7'],'HF'):
        partial=b.Split(cell,e,i)
        r.read_features(partial,'nominal')
        u=comb.Stacker(partial,['nominal'])
        u.choose()
        idx=pd.Index(v.order).get_indexer(u.order)
        assert (idx>=0).all() and np.array_equal(v.source[idx],u.source)
        nt=len(partial.tr)
        pos=idx[nt:]-len(split.tr)
        assert min(pos)>=0 and (idx[:nt]<len(split.tr)).all()
        assert np.array_equal(partial.test,split.test[pos])
        assert (partial.y[partial.test]==-1).all() and (split.y[split.test]==-1).all()
        for k in comb.qfams+['Q']:
            u.pred[k]=v.pred[k][idx]
        u.pred['ExpandedV']=v.pred[h+'V'][idx]
        z=pd.DataFrame(dict(context=cell,endpoint=e,outer_fold=i,parent_key=b.ids[partial.test],
                            split_group=b.f.split_group.values[partial.test],y=b.f[e].values[partial.test].astype(int)))
        for base in ['Q','QS']:
            u.add(base)
            u.add(base,h+'V')
            u.add(base,'ExpandedV')
            z[base+'_paired_cal']=u.scores[base]
            z[base+'_paired_V']=u.scores[base+'+'+h+'V']
            z[base+'_expanded_V']=u.scores[base+'+ExpandedV']
            z[base+'_full']=v.scores[base][pos]
            z[base+'_full_V']=v.scores[base+'+'+h+'V'][pos]
            z[base+'_full_OneV']=v.scores[base+'+OneV'][pos]
        records.append(z)
        for name,item in [('paired',u),('expanded',v)]:
            for hold in range(5):
                details.append(dict(context=cell,endpoint=e,outer_fold=i,omitted=hold,labels=name,
                    fit_n=len(item.s.parts([hold] if hold else [])[0]),choice=item.choices[h+'V']['selected'][hold],
                    PRnet=item.auc[h+'PR'][hold],LDM=item.auc[h+'LDM'][hold],
                    setting=v.choices['OneV']['selected'][hold] if item is v else ''))
    return pd.concat(records),pd.DataFrame(details),dict(endpoint=e,outer_fold=i,queries=n,**errors)

def run():
    global data,matrices
    cfg=parse(__doc__)
    data=Data(cfg)
    fit.setup(cfg.archive,cfg.out)
    matrices={}
    for t in read(data.out/'nominal'/'inputs.tsv').itertuples():
        with np.load(data.out/'nominal'/(t.matrix+'.npz')) as z:
            x=z['palette'][z['lookup']]
            assert hashlib.sha256(x.tobytes()).hexdigest()==t.matrix_sha256
            assert fit.b.sha(data.root/f'study/cache_inputs/screening_{t.context}.tsv')==t.request_sha256
            assert np.array_equal(z['index'],np.flatnonzero(fit.b.cohort_mask('screening')))
            matrices[t.matrix]=(z['index'],x)
    fit.r.raw_keys=nominal
    fit.r.read_x=load_features
    scores,details,checks=[],[],[]
    with mp.get_context('fork').Pool(cfg.j) as pool:
        for rec,selection,diag in pool.imap_unordered(train,fit.LARGE_JOBS):
            print(len(checks)+1,diag['endpoint'],diag['outer_fold'],max(list(diag.values())[3:]),flush=True)
            scores.append(rec)
            details.append(selection)
            checks.append(diag)
    d=pd.concat(scores).sort_values(['context','endpoint','parent_key']).reset_index(drop=True)
    assert (len(d),d.parent_key.nunique(),d.split_group.nunique())==(11097,1839,1068)
    for c,e in d.groupby(['context','endpoint']).groups:
        q=data.scores(c,e,'broad').set_index('parent_key')
        t=d[(d.context==c)&(d.endpoint==e)].set_index('parent_key')
        q=q.loc[t.index]
        np.testing.assert_array_equal(q.y,t.y)
        np.testing.assert_array_equal(q.outer_fold,t.outer_fold)
        for base in ['Q','QS']:
            np.testing.assert_allclose(t[base+'_full'],q[base+'_all'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(t[base+'_paired_cal'],q[base],atol=1e-12,rtol=0)
    data.write('nominal_scores',d)
    data.write('nominal_selection',pd.concat(details).sort_values(['context','endpoint','outer_fold','omitted','labels']))
    data.write('nominal_checks',pd.DataFrame(checks).sort_values(['endpoint','outer_fold']))
if __name__=='__main__':run()

