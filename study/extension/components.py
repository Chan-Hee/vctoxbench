"""Test the contribution of the RNA term without changing structural coefficients.

Run after nominal_fit.py in the same output directory. Withholding the RNA input sets
its standardized score to zero. Adding the fitted RNA term to the original logit
preserves all original structural weights and the intercept.
"""
from metrics import Data, Bootstrap, MAIN, CELLS, read, exposure, parse, ci
from neighbours import make_pairs, bootstrap_pairs
from yield_cost import simulate, quota
from scipy.special import expit
import fit, itertools, multiprocessing as mp
import pandas as pd
import numpy as np

def estimate(chemical,rna,labels,test):
    r=fit.r
    x=chemical if rna is None else np.column_stack((chemical,rna))
    n=len(labels)
    assert (labels>=0).all() and test.min()>=n
    m=r.make_pipeline(r.StandardScaler(),r.LogisticRegression(**fit.b.cfg['fixed_readout']))
    m.fit(x[:n],labels)
    logits=m.decision_function(x[test])
    if rna is None:return logits
    weights=m[-1].coef_[0]
    transformed=m[0].transform(x[test])
    chemical_part=transformed[:,:-1]@weights[:-1]+m[-1].intercept_[0]
    effect=transformed[:,-1]*weights[-1]
    np.testing.assert_allclose(chemical_part+effect,logits,rtol=0,atol=1e-12)
    return chemical_part,effect

def generate(job):
    c,e,i=job
    b,r,comb=fit.b,fit.r,fit.comb
    h=exposure(c)
    s=b.Split(c,e,i)
    a=b.Split('AllLabels',e,i)
    a.cohort='screening'
    assert (s.y[s.test]==-1).all() and (a.y[a.test]==-1).all()
    # The primary qfit files are in the benchmark. Keep all intermediate scores in the run.
    r.outpath=comb.outpath=lambda split,k:data.out/'outofsample'/k/(split.key+'.npz')
    r.W=data.root
    r.read_chemical(s)
    r.read_features(s,'core')
    p=comb.Stacker(s,['chemical','core'])
    p.choose()
    t=comb.Stacker(a,['chemical','nominal'])
    t.choose()
    v=pd.Index(t.order).get_indexer(p.order)
    assert v.min()>=0 and np.array_equal(t.source[v],p.source)
    n=len(s.tr)
    idx=np.arange(n,len(p.order))
    assert np.array_equal(s.test,t.order[v[idx]])
    x=np.stack([p.pred[k] for k in comb.qfams],axis=1)
    y=np.stack([t.pred[k] for k in comb.qfams],axis=1)
    values={}
    for design,model,matrix,positions in [('paired',p,x,idx),('full',t,y,v[idx])]:
        labels=model.s.y[model.s.tr]
        base=estimate(matrix,None,labels,positions)
        store=pd.DataFrame({'design':design,'context':c,'endpoint':e,'outer_fold':i,
            'parent_key':b.ids[s.test],'reference_logit':base,'QS':expit(base)},index=s.test)
        for source in ['M','V']:
            if source=='M':
                matched=matrix if design=='paired' else y[v]
                fixed,term=estimate(matched,p.pred[h+'M'],s.y[s.tr],idx)
            else:
                fixed,term=estimate(matrix,model.pred[h+'V'],labels,positions)
            store[source+'_logit']=term
            store[source+'_structure_logit']=fixed
            store[source+'_joint']=expit(fixed+term)
            store[source+'_zero']=expit(fixed)
            store[source+'_fixed']=expit(base+term)
        values[design]=store
    return pd.concat(values.values())

arms=['QS']+[s+'_'+k for s in ('M','V') for k in ('joint','zero','fixed')]
def evaluate(job):
    c,e,design=job
    table=panel[c,e,design]
    a,b=make_pairs(table,'QS','adjacent0')
    val=table[arms].to_numpy()
    d=val[a]-val[b]
    corr=bootstrap_pairs(pw(table),a,b,(d>0)+.5*(d==0))
    w=yw(table)
    parts=[t.index.values for i,t in table.groupby('outer_fold')]
    slots=quota(np.stack([w[:,ix].sum(1) for ix in parts],1))
    hits=np.zeros((len(w),len(arms)),dtype=np.int64)
    for k,ix in enumerate(parts):
        part=table.iloc[ix]
        order=np.stack([np.lexsort((part['hash'].to_numpy(),-part[col].to_numpy())) for col in arms])
        tmp,_,_=simulate(np.ascontiguousarray(w[:,ix]),part.y.to_numpy(np.int64),order,slots[:,k].copy(),np.zeros(1))
        hits+=tmp
    scores=np.stack([corr*100,hits*100/slots.sum(1)[:,None]],axis=2)
    return c,e,design,len(a),slots[0].sum(),hits[0],scores

def summarise(g,c,e):
    design=g[0][2]
    assert all(j[2]==design for j in g)
    pairs=sum(k[3] for k in g)
    tests=sum(k[4] for k in g)
    hits=np.sum([k[5] for k in g],axis=0)
    means=np.mean([k[6] for k in g],axis=0)
    if c=='all':
        assert (pairs,tests)==(1306 if design=='paired' else 1215,1114)
        assert list(hits[[0,1,4]])==([651,702,653] if design=='paired' else [717,760,716])
        assert np.round(means[0,[0,1,4],0],1).tolist()==([52.4,64.1,52.] if design=='paired' else [49.6,62.4,50.1])
    rows=[]
    for j,name in enumerate(['Correct pairs (%)','Actives per 100 tests']):
        for k in ['M','V']:
            for key,ref in [('joint','QS'),('fixed','QS'),('zero','QS'),('joint','zero'),('joint','fixed')]:
                key=k+'_'+key
                ref=ref if ref=='QS' else k+'_'+ref
                a,b=arms.index(key),arms.index(ref)
                score,reference=means[:,a,j],means[:,b,j]
                rows.append(dict(context=c,endpoint=e,design=design,tasks=len(g),metric=name,pairs=pairs,tests=tests,
                    arm=key,reference=ref,hits=hits[a],initial=hits[b],**ci(score,'score'),**ci(reference,'baseline'),
                    **ci(score-reference,'change')))
    return rows

def run():
    global data,pw,yw,panel
    cfg=parse(__doc__)
    data=Data(cfg)
    fit.setup(data.root,data.out)
    full=read(data.stats/'nominal_scores.tsv').set_index(['context','endpoint','parent_key'])
    with mp.get_context('fork').Pool(cfg.j) as pool:
        frames=pool.map(generate,fit.PAIRED)
    logit=pd.concat(frames).reset_index(drop=True)
    data.write('component_scores',logit)
    panel={}
    for c,e,design in itertools.product(CELLS,MAIN,['paired','full']):
        d=data.scores(c,e,'primary' if design=='paired' else 'broad').reset_index(drop=True)
        a=logit[(logit.context==c)&(logit.endpoint==e)&(logit.design==design)].set_index('parent_key').loc[d.parent_key]
        nominal=full.loc[c,e].loc[d.parent_key]
        assert len(d)==len(a) and np.array_equal(d.outer_fold,a.outer_fold)
        np.testing.assert_allclose(a.QS,d['QS' if design=='paired' else 'QS_all'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(a.M_joint,d['QS+M'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(a.V_joint,d['QS+V'] if design=='paired' else nominal.QS_full_V,rtol=0,atol=1e-10)
        d[arms]=a[arms].to_numpy()
        panel[c,e,design]=d
    pw=Bootstrap(panel.values(),seed=20261218)
    yw=Bootstrap(panel.values(),seed=20261221)
    bootstrap_pairs(np.ones((1,2),dtype=np.int16),np.array([0]),np.array([1]),np.ones((1,4)))
    with mp.get_context('fork').Pool(cfg.j) as pool:
        stats=pool.map(evaluate,panel)
    rows=[]
    for k in stats:rows.extend(summarise([k],k[0],k[1]))
    for design in ['paired','full']:
        rows.extend(summarise([t for t in stats if t[2]==design],'all','mean'))
    out=pd.DataFrame(rows)
    data.write('component_effects',out)
    print(out.query('context=="all" and reference=="QS"')[['design','arm','metric','hits','score','change','change_lo','change_hi']].round(3).to_string(index=False))

if __name__=='__main__':run()
