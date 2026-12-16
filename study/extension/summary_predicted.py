"""Apply the same dose-resolved summaries to frozen predictions.
Use the predictor selected by training AUROC on the primary integrated response.
No summary, pooling or dose rule can re-select a predictor.
"""
from metrics import *
from dose import lr
import sys,multiprocessing as mp
from threadpoolctl import threadpool_limits
import summary_response as sr

protocol=['Magnitude','Sim','Sim+Magnitude','Sim+Magnitude+M','ConcatM','Sim+Magnitude+ConcatM']
def label(m,name):
    return 'QS+'+'+'.join(m+f for f in name.split('+')) if m!='M' else 'QS+'+name

def fit(job):
    c,e,j=job
    s=b.Split(c,e,j)
    h=exposure(c)
    r.read_chemical(s)
    r.read_features(s,'core')
    t=comb.Stacker(s,['chemical','core'])
    t.choose()
    chosen=t.choices[h+'V']['idx'][t.source]
    n=len(s.tr)
    raw={}
    checks={}
    for model in ['PR','LDM']:
        idx,_,feats=sr.features(c,model)
        design={k:np.full(b.N,np.nan) for k in [*feats,'Sim']}
        for g in range(5):
            ex=(g,) if g else ()
            a,o=s.parts(ex)
            xa=np.searchsorted(idx,a)
            xo=np.searchsorted(idx,o)
            assert np.array_equal(idx[xa],a) and np.array_equal(idx[xo],o)
            for key,x in feats.items():
                design[key][o]=lr(x[xa],s.y[a],x[xo])
            sim=np.full((len(a),4),np.nan)
            for block,rows in s.blocks.items():
                if block in ex:continue
                sim[np.searchsorted(a,rows)]=sr.readref(s,ex+(block,),rows,model)
            design['Sim'][o]=lr(sim,s.y[a],sr.readref(s,ex,o,model))
        raw[model]={name:y[t.order] for name,y in design.items()}
        checks[model]=np.max(abs(raw[model]['M']-t.pred[h+model]))
        assert checks[model]<1e-12,(job,model,checks)
    raw['V']={name:np.choose(chosen,[raw[m][name] for m in ['PR','LDM']]) for name in raw['PR']}
    assert np.max(abs(raw['V']['M']-t.pred[h+'V']))<1e-12
    with np.load(data.root/'scores/all'/(s.key+'.npz')) as z:
        assert np.array_equal(z['index'],s.test)
        archive=dict(zip(z['columns'].tolist(),z['pred'].T))
    out={}
    for model in ['V','PR','LDM']:
        for name in ['M',*protocol]:
            xx=np.column_stack([t.pred[k] for k in comb.qfams]+[raw[model][k] for k in name.split('+')])
            val=lr(xx[:n],s.y[s.tr],xx[n:])
            if name=='M':
                arm='QS+'+model
                if 'QS+'+h+model in archive:
                    checks[arm]=np.max(abs(val-archive['QS+'+h+model]))
                    assert checks[arm]<1.e-10
            else:arm=label(model,name)
            out[arm]=val
            if model=='V' and name=='ConcatM':
                xx=np.column_stack([t.pred['Q'],raw[model][name]])
                qv=lr(xx[:n],s.y[s.tr],xx[n:])
                checks['Q+ConcatV']=np.max(abs(qv-archive['Q+'+h+'ConcatV']))
                assert checks['Q+ConcatV']<1.e-9,checks
    return job,pd.DataFrame(out,index=s.test),dict(context=c,endpoint=e,outer=j,tests=len(s.test),**checks)

def run():
    global data,b,r,comb
    opt=parse(__doc__)
    data=sr.data=Data(opt)
    os.environ.update(MS=str(data.root/'study'),PR=str(data.root/'upstream'),DD=str(data.root/'design'))
    sys.path.insert(0,str(data.root/'src'))
    import base as b, readout as r, combine as comb
    sr.b,sr.r=b,r
    r.outpath=lambda split,branch:data.out/'refit_dose'/branch/(split.key+'.npz')
    comb.outpath=r.outpath
    jobs=list(itertools.product(CELLS,MAIN,range(1,6)))
    for c,model in itertools.product(CELLS,['PR','LDM']):
        sr.features(c,model)
        for k in range(1,6):
            for size in [0,1,2]:
                for ex in itertools.combinations(range(1,5),size):
                    sr.reference(c,k,ex,model)
        print('Confirmed fold exclusion',c,model,flush=True)
    with mp.get_context('fork').Pool(opt.j) as pool:
        results=pool.map(fit,jobs)
    data.write('predicted_summary_checks',[r0[2] for r0 in results])
    full={}
    measured=read(data.stats/'summary_scores.tsv')
    for c,e in itertools.product(CELLS,MAIN):
        scores=pd.concat([v for (g,h,k),v,_ in results if (g,h)==(c,e)]).sort_index()
        u=measured[(measured.context==c)&(measured.endpoint==e)].copy()
        u.index=data.index.get_indexer(u.parent_key)
        assert scores.index.equals(u.index)
        assert abs(scores['QS+V']-u['QS+V']).max()<1.e-12
        u=u.join(scores.drop(columns=['QS+V']))
        u['hash']=u.parent_key.map(hkey)
        full[c,e]=u
    data.write('predicted_summary_scores',pd.concat(full.values()).drop(columns=['hash']))
    sr.full=full
    sr.bs=tuple(Bootstrap(full.values(),seed=s) for s in (20261218,20261221))
    sr.arms=['QS']+['QS+'+m for m in ['M','V','PR','LDM']]+[label(m,f) for m in ['M','V','PR','LDM'] for f in protocol]
    pairs=[(k,'QS') for k in sr.arms[1:]]+[('QS+M','QS+V')]+[(label('M',f),label('V',f)) for f in protocol]
    pairs+=[(label(m,f),'QS+'+m) for m in ['V','M'] for f in protocol]
    with mp.get_context('fork').Pool(opt.j) as pool:
        out=pool.map(sr.evaluate,full.keys())
    rows=[]
    for context,endpoint in list(full)+[('all','mean'),*[(c,'mean') for c in CELLS]]:
        sel=[l for l in out if context in ['all',l[0][0]] and endpoint in [l[0][1],'mean']]
        z=equal([t[1] for t in sel])
        d=pd.concat([full[t[0]] for t in sel])
        npair=sum(t[2] for t in sel)
        tests=sum(t[4] for t in sel)
        hits=dict(zip(sr.arms,np.sum([t[3] for t in sel],axis=0)))
        if context=='all':
            assert (npair,tests,hits['QS'],hits['QS+V'],hits['QS+M'])==(1306,1114,651,653,702)
        for i,metric in enumerate(['AUROC','AP','Adjacent %','Per 100 tests']):
            for a,ref in pairs:
                rows.append(dict(context=context,endpoint=endpoint,tasks=len(sel),metric=metric,arm=a,reference=ref,**summ(d),
                                 pairs=npair,slots=tests,hits=hits[a],ref_hits=hits[ref],**ci(z[a][:,i],'score'),**ci(z[ref][:,i],'baseline'),
                                 **ci(z[a][:,i]-z[ref][:,i],'change')))
    data.write('predicted_summary_effects',rows)
    print(pd.DataFrame(rows).query('metric=="AUROC" and context=="all" and reference=="QS"')[['arm','change','change_lo','change_hi']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run()

