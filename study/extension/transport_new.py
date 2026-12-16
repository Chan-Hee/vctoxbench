"""Cross-study assessment in GSE296254 on the original 93 new structural groups/parents.
Pass --counts for the optional exact-symbol panel. Use the archival CPU environment.
"""
from metrics import *
import multiprocessing as mp,sys,json,warnings
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter('error',ConvergenceWarning)

def exact_source(genes):
    ix=pd.Index(read(root/'study/analysis/rna/common_genes.tsv').symbol).get_indexer(genes)
    assert ix.min()>=0
    raw=np.load(a.counts/'study/cache_rna/HepaRG/common_delta.npy',mmap_mode='r')
    req=read(a.counts/'study/cache_inputs/HepaRG_records.tsv')
    u=req.groupby(['parent_key','dose_level'])
    assert np.array_equal(np.unique(req.parent_key),b.ids[origin])
    arr=np.stack([raw[q.row_id.values][:,ix].mean(0,dtype=np.float64).astype('f4') for _,q in u])
    return arr.reshape(len(origin),3,-1)

def reduce(req,vals,ids):
    ids=pd.Index(ids)
    key=ids.get_indexer(req.parent_key)*3+req.dose_level.values//2-2
    assert key.min()>=0
    ret=np.zeros((3*len(ids),vals.shape[1]),np.float64)
    np.add.at(ret,key,vals)
    return (ret/np.bincount(key)[:,None]).reshape(len(ids),3,-1).astype(np.float32)

def extend(arr,ix):
    z=np.full((len(f),arr.shape[1]),np.nan,np.float32)
    z[ix]=arr
    return z

def scoresets():
    sheet=d/'M.npz'
    with np.load(sheet) as obs:
        ids=obs['ids']
        target=pd.Index(ids).get_indexer(ext.index)
        assert target.min()>=0
        genes=obs['genes']
        obsRNA=obs['delta'][target]
    with np.load(root/'study/cache_inputs/HepaRG.npz') as disc:
        assert np.array_equal(disc['ids'],b.ids[origin])
        ix=pd.Index(disc['genes']).get_indexer(genes)
        assert len(ix)==835 and min(ix)>=0
        base=disc['delta'][:,:,ix]
    train={'HM':extend(b.ranked_delta(base).mean(1),origin)}
    test={'HM':b.ranked_delta(obsRNA).mean(1)}
    rq=read(root/'raw/external_HepaRG.tsv')
    for mdl,name in [('PR','PRnet'),('LDM','Perturbed-GE-LDM')]:
        with np.load(root/'profiles/main'/f'matched_HepaRG_{name}.npz') as z:
            assert np.array_equal(z['ids'],b.ids[origin]) and np.array_equal(z['genes'][ix],genes)
            train['H'+mdl]=extend(b.ranked_delta(z['delta'][:,:,ix]).mean(1),origin)
        with np.load(d/'profiles/external'/f'{mdl}.npz') as z:
            assert np.array_equal(z['ids'],rq.parent_key) and z['valid'].all()
            assert np.array_equal(z['genes'][ix],genes)
            q=reduce(rq,z['delta'][:,ix],ids)
            test['H'+mdl]=b.ranked_delta(q[target]).mean(1)
    if a.counts:
        with np.load(d/'exact_symbols.npz') as z:
            assert np.array_equal(ids,z['ids']) and len(z['genes'])==14975
            deltas=exact_source(z['genes'])
            w=np.empty((len(deltas),14975),np.float32)
            for sub in np.array_split(np.arange(len(w)),24):
                w[sub]=b.ranked_delta(deltas[sub]).mean(1)
            train['HW']=extend(w,origin)
            test['HW']=b.ranked_delta(z['delta'][target]).mean(1)
    return train,test

def predict_struct(s,t,arm):
    tag=t.choices[arm]['selected'][0] if arm!='DMP' else arm
    tr=s.tr
    test=np.r_[s.test,ext.pos.values]
    assert (s.y[test]==-1).all() and not np.intersect1d(b.groups[tr],b.groups[test]).size
    y=s.y[tr]
    fp,desc=b.fp,b.desc
    if tag.startswith('LR'):
        clf=r.make_pipeline(r.StandardScaler(),r.LogisticRegression(C=float(tag[2:]),max_iter=3000))
        p=clf.fit(desc[tr],y).predict_proba(np.vstack([desc[s.test],external_desc]))[:,1]
    elif tag.startswith('SVM') or tag.startswith('kNN'):
        x=fp[tr].astype('f4')
        km=chem.kernel(x,x)
        kt=chem.kernel(np.vstack([fp[s.test],external_fp]).astype('f4'),x)
        if tag.startswith('SVM'):
            p=expit(chem.SVC(C=float(tag[3:]),kernel='precomputed',cache_size=500).fit(km,y).decision_function(kt))
        else:
            p=chem.KNeighborsClassifier(n_neighbors=int(tag[3:]),metric='precomputed').fit(1-km,y).predict_proba(1-kt)[:,1]
    elif tag.startswith('RF'):
        vals=[]
        for seed in b.seeds:
            forest=chem.RandomForestClassifier(n_estimators=500,min_samples_leaf=int(tag[2:]),n_jobs=1,random_state=seed)
            pred=forest.fit(fp[tr].astype('f4'),y).predict_proba(np.vstack([fp[s.test],external_fp]).astype('f4'))[:,1]
            vals.append(pred)
        p=np.mean(vals,axis=0)
    else:
        assert tag=='DMP'
        with np.load(d/'graph'/(s.key+'.npz')) as z:
            assert np.array_equal(z['ix'],ext.pos.values) and np.max(z['error'])<1e-6
            p=np.r_[t.pred[arm][len(tr):],z['pred'].mean(0)]
    err=np.max(abs(p[:len(s.test)]-t.pred[arm][len(tr):]))
    assert err<1e-8,(s.key,tag,err)
    return p[len(s.test):],float(err)

def score(job):
    e,i=job
    s=b.Split('HepaRG',e,i)
    r.W=data.out if e=='p53' else root
    assert not np.isin(ext.pos,s.sel).any()
    r.read_chemical(s)
    t=comb.Stacker(s,['chemical'])
    t.choose()
    extra,check={},{}
    for fam in comb.qfams:
        extra[fam],check[fam]=predict_struct(s,t,fam)
    selected=t.choices['Q']['selected'][0]
    fam=[k for k in comb.qfams if selected==(t.choices[k]['selected'][0] if k!='DMP' else 'DMP')]
    assert len(fam)==1
    extra['Q']=extra[fam[0]]
    assert np.array_equal(t.pred['Q'][t.training_n:],t.pred[fam[0]][t.training_n:])
    for mdl,x in train.items():
        pred=np.full(len(b.ids),np.nan)
        utility=np.zeros(5)
        memo={}
        for ex in r.exclusions[:5 if mdl in ('HM','HW') else 11]:
            tr,te=s.parts(ex)
            testx=x[te] if ex else np.vstack([x[te],test[mdl]])
            values=r.logit(x[tr],s.y[tr],testx)
            if not ex:
                extra[mdl]=values[len(te):]
                values=values[:len(te)]
            memo[r.key(ex)]=(te,values)
            if len(ex)<2:pred[te]=values
        if mdl not in ('HM','HW'):
            for ex in r.exclusions[:5]:
                u=[]
                for k,j in s.blocks.items():
                    if k in ex:continue
                    ids,v=memo[r.key(ex+(k,))]
                    u.append(roc_auc_score(s.y[j],v[r.local_index(ids,j)]))
                utility[sum(ex)]=np.mean(u)
        t.pred[mdl]=pred[t.order]
        t.auc[mdl]=utility
    t.select('HV',['HPR','HLDM'])
    chosen=t.choices['HV']['selected'][0]
    extra['HV']=extra[chosen]
    out={}
    for base in ['Q','QS','']:
        for w in ['','HM','HV','HPR','HLDM']+(['HW'] if a.counts else []):
            if not base and not w:continue
            cols=(comb.qfams if base=='QS' else [base] if base else [])+([w] if w else [])
            x=np.stack([t.pred[k] for k in cols],axis=1)
            z=np.stack([extra[k] for k in cols],axis=1)
            n=t.training_n
            p=r.logit(x[:n],s.y[s.tr],np.vstack([x[n:],z]))
            name='+'.join([k for k in (base,w) if k])
            out[name]=p[len(s.test):]
            if name in ['Q','QS']:
                loc=(data.out/'scores' if e=='p53' else root/'scores/all')/(s.key+'.npz')
                with np.load(loc) as old:
                    assert np.array_equal(old['index'],s.test)
                    err=np.max(np.abs(old['pred'][:,list(old['columns']).index(name)]-p[:len(s.test)]))
                    check[name+'_calibrated']=err
                    assert err<1e-10
    return job,pd.DataFrame(out,index=ext.index),dict(endpoint=e,fold=i,training=len(s.tr),selected=selected,generator=chosen,**check)

def independent_markers():
    """Repeatability on same chemicals. The five novel AhR positives remain descriptive."""
    with np.load(d/'exact_symbols.npz') as z:
        genes=pd.Index(z['genes'])
        effects=z['delta']
        ids=pd.Index(z['ids'])
    source=read(root/'validation/marker_measurements.tsv.gz')
    source=source[source.context.eq('HepaRG')]
    markers=read(root/'validation/marker_genes.tsv')
    missing=set(markers.gene)-set(genes)
    assert missing=={'SRXN1'}
    p=markers[markers.gene.isin(genes)].groupby('programme').gene.agg(list).to_dict()
    p['CYP1A1']=['CYP1A1']
    x=read(d/'doses.tsv').set_index('parent_key')
    same=source.parent_key.unique()
    keys=ids.intersection(same)
    assert len(keys)==64
    tx=source.pivot(index='parent_key',columns='level',values='dose_uM').loc[keys].to_numpy()
    ty=x.loc[keys].to_numpy()
    aligned=np.maximum(tx/ty,ty/tx).max(1)<=1.1
    rows=[]
    rec=[]
    seen=data.panel.set_index('parent_key').loc[keys,['split_group']]
    for programme,g in p.items():
        sig=source[g].mean(axis=1)
        sc=source.assign(marker=sig).pivot(index='parent_key',columns='level',values='marker').loc[keys].to_numpy()
        transfer=effects[ids.get_indexer(keys)][:,:,genes.get_indexer(g)].astype(float).mean(2)
        for j,key0 in enumerate(keys):
            rec.append(dict(parent_key=key0,programme=programme,aligned=aligned[j],source_low=sc[j,0],source_high=sc[j,2],
                            target_low=transfer[j,0],target_high=transfer[j,2],source_dose=tx[j,2],target_dose=ty[j,2]))
        for subset,keep in [('common',np.ones(len(keys),bool)),('aligned',aligned)]:
            t=seen.loc[keep]
            w=Bootstrap([t],seed=582402)(t)
            for ex in ['high_minus_low','high']:
                z=sc[keep,2]-(sc[keep,0] if ex=='high_minus_low' else 0)
                zz=transfer[keep,2]-(transfer[keep,0] if ex=='high_minus_low' else 0)
                # Weighted Spearman correlations with ranks recomputed for each bootstrap.
                def midrank(u):
                    order=np.argsort(u)
                    start=np.r_[0,np.flatnonzero(np.diff(u[order]))+1]
                    total=np.add.reduceat(w[:,order],start,axis=1,dtype=np.int64)
                    r=total.cumsum(axis=1)-.5*total
                    r=r[:,np.searchsorted(u[order][start],u)]
                    return r-(w*r).sum(1,keepdims=True)/w.sum(1,keepdims=True)
                r,s=midrank(z),midrank(zz)
                rho=(w*r*s).sum(1)/np.sqrt((w*r*r).sum(1)*(w*s*s).sum(1))
                assert abs(rho[0]-np.corrcoef(rankdata(z),rankdata(zz))[0,1])<1e-10
                rows.append(dict(subset=subset,n=len(z),groups=t.split_group.nunique(),programme=programme,genes=','.join(g),comparison=ex,
                                 median_source=np.median(z),median_target=np.median(zz),**ci(rho,'spearman')))
    data.write('study_repeatability',rows)
    data.write('study_repeatability_values',rec)
    keys=ext.index
    v=effects[ids.get_indexer(keys)].astype(float)
    y=data.panel.set_index('parent_key').loc[keys,'AhR']
    full=pd.DataFrame(dict(parent_key=keys,active=y.to_numpy()))
    for prog in ('CYP1A1','AhR'):
        u=v[:,:,genes.get_indexer(p[prog])].mean(2)
        full[prog+'_increase']=u[:,2]-u[:,0]
    sub=full.dropna()
    assert (len(sub),sub.active.sum())==(72,5)
    data.write('external_ahr_descriptive',sub)
    print(pd.DataFrame(rows).query("comparison=='high_minus_low'")[['subset','n','programme','spearman','spearman_lo','spearman_hi']].round(3).to_string(index=False))
    print('External AhR descriptive only',sub.groupby('active').CYP1A1_increase.agg(['count','median','min','max']).to_dict())

def run():
    global a,data,root,d,b,r,comb,chem,f,ext,external_fp,external_desc,train,test,origin
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--counts',type=Path)
    p.add_argument('-j',type=int,default=4)
    a=p.parse_args()
    data=Data(a)
    root=data.root
    d=data.out/'transfer'
    os.environ.update(MS=str(root/'study'),PR=str(root/'upstream'),DD=str(root/'design'))
    sys.path.insert(0,str(root/'src'))
    import base as b
    import readout as r
    import combine as comb
    import qclassical as chem
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator,Descriptors
    from assemble import COLS
    r.outpath=lambda spl,key:d/'calibration'/key/(spl.key+'.npz')
    comb.outpath=r.outpath
    f=b.f
    ext=pd.read_table(root/'validation/transfer/eligibility.tsv',index_col=0)
    origin=np.flatnonzero(b.cohort_mask('HepaRG'))
    fx=f.loc[ext.pos]
    assert len(ext)==93 and np.array_equal(fx.parent_key,ext.index)
    cf=read(root/'profiles/external/flags.tsv')
    u=f.loc[b.cohort_mask('HepaRG')|b.cohort_mask('MCF7')]
    eligible=f.loc[f.parent_key.isin(cf.loc[cf.unique_scaffold,'parent_key'])&~f.split_group.isin(u.split_group)]
    assert set(eligible.parent_key)==set(ext.index)
    assert not ext.external_scaffold.isin(u.scaffold_key).any()
    assert ext.groupby('external_scaffold').cluster.nunique().max()==1 and ext.groupby('split_group').cluster.nunique().max()==1
    outcomes=fx.loc[:,list(MAIN+EXTRA)].copy().set_axis(ext.index)
    summary=outcomes.agg(['count','sum']).T.astype(int).rename(columns={'count':'n','sum':'positive'})
    summary['negative']=summary.n-summary.positive
    summary['included']=summary[['positive','negative']].min(1)>=10
    summary=summary.rename_axis('endpoint').reset_index()
    data.write('external_support_extended',summary)
    valid=summary.loc[summary.included,'endpoint'].tolist()
    assert valid==['ARE','MMP','p53']
    f.loc[ext.pos,list(MAIN+EXTRA)]=np.nan
    assert f.loc[ext.pos,list(MAIN+EXTRA)].isna().all().all()
    mol=[Chem.MolFromSmiles(s) for s in ext.external_smiles]
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    external_fp=np.stack([fp.GetFingerprintAsNumPy(m) for m in mol]).astype('f4')
    external_desc=np.array([[getattr(Descriptors,k)(m) for k in COLS] for m in mol])
    assert np.isfinite(external_desc).all()
    train,test=scoresets()
    with mp.get_context('fork').Pool(a.j,maxtasksperchild=3) as pool:
        res=list(pool.imap_unordered(score,list(itertools.product(valid,range(1,6)))))
    data.write('external_source_fits',pd.DataFrame([rec for _,_,rec in res]).sort_values(['endpoint','fold']))
    scores=[]
    for e in valid:
        v=[m for (k,j),m,_ in sorted(res,key=lambda v:v[0]) if k==e]
        assert len(v)==5
        d0=sum(v)/5
        d0['outer_fold']=1
        d0['split_group']=ext.cluster
        d0['exact']=ext.exact
        d0['endpoint']=e
        d0['y']=outcomes[e]
        d0=d0.dropna()
        d0['y']=d0.y.astype(int)
        if e!='p53':
            prev=pd.read_table(root/f'validation/transfer/{e}.tsv',index_col=0,float_precision='round_trip')
            common=sorted((set(d0)&set(prev))-{'split_group'})
            assert np.array_equal(prev.index,d0.index) and np.array_equal(prev.split_group,d0.split_group)
            err=abs(d0[common]-prev[common]).max().max()
            assert err<1e-10,(e,err)
            print('External replay',e,len(prev),'max_abs',err)
        scores.append(d0.rename_axis('parent_key').reset_index())
    suf='_wide' if a.counts else ''
    data.write('independent_scores'+suf,pd.concat(scores))
    effects=[]
    for group in ('all','exact'):
        s=[v if group=='all' else v[v.exact] for v in scores]
        bs=Bootstrap(s,seed=770145)
        for t in s:
            e=t.endpoint.iloc[0]
            ms=['HV','HM']+(['HW'] if a.counts else [])
            contrasts=[(ref+'+'+m,ref) for ref in ['Q','QS'] for m in ms]+[('Q+HM','Q+HV'),('QS+HM','QS+HV'),('QS','Q'),('HM','HV')]
            u=stats(t,sorted(set(itertools.chain.from_iterable(contrasts))),bs(t))
            meta=dict(endpoint=e,subset=group,**summ(t))
            if min(t.y.sum(),len(t)-t.y.sum())<10:
                for k in u:u[k][1:]=np.nan
            save_metrics(effects,u,contrasts,meta)
    f0=pd.DataFrame(effects)
    data.write('independent_effects'+suf,f0)
    print(f0.query("subset=='all' and metric=='AUROC' and reference in ['Q','QS']")[['endpoint','arm','reference','n','positive','baseline','score','change','change_lo','change_hi']].round(4).to_string(index=False))
    independent_markers()
if __name__=='__main__':run()
