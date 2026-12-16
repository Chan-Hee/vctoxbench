"""Independent checks of the article and the supplied panel tables from held-out scores."""
from pathlib import Path
import argparse,hashlib,json,io,zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent
P=ROOT/'panels'
MODELS=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
ID=['setting','assay','outer']
def read(q):
    return pd.read_table(P/q,float_precision='round_trip',low_memory=False,keep_default_na=False,na_values=[''])
def auc(t,k):
    return roc_auc_score(t.y,t[k])
def avg(t,k):
    parts=[auc(v,k) for _,v in t.groupby(ID[:2])]
    assert len(parts)==12
    return np.mean(parts)
def close(a,b,e=1e-10):
    np.testing.assert_allclose(a,b,atol=e,rtol=0)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def sources(zfile):
    with zipfile.ZipFile(zfile) as z:
        assert z.testzip() is None
        get=lambda k:z.read('Source_data/'+k)
        for ln in get('SHA256SUMS').decode().splitlines():
            h,q=ln.split('  ',1)
            assert sha(get(q))==h
        index=pd.read_table(io.BytesIO(get('Index.tsv')))
        inp=pd.read_table(io.BytesIO(get('Inputs.tsv')))
        assert index.figure.nunique()==47 and index.file.is_unique and set(index.file)==set(inp.file)
        for x in inp.itertuples():
            f=(ROOT/x.upstream).resolve()
            assert f.is_relative_to(ROOT) and sha(f.read_bytes())==x.sha256,f
        for x in index.itertuples():
            b=get(x.file)
            assert sha(b)==x.sha256 and len(b.splitlines())-1==x.rows,x.file
        assert len(get('Fig6/a_shortlist.tsv').splitlines())==124
        return dict(figures=47,tables=len(index),rows=int(index.rows.sum()),inputs=len(inp))
def predict():
    z=read('ranking/input/outer.tsv.gz')
    assert len(z)==11097 and z.parent_key.nunique()==1839 and z.split_group.nunique()==1068
    assert z.groupby('split_group').outer.nunique().eq(1).all()
    assert z.groupby(['parent_key','assay']).y.nunique().eq(1).all()
    assert not z.duplicated(ID[:2]+['parent_key']).any()
    v=read('source_data/Fig2/validation.tsv')
    assert len(v)==1920 and not v.duplicated(ID+['inner','method']).any()
    q=v.groupby(ID+['method']).gain.mean().unstack()[MODELS].round(12)
    winners=q.idxmax(axis=1)
    assert len(q)==60 and winners.eq('DIC').sum()==25
    assert z.groupby(ID).selected.nunique().eq(1).all() and z.groupby(ID).selected.first().equals(winners)
    f=read('source_data/Fig2/summary.tsv')
    for m in MODELS:
        i=z.selected.eq(m)
        for k in ['Q','QS','QS_full']:close(z.loc[i,k+'_V8'],z.loc[i,k+'_'+m])
    results={}
    for (base,method,ref),part in f.groupby(['base','method','reference']):
        assert len(part)==1
        a=avg(z,base if ref=='reference' else base+'_'+ref)
        b=avg(z,base+'_'+method)
        close([a,b,b-a],part[['base_auc','combined_auc','delta']].values[0])
        if ref=='reference' and (method in ['V8','M'] or (base=='Q' and method in ('V','V3'))):results[base+'_'+method]=b-a
        if ref=='reference':results[base]=a
    r=read('source_data/Fig2/original_primary.tsv')
    assert (r.delta_auroc_qv_minus_q[r.p_holm<.05]<0).all() and (r.p_holm<.05).sum()==1
    return z,results
def adapt(z):
    c=read('source_data/Fig3/c.tsv')
    assert len(c)==36 and c.delta_rho.gt(0).all() and c.delta_auc.gt(0).sum()==12
    o=read('source_data/Fig3/d.tsv').groupby(['model','objective']).auc.mean()
    assert len(o)==9 and o.lt(0).all()
    d=read('direct/results/held_out.tsv.gz')
    assert len(d)==len(z)
    x=read('direct/results/training.tsv.gz')
    assert x.status.value_counts().to_dict()=={'patience':5760,'refit':1800}
    for k,t in x.groupby(ID+['mode','seed','held']):
        assert t.loc[t.status=='refit','selected'].item()==np.ceil(t[t.status=='patience'].selected.median())
    s=read('model_choice/results/choices.tsv.gz')
    assert len(s)==540 and s.query("size==15 and base=='Q'").selected.isin(['RPR','RDIC','RLDM','TuneDIC','TunePR','TuneLDM','LoRA']).sum()==24
    e=read('direct/results/effects.tsv').query("assay=='macro' and metric=='AUROC'")
    for a in e.itertuples():
        pre='' if a.structural=='single' else a.structural+'_'
        k=pre+a.source
        ref=a.structural if a.reference=='baseline' else pre+a.reference
        close(avg(d,k)-avg(d,ref),a.difference)
    return dict(profile_gains=36,assay_gains=12,assay_selected_15=24,direct=avg(d,'Head'),lora=avg(d,'LabelLoRA'),lora_added=avg(d,'QS_LabelLoRA')-avg(d,'QS'))
def pairs(z):
    adj=[]
    for (setting,assay,outer),t in z.groupby(ID):
        d=t.assign(tie=t.parent_key.map(lambda v:sha(v.encode()))).sort_values(['QS','tie'],ascending=[False,True]).reset_index(drop=True)
        a=d.iloc[0:len(d)//2*2:2].reset_index(drop=True)
        b=d.iloc[1::2].reset_index(drop=True)
        idx=a.y!=b.y
        r=(a.loc[idx,['QS','QS_V8','QS_M']]-b.loc[idx,['QS','QS_V8','QS_M']]).mul(2*a.loc[idx,'y']-1,axis=0)
        adj.append(r.assign(setting=setting,assay=assay,outer=outer))
    v=pd.concat(adj,ignore_index=True)
    assert len(v)==1306 and (v.QS.abs()<=.01).sum()==1053
    qa=v.QS_V8.gt(0);qb=v.QS_M.gt(0)
    assert ((~qa)&qb).sum()==378 and (qa&(~qb)).sum()==220
    r=read('ranking/results/pairs.tsv.gz').query("design=='paired' and context=='all' and rule=='adjacent'").set_index('arm')
    for k,arm in [('QS','structure'),('QS_V8','eight'),('QS_M','measured')]:
        rates=(v[k].gt(0)+.5*v[k].eq(0)).groupby([v.setting,v.assay]).mean()
        close(r.loc[arm,'fraction'],rates.mean())
    u=read('ranking/results/neighbours.tsv.gz').query("rule=='adjacent'")
    assert len(u)==1306 and u.tanimoto.ge(.5).sum()==12
    ex=read('ranking/results/examples.tsv')
    for a in ex.itertuples():
        b=u[(u.setting==a.setting)&(u.assay==a.assay)]
        close(a.tanimoto,b.tanimoto.max())
    return {k:r.loc[k,'fraction'] for k in ('structure','eight','measured')}
def pathways():
    weights=read('biology/results/pathway_weights.tsv')
    close(weights.groupby(['setting','assay','fold']).weight.sum(),1)
    assert weights.pathway.nunique()==62
    q=read('biology/results/pathway_recovery.tsv')
    t=read('biology/results/pathway_effects.tsv').query("reference=='Q' and metric=='AUROC'").merge(q,validate='one_to_one')
    assert len(t)==96
    cor=np.mean([spearmanr(w.salience,w.gain).statistic for _,w in t.groupby(ID[:2])])
    close(cor,0.04365079365079364)
    s=read('biology/results/stress_individual.tsv').query("setting=='MCF7' and dose==100")
    ref=read('biology/results/stress_independent.tsv').query("setting=='MCF7' and dose==100").set_index('source')
    assert s.n.eq(446).all() and s.positive.eq(54).all()
    # Each correlation is computed on the held-out culture, then averaged across rotations.
    # Rebuild both axes from the 446 compounds, independent of the estimator's weighted rank code.
    from scipy.stats import rankdata
    d=read('ranking/input/outer.tsv.gz')
    a=d.query("assay in ['ARE','MMP']").pivot(index=['idx','outer'],columns=['setting','assay'],values='y').dropna()
    assert len(a)==582
    t=a['MCF7'].reset_index()
    with np.load(P/'biology/input/MCF7_cultures.npz') as cul,np.load(P/'biology/input/MCF7.npz') as raw:
        t=t[t.ARE.eq(t.MMP)&t.idx.isin(cul['index'])]
        assert len(t)==446 and t.ARE.sum()==54
        r0=pd.Index(cul['index']).get_indexer(t.idx)
        r1=pd.Index(raw['index']).get_indexer(t.idx)
        assert min(r0.min(),r1.min())>=0
        names=cul['names']
        def effect(data):
            count=0
            ans=np.zeros(len(names))
            for k in t.outer.unique():
                w=data[t.outer.eq(k).to_numpy()]
                y=t.loc[t.outer==k,'ARE'].to_numpy(bool)
                delta=w[y,None,:]-w[~y][None,:,:]
                ans+=np.sign(delta).sum(axis=(0,1))
                count+=delta.shape[0]*delta.shape[1]
            return ans/count
        def rankcorr(x,y):
            result=np.zeros(len(names))
            for k in t.outer.unique():
                use=t.outer.eq(k).to_numpy()
                u=rankdata(x[use],axis=0);v=rankdata(y[use],axis=0)
                u-=u.mean(0);v-=v.mean(0)
                scale=np.sqrt((u*u).sum(0)*(v*v).sum(0))
                result+=use.sum()/len(t)*np.divide((u*v).sum(0),scale,where=scale>0,out=np.zeros_like(scale))
            return result
        validation=read('biology/results/stress_rotations.tsv').query("setting=='MCF7' and dose==100")
        for m,u in s.groupby('source'):
            assert len(u)==62
            u=u.set_index('pathway').loc[names]
            rs=[];es=[];cs=[]
            for i,h in enumerate(['23','13','12'],1):
                pred=cul['X_'+h][r0,2] if m=='M2' else raw['D_'+m][r1,2]
                y0=cul['Ref_'+str(i)][r0,2]
                es.append(effect(pred))
                rs.append(spearmanr(es[-1],effect(y0)).statistic)
                cs.append(rankcorr(pred,y0))
                z=validation[(validation.source==m)&(validation.reference==i)].iloc[0]
                close([rs[-1],cs[-1].mean()],[z.across_pathways,z.within_pathway])
            close(u.source_effect,np.mean(es,axis=0))
            close(u.rho,np.mean(cs,axis=0))
            close(np.mean(rs),ref.loc[m,'across_pathways'])
            close(np.mean(cs),ref.loc[m,'within_pathway'])
    return dict(mean_rho=cor,group_and_rank=ref.loc[['DIC','ExPO','M2'],['across_pathways','within_pathway']].T.to_dict('list'))
def screening(z):
    q=read('ranking/results/decisions.tsv.gz').query("design=='all'").copy()
    assert len(q)==len(z)
    q['tie']=q.parent_key.map(lambda v:sha(v.encode()))
    check=read('ranking/results/screens.tsv.gz').query("design=='all' and context=='all'").set_index('arm')
    arms=['structure','eight','measured']+MODELS
    correct=[]
    for (setting,assay),u in q.groupby(['context','endpoint']):
        n=(len(u)+9)//10
        sizes=u.groupby('outer_fold').size()
        slots=sizes*n//len(u)
        order=(sizes*n%len(u)).sort_values(ascending=False,kind='stable').index
        slots.loc[order[:n-int(slots.sum())]]+=1
        for outer,t in u.groupby('outer_fold'):
            k=int(slots.loc[outer]); assert t.slots.eq(k).all()
            t=t.sort_values(['structure','tie'],ascending=[False,True])
            lock=k//2
            fixed=t.iloc[:lock]
            candidates=t.iloc[lock:lock+k]
            assert t.index[t.candidate].equals(candidates.index)
            for arm in arms:
                top=candidates.sort_values([arm,'tie'],ascending=[False,True]).iloc[:k-lock]
                idx=fixed.index.union(top.index)
                assert set(t.index[t['take_'+arm]])==set(idx)
                if arm=='eight':
                    for v in t.selected.unique(): close(t.loc[t.selected==v,'eight'],t.loc[t.selected==v,v])
            correct.append(k)
    assert sum(correct)==1114
    a=q.take_structure
    counts={}
    for arm in arms:
        b=q['take_'+arm]
        c=check.loc[arm]
        out=[q.y[b].sum(),q.y[b&~a].sum(),q.y[a&~b].sum()]
        assert list(c[['hits','gained','lost']])==out
        counts[arm]=[int(x) for x in out]
    assert counts['eight']==[711,71,77] and counts['measured']==[760,103,60]
    assert counts['structure'][0]==717
    return counts
def classifiers(z):
    val=read('readouts/results/validation.tsv.gz')
    sel=read('readouts/results/selections.tsv')
    assert len(val)==17280 and len(sel)==960
    assert val.groupby(ID+['inner']).size().eq(72).all()
    r=val.groupby(ID+['source','learner'])[['standalone','Q','QS']].mean()
    for row in sel.itertuples():
        u=r.loc[(row.setting,row.assay,row.outer),row.rule]
        t=u.loc[(row.source,row.learner)]
        close(t,row.validation,1.1e-12)
        if row.choice=='joint':close(t,u.drop(index='M',level=0).max(),1.1e-12)
        elif row.choice=='measured':close(t,u.loc['M'].max(),1.1e-12)
    score=read('readouts/results/chosen_scores.tsv.gz')
    assert len(score)==len(z)
    close(avg(score,'Q_Q_fixed_LR'),avg(z,'Q_V8'))
    return {b:avg(score,b+'_'+b+'_joint')-avg(score,b) for b in ['Q','QS']}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources',type=Path)
    a=p.parse_args()
    if not __debug__:raise ValueError('Assertions must be enabled.')
    report={}
    if a.sources:report['sources']=sources(a.sources)
    z,report['discrimination']=predict()
    report['adaptation']=adapt(z)
    report['pairs']=pairs(z)
    report['pathways']=pathways()
    report['yield']=screening(z)
    report['classifiers']=classifiers(z)
    print(json.dumps(report,indent=2))

