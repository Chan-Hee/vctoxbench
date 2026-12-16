"""Score frozen inner-fold decisions for every combination rule. No test data are used to pick a source."""
import sys
import numpy as np,pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from inference import Resample,ci,aucs
from evaluate import TAGS,SOURCES,OUT
ID=['setting','assay','outer']
K=ID+['inner','source']
def read(path):return pd.read_csv(path,sep='\t',float_precision='round_trip',keep_default_na=False)
def main():
    if '--compile' in sys.argv:
        files=sorted((R/'runs'/'calibration').glob('*.tsv'))
        assert len(files)==540,len(files)
        raw=pd.concat([read(f) for f in files],ignore_index=True)
        raw.to_csv(OUT/'validation.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    val=read(OUT/'validation.tsv.gz')
    assert len(val)==17280 and not val.duplicated(K+['learner']).any()
    v=read(R.parent/'model_choice/results/validation.tsv.gz').rename(columns={'candidate':'source'})
    for b in ('Q','QS'):
        check=v.query('base==@b and source in @SOURCES').merge(val.query("learner=='LR1'"),on=K,how='inner',validate='one_to_one')
        assert len(check)==1920
        np.testing.assert_allclose(check.gain,check[b],rtol=0,atol=1.e-12)
    # All choices are fixed before outcomes of held-out compounds are opened.
    dec=[]
    for key,t in val.groupby(ID,sort=False):
        score=t.groupby(['source','learner'])[['standalone','Q','QS']].mean()
        m=score.reindex(pd.MultiIndex.from_product([SOURCES,TAGS])).round(12)
        assert m.notna().all().all()
        for b in ('Q','QS'):
            for rule in [b,'standalone']:
                fix=m.loc[pd.IndexSlice[SOURCES[:-1],'LR1'],rule].idxmax()[0]
                for tag,allowed in [('fixed_LR',[(fix,'LR1')]),('joint',list(m.index[:-8])),
                                    ('measured',list(m.index[-8:])),('classifier_only',[(fix,x) for x in TAGS])]:
                    z=m[rule].reindex(pd.MultiIndex.from_tuples(allowed))
                    src,learner=z.idxmax()
                    dec.append(dict(**dict(zip(ID,key)),base=b,rule=rule,choice=tag,source=src,learner=learner,validation=z.max()))
    dec=pd.DataFrame(dec)
    dec.to_csv(OUT/'selections.tsv',index=False,sep='\t')
    assert len(dec)==960
    outer=read(R.parent/'ranking/input/outer.tsv.gz')
    pred=read(OUT/'held_out.tsv.gz')
    bs=Resample(outer.split_group,5000,seed=20261218)
    rows=[]
    output=outer[ID+['idx','y','Q','QS']].copy()
    for (b,rule),pick in dec.groupby(['base','rule']):
        scores=outer[ID+['idx','split_group','y',b]].copy()
        for k,u in pick.groupby('choice'):
            q=pred.merge(u,on=ID+['source'],validate='many_to_one')
            assert len(q)==len(outer)
            q['x']=np.choose(q.learner.map(TAGS.index),[q[b+'_'+tag].to_numpy() for tag in TAGS])
            scores[k]=scores[ID+['idx']].merge(q,on=ID+['idx'],how='left',validate='one_to_one').x
            output[b+'_'+rule+'_'+k]=scores[k]
        if b==rule=='Q':np.testing.assert_allclose(scores.fixed_LR,outer.Q_V8,atol=1.e-7,rtol=0)
        def report(c,e,a):
            for k,s in a.items():
                if k==b:continue
                for j,met in enumerate(['AUROC','AP']):
                    rows.append(dict(setting=c,assay=e,base=b,rule=rule,choice=k,metric=met,baseline=a[b][0,j],
                                    score=s[0,j],**ci(s[:,j]-a[b][:,j],'gain'),**ci(s[:,j]-a['fixed_LR'][:,j],'vs_fixed'),
                                    **ci(a['measured'][:,j]-s[:,j],'measured_minus_score')))
        results=[]
        for (c,e),t in scores.groupby(ID[:2]):
            w=bs(t.split_group)
            a={k:aucs(t.y,t[k],w) for k in [b,'fixed_LR','joint','classifier_only','measured']}
            report(c,e,a);results.append(a)
        report('all','mean',{k:np.mean([u[k] for u in results],axis=0) for k in a})
    output.to_csv(OUT/'chosen_scores.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'chosen_effects.tsv',sep='\t',index=False)
    sel=z.query("setting=='all' and metric=='AUROC'")
    print(sel[['base','rule','choice','baseline','score','gain','gain_lo','gain_hi','vs_fixed','measured_minus_score']].round(5).to_string(index=False))
if __name__=='__main__':main()

