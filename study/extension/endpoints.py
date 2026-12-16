"""Post hoc assessment of the dependence of RNA gains on assay choice."""
import itertools
import multiprocessing as mp
import numpy as np
import pandas as pd
import label_budget as lb
from neighbours import make_pairs,bootstrap_pairs
from metrics import Bootstrap,CELLS,Data,MAIN,ci,parse,read

designs=['paired','expanded','full']
methods=['','+V','+M','+W']
comparisons=[('+M',''),('+V',''),('+W',''),('+M','+V')]
stress=('ARE','MMP')
keep={'All':MAIN,'ARE and MMP':stress,'Other four':[e for e in MAIN if e not in stress]}
keep.update({'Omit '+e:[x for x in MAIN if x!=e] for e in MAIN})
keep.update({e:[e] for e in MAIN})

def one(key):
    _,hits,scores,tests=lb.one(key)
    original=lb.data.scores(*key).reset_index(drop=True)
    wider=lb.data.restore_wide(lb.data.scores(*key,source='broad'),*key).reset_index(drop=True)
    pairs={}
    for design,source,ref in zip(designs,[original,wider,wider],['QS','QS','QS_all']):
        i,j=make_pairs(source,ref,'adjacent0')
        raw=source[[ref,'QS+V','QS+M','QS+W']].to_numpy()
        diff=raw[i]-raw[j]
        pairs[design]=len(i)
        u=bootstrap_pairs(lb.score_weights(source),i,j,(diff>0)+.5*(diff==0))
        np.testing.assert_allclose(u[0],np.mean((diff>0)+.5*(diff==0),axis=0))
        for k,m in enumerate(methods):
            col=design+m
            scores[col]=np.column_stack([scores[col],u[:,k]])
    return key,hits,scores,tests,pairs

def effects(results):
    info=[]
    saved=read(lb.data.stats/'label_budget.tsv')
    for design in designs:
        a=read(lb.data.stats/('pair_means_'+('primary' if design=='paired' else 'broad')+'.tsv'))
        prev=a[(a.reference=='QS')&(a.rule=='adjacent0')].set_index('arm')
        for extra,ref in comparisons:
            name,baseline=design+extra,design+ref
            each={p:[k for k in results if k[0][1] in eps] for p,eps in keep.items()}
            calc={p:{col:np.mean([k[2][col] for k in subset],axis=0) for col in [name,baseline]} for p,subset in each.items()}
            for ix,metric in enumerate(['AUROC','AP','Per 100 tests','Adjacent']):
                for population,subset in each.items():
                    pair=calc[population]
                    post=pair[name][:,ix]
                    base=pair[baseline][:,ix]
                    values=dict(design=design,subset=population,arm='QS'+extra,reference='QS'+ref,metric=metric,
                        tasks=len(subset),pairs=sum(k[4][design] for k in subset),tests=sum(k[3] for k in subset),
                        hits=sum(k[1][name] for k in subset),initial=sum(k[1][baseline] for k in subset),
                        **ci(post,'score'),**ci(base,'baseline'),**ci(post-base,'change'))
                    if population=='All' and ix<3:
                        row=saved[(saved.context=='all')&(saved.arm==name)&(saved.reference==baseline)&(saved.metric==metric)]
                        if len(row):
                            assert len(row)==1
                            for col in ['score','baseline','change','change_lo','change_hi','hits','initial','tests']:
                                np.testing.assert_allclose(values[col],row[col].item(),rtol=0,atol=1e-10)
                    if population=='All' and ix==3 and design!='full' and extra=='+M' and ref=='+V':
                        obs=prev.loc['QS+M']
                        assert values['pairs']==obs.pairs
                        for suf in ('','_lo','_hi'):
                            for k,j in [('score','fraction'),('change','difference')]:
                                np.testing.assert_allclose(values[k+suf],obs[j+suf],rtol=0,atol=1e-10)
                    info.append(values)
                x,y=[(calc[set_name][name]-calc[set_name][baseline])[:,ix] for set_name in ['ARE and MMP','Other four']]
                info.append(dict(design=design,subset='Stress minus other',arm='QS'+extra,reference='QS'+ref,
                    metric=metric,tasks=12,**ci(x,'score'),**ci(y,'baseline'),**ci(x-y,'change')))
    df=pd.DataFrame(info)
    lb.data.write('endpoint_sensitivity',df)
    print(df.query('design=="full" and arm=="QS+M" and subset in ["All","ARE and MMP","Other four","Stress minus other"]')[
        ['subset','reference','metric','score','baseline','change','change_lo','change_hi','pairs','hits','initial']].round(5).to_string(index=False))

def count_changes():
    groups=[]
    counts=[]
    labels=lb.data.panel.set_index('parent_key')
    for family,ds,ref in zip(designs,['primary','broad','broad'],['QS','QS','QS_all']):
        df=read(lb.data.stats/('decisions_'+ds+'.tsv'))
        df=df[(df.reference==ref)&df.y.eq(1)].copy()
        df['design']=family
        df['action']=np.where(df.take_baseline,np.where(df.take_measured,'kept','exit'),np.where(df.take_measured,'entry','neither'))
        x=df[df.action.isin(['entry','exit'])].copy()
        x['other_stress_assay']='outside pair'
        for first,second in [stress,stress[::-1]]:
            pick=x.endpoint==first
            x.loc[pick,'other_stress_assay']=x.loc[pick,'parent_key'].map(labels[second]).map({1:'active',0:'inactive'}).fillna('unknown')
        groups.append(x[['design','context','endpoint','parent_key','outer_fold','action','other_stress_assay']])
        for tag,subset in keep.items():
            v=x[x.endpoint.isin(subset)]
            d=df[df.endpoint.isin(subset)]
            a=d[d.take_baseline]
            b=d[d.take_measured]
            assert len(b)-len(a)==sum(v.action.eq('entry'))-sum(v.action.eq('exit'))
            summary=dict(design=family,subset=tag,initial=len(a),final=len(b),gained=int(sum(v.action=='entry')),
                lost=int(sum(v.action=='exit')),net=len(b)-len(a),initial_unique=a.parent_key.nunique(),
                final_unique=b.parent_key.nunique(),initial_parent_assay=len(a[['parent_key','endpoint']].drop_duplicates()),
                final_parent_assay=len(b[['parent_key','endpoint']].drop_duplicates()))
            if tag=='ARE and MMP':
                for k in ('active','inactive','unknown'):
                    for state in ['entry','exit']:
                        summary[k+'_'+state]=sum((v.other_stress_assay==k)&(v.action==state))
            counts.append(summary)
    lb.data.write('active_changes',pd.concat(groups))
    rows=pd.DataFrame(counts)
    lb.data.write('active_summary',rows)
    print(rows.query('subset in ["All","ARE and MMP","Other four"]').to_string(index=False))

def run():
    cfg=parse(__doc__)
    lb.data=Data(cfg)
    keys=list(itertools.product(CELLS,MAIN))
    panel=[lb.data.scores(*k) for k in keys]
    lb.score_weights=Bootstrap(panel,seed=20261218)
    lb.yield_weights=Bootstrap(panel,seed=20261221)
    bootstrap_pairs(np.ones((1,2),dtype=np.int16),np.array([0]),np.array([1]),np.ones((1,4)))
    with mp.get_context('fork').Pool(cfg.j) as workers:res=workers.map(one,keys)
    effects(res)
    count_changes()

if __name__=='__main__':run()

