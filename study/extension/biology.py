"""Post hoc assay specificity and exact plate-pair analyses.
No feature, gene, statistic, or cutoff is optimized on the two single-positive groups.
"""
from metrics import *
from scipy.special import logit

def panels():
    m=read(data.root/'validation/marker_measurements.tsv.gz')
    genes=read(data.root/'validation/marker_genes.tsv')
    for k,x in genes.groupby('programme',sort=False):
        m[k+'_mean']=m[x.gene].mean(axis=1)
    assert len(m)==(1159+1621)*3 and not m.duplicated(['context','level','parent_key']).any()
    return m

def matched(c,e):
    d=data.scores(c,e,cohort='both',extra_cols={'QS+Magnitude':'QS+*Magnitude','QS+Magnitude+M':'QS+*Magnitude+*M'})
    x=marker_scores[(marker_scores.context==c)&(marker_scores.endpoint==e)].set_index('parent_key').loc[d.parent_key]
    assert np.array_equal(x.outer,d.outer_fold) and np.max(np.abs(d.QS.to_numpy()-x.QS.to_numpy()))<1e-8
    prog={'LDH':'Magnitude','Ames':'p53','ARE':'NRF2','MMP':'ISR','AhR':'AhR','ERa':'ER'}[e]
    d['QS+named']=x[prog].to_numpy()
    d['QS+other_magnitude']=x.Magnitude.to_numpy()
    return d

def setting_comparison():
    rows=[]
    for e in MAIN:
        h,f=[shared[c,e] for c in CELLS]
        assert h.index.equals(f.index) and np.array_equal(h.y,f.y)
        assert np.allclose(h.QS,f.QS)
        w=Bootstrap([h],seed=3617)(h)
        for fw in [False,True]:
            arms=['QS','QS+V','QS+M','QS+W','QS+Magnitude','QS+Magnitude+M','QS+named','QS+other_magnitude']
            v={c:stats(shared[c,e],arms,w,fw) for c in CELLS}
            for k in arms[1:]:
                for i,name in enumerate(['AUROC','AP'][:1 if fw else 2]):
                    ref=v['HepaRG']['QS'][:,i]
                    m=v['MCF7'][k][:,i]
                    u=v['HepaRG'][k][:,i]
                    rows.append(dict(endpoint=e,metric=name,scope='within fold' if fw else 'pooled',arm=k,**summ(h),
                        **ci(ref,'baseline'),**ci(u,'H'),**ci(m,'F'),**ci(u-ref,'H_gain'),**ci(m-ref,'F_gain'),**ci(m-u,'F_minus_H')))
    res=pd.DataFrame(rows)
    data.write('paired_settings',res)
    print(res.query("arm in ['QS+M','QS+W','QS+named'] and metric=='AUROC' and scope=='pooled'")[['endpoint','arm','n','positive','H_gain','F_gain','F_minus_H','F_minus_H_lo','F_minus_H_hi']].round(4).to_string(index=False))

def plate_pairs():
    frames={}
    for c in CELLS:
        raw=read(data.root/f'study/cache_rna/{c}/profiles.tsv')
        q=read(data.root/f'study/cache_inputs/matched_{c}.tsv')
        cols=['parent_key','cell','epa_sample_id','dose_level','dose_uM','exposure_h']
        q=q[cols].merge(raw,on=cols,how='left',validate='one_to_one')
        ix=data.strict(c)
        q=q.loc[q.parent_key.isin(data.index[ix])&q.dose_level.eq(8)].set_index('parent_key')
        assert q.index.is_unique and len(q)==len(ix)
        for e in MAIN:
            d=data.scores(c,e)
            d=d.loc[d.index.intersection(ix)].copy()
            d['outer_original']=d.outer_fold
            pt=['|'.join(sorted(x.split(';'))) for x in q.loc[d.parent_key,'plate_ids']]
            d['plates']=pt
            frames[c,e]=d
    bs=Bootstrap(frames.values(),seed=131107)
    pairs=[(m+'+'+v,m) for m in ['Q','QS'] for v in ['V','M','W']]+[('QS+M','QS+V')]
    out,macro=[],[]
    for rule in ['fold','fold and plates']:
        cache=[]
        for (c,e),df in frames.items():
            d=df.copy()
            if rule=='fold and plates':
                d['outer_fold']=pd.factorize(d.plates+'_'+d.outer_fold.astype(str))[0]
            y=d.y.to_numpy()
            key=d.outer_fold.to_numpy()
            i,j=np.where((y[:,None]>y[None,:])&(key[:,None]==key[None,:]))
            vals=stats(d,sorted(set(itertools.chain.from_iterable(pairs))),bs(d),True)
            cache.append((vals,len(i)))
            meta=dict(context=c,endpoint=e,n=len(d),positive=int(y.sum()),groups=d.split_group.nunique(),
                      plate_sets=d.plates.nunique(),pairs=len(i),paired_active=len(np.unique(i)),paired_inactive=len(np.unique(j)),matched_on=rule)
            save_metrics(out,vals,pairs,meta,True)
        save_metrics(macro,equal([q[0] for q in cache]),pairs,dict(tasks=len(cache),matched_on=rule,pairs=sum(n for v,n in cache)),True)
    data.write('plate_matched',out)
    data.write('plate_means',macro)
    print(pd.DataFrame(macro)[['matched_on','arm','reference','pairs','baseline','change','change_lo','change_hi','change_B']].round(4).to_string(index=False))

def stress():
    both=data.eligible.both.eq(1)
    idx=np.flatnonzero(both & data.panel.ARE.notna() & data.panel.MMP.notna())
    d=data.panel.loc[idx,['parent_key','outer_fold','split_group','ARE','MMP']].copy()
    d['status']=d.ARE.astype(int)*2+d.MMP.astype(int)
    assert np.array_equal(np.bincount(d.status),[438,45,38,61])
    bs=Bootstrap([d],seed=259302)
    arms=['QS','QS+V','QS+M','QS+W','V','M','W','QS+Magnitude','QS+named']
    perf=[]
    detail=[]
    signal=[]
    distribution=[]
    for c in CELLS:
        df=d.copy()
        a,b=shared[c,'ARE'].loc[idx],shared[c,'MMP'].loc[idx]
        assert np.array_equal(a.outer_fold,b.outer_fold)
        for e,t in [('ARE',a),('MMP',b)]:
            assert np.array_equal(t.y,df[e])
            for arm in arms:
                df[e+'_'+arm]=t[arm].to_numpy()
        for k in arms:
            # Relative ranks computed for all 582 parents, before examining single positives.
            # Both ranks have the same denominator. Subtract midranks before
            # dividing so that tied differences receive identical scores.
            ra = a.groupby('outer_fold')[k]
            rb = b.groupby('outer_fold')[k]
            df['rank_'+k] = (ra.rank('average') - rb.rank('average')) / ra.transform('size')
            df['odds_'+k]=logit(np.clip(a[k],1e-7,1-1e-7))-logit(np.clip(b[k],1e-7,1-1e-7))
        for l in (4,6,8):
            m=markers.loc[(markers.context==c)&(markers.level==l)].set_index('parent_key').loc[df.parent_key]
            for src in ['ISR_mean','NRF2_mean','abs_other']:
                df[src+'_'+str(l)]=m[src].to_numpy()
                for status in range(4):
                    t=df.loc[df.status.eq(status)]
                    wt=bs(t)
                    ys=t[src+'_'+str(l)].to_numpy()
                    mu=(wt@ys)/wt.sum(1)
                    distribution.append(dict(context=c,level=l,source=src,status=status,n=len(ys),groups=t.split_group.nunique(),**ci(mu,'mean')))
        df['context']=c
        detail.append(df)
        sets={'ARE_all':([0,1,2,3],[2,3],'ARE'),'MMP_all':([0,1,2,3],[1,3],'MMP'),
              'ARE_without_dual':([0,1,2],[2],'ARE'),'MMP_without_dual':([0,1,2],[1],'MMP'),
              'ARE_only_vs_neither':([2,0],[2],'ARE'),'MMP_only_vs_neither':([1,0],[1],'MMP'),
              'ARE_dual_vs_neither':([3,0],[3],'ARE'),'MMP_dual_vs_neither':([3,0],[3],'MMP'),
              'ARE_only_vs_MMP_only':([2,1],[2],'ARE'),'MMP_only_vs_ARE_only':([2,1],[1],'MMP'),
              'difference_in_ranks':([2,1],[2],'rank'),'difference_in_log_odds':([2,1],[2],'odds')}
        for name,(keep,pos,field) in sets.items():
            t=df.loc[df.status.isin(keep)].copy()
            t['y']=t.status.isin(pos).astype(int)
            cols=[field+'_'+k for k in arms]
            w=bs(t)
            for fw in [False,True]:
                v=stats(t,cols,w,fw)
                z={k:v[field+'_'+k] for k in arms}
                summary=dict(context=c,analysis=name,**summ(t))
                pairs=[(k,'QS') for k in arms if k!='QS']+[('QS+M','QS+V'),('QS+W','QS+M'),('M','V')]
                save_metrics(perf,z,pairs,summary,fw)
            if name=='difference_in_ranks':
                cols=[src+'_'+str(l) for l in (4,6,8) for src in ['ISR_mean','NRF2_mean','abs_other']]
                for fw in [False,True]:
                    v=stats(t,cols,w,fw)
                    for k in cols:
                        signal.append(dict(context=c,score=k,positive_class='ARE only',negative_class='MMP only',scope='within fold' if fw else 'pooled',**summ(t),**ci(v[k][:,0],'auroc')))
    t=pd.DataFrame(perf)
    data.write('stress_scores',pd.concat(detail))
    data.write('stress_subsets',t)
    data.write('stress_markers',signal)
    data.write('stress_levels',distribution)
    print(t.query("analysis in ['difference_in_ranks','ARE_without_dual','MMP_without_dual','ARE_only_vs_neither','MMP_only_vs_neither'] and reference=='QS' and arm in ['QS+V','QS+M','QS+W'] and metric=='AUROC' and scope=='pooled'")[['context','analysis','n','positive','arm','baseline','score','score_lo','score_hi','change','change_lo','change_hi']].round(4).to_string(index=False))

def ahr():
    t=marker_scores[marker_scores.endpoint.eq('AhR')].copy()
    out,check,all_rows=[],[],[]
    for c in CELLS:
        z=t[t.context.eq(c)].set_index('parent_key')
        idx=data.index.get_indexer(z.index)
        d=data.panel.loc[idx,['parent_key','outer_fold','split_group','AhR']].copy()
        d['y']=d.pop('AhR').astype(int)
        d['QS']=z.QS.to_numpy()
        d['QS+AhR']=z.AhR.to_numpy()
        d['common']=data.eligible.both.loc[idx].eq(1)
        d['new_group']=~d.split_group.isin(data.panel.split_group[data.eligible.both.eq(1)])
        d['complete']=d.index.isin(data.strict(c))
        d['context']=c
        for level,col in [(4,'low'),(6,'middle'),(8,'high')]:
            u=markers[(markers.context==c)&(markers.level==level)].set_index('parent_key').loc[d.parent_key]
            d[col]=u.CYP1A1.to_numpy()
            d['targets_'+col]=u.AhR_mean.to_numpy()
        d['increase']=d.high-d.low
        d['any_increase']=(d.increase>0).astype(int)
        d['target_increase']=d.targets_high-d.targets_low
        all_rows.append(d)
        for name,mask in [('both',d.common),('additional',~d.common),('novel',d.new_group)]:
            for keep in (True,False):
                sub=d.loc[mask & (d.complete if keep else True)].copy()
                w=Bootstrap([sub],seed=720311)(sub)
                arm=['QS','QS+AhR','any_increase','increase','high','target_increase','targets_high']
                for fw in [False,True]:
                    vals=stats(sub,arm,w,fw)
                    pairs=[('QS+AhR','QS'),('increase','any_increase'),('high','any_increase'),('target_increase','increase'),('targets_high','high')]
                    save_metrics(out,vals,pairs,dict(context=c,subset=name,complete=keep,**summ(sub)),fw)
                for active,u in sub.groupby('y'):
                    n=len(u)
                    rising=int(u.any_increase.sum())
                    if keep and name!='novel':
                        ref=data.tab('ahr_dose_pairs.tsv')
                        row=ref.loc[(ref.context==c)&ref.gene.eq('CYP1A1')&ref.active.eq(active)&ref.subset.eq('both' if name=='both' else 'single')].iloc[0]
                        assert (n,rising)==(row.n,row.high_above_low)
                    check.append(dict(context=c,subset=name,complete=keep,active=active,n=n,rising=rising,mean=u.increase.mean(),median=u.increase.median()))
    data.write('ahr_cases',pd.concat(all_rows))
    data.write('ahr_increase',check)
    data.write('ahr_comparison',out)
    print(pd.DataFrame(out).query("context=='HepaRG' and complete==True and scope=='pooled' and metric=='AUROC' and arm in ['QS+AhR','increase']")[['subset','n','positive','arm','baseline','score','score_lo','score_hi','change','change_lo','change_hi']].round(4).to_string(index=False))

def run():
    global data,markers,marker_scores,shared
    cfg=parse(__doc__)
    data=Data(cfg)
    markers=panels()
    marker_scores=read(data.root/'validation/marker_ensemble.tsv.gz')
    shared={(c,e):matched(c,e) for c,e in itertools.product(CELLS,MAIN)}
    setting_comparison()
    stress()
    ahr()
    plate_pairs()
if __name__=='__main__':run()
