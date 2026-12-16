"""Position, normalization and series controls for the within-parent CYP1A1 result.
Use only vehicle wells on OTHER plate groups to estimate additive spatial offsets.
"""
from metrics import *
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

def wells(c):
    pg=read(data.root/f'study/analysis/rna/{c}_files.tsv')
    raw=counts/'study/cache_rna'
    q=read(raw/c/'libraries.tsv').set_index('sample_id')
    record=[]
    for row in pg.itertuples():
        path=raw/'_stage'/c/f'v1-{row.pg_id:02}-{row.md5}.npz'
        with np.load(path) as z:
            pos=z['symbols'].tolist().index('CYP1A1')
            h=pd.DataFrame(dict(count=z['counts'][pos],library=z['total']),index=z['sample_id'])
            assert q.loc[h.index,'pg_id'].eq(row.pg_id).all()
            record.append(h)
    val=pd.concat(record)
    assert len(val)==len(q) and val.index.is_unique
    q=q.join(val)
    assert q['count'].notna().all() and (q.library==q.total_counts).all()
    q=q[q.qc & (q.vehicle|q.used)].copy().reset_index()
    assert (q.size_factor>0).all() and (q.library>0).all()
    q['log']=np.log2(q['count']/q.size_factor+.5)
    q['cpm']=np.log2(1.e6*q['count']/q.library+.5)
    for score in ['log','cpm']:
        base=q[q.vehicle].groupby('plate_id')[score].mean()
        q[score+'_veh']=q.plate_id.map(base)
        q[score+'_diff']=q[score]-q[score+'_veh']
    assert q.log_diff.notna().all()
    q[['wellrow','wellcol']]=q.sample_id.str.extract(r'_([A-P])(\d{2})$')
    assert q.wellrow.notna().all() and q.wellcol.notna().all()
    q['edge']=q.wellrow.isin(['A','P'])|q.wellcol.isin(['01','24'])
    # Remove the plate mean for each coefficient learned from vehicles. Ridge shrinks sparse locations.
    D=pd.get_dummies(q[['wellrow','wellcol']],dtype=float)
    cen=D-D[q.vehicle].groupby(q.plate_id).transform('mean').reindex(D.index)
    pos=[]
    for g in sorted(q.pg_id.unique()):
        learn=q.vehicle&q.pg_id.ne(g)
        test=q.pg_id.eq(g)
        assert not np.intersect1d(q.plate_id[learn],q.plate_id[test]).size
        model=Ridge(alpha=1,fit_intercept=False).fit(cen.loc[learn],q.log_diff.loc[learn])
        q.loc[test,'offset']=model.predict(D.loc[test])
        q.loc[test,'supported']=q.wellrow[test].isin(q.wellrow[learn])&q.wellcol[test].isin(q.wellcol[learn])
        pos.append(dict(context=c,pg_id=g,vehicle_training=int(learn.sum()),plates_training=q.plate_id.loc[learn].nunique(),
                        row_support=q.wellrow[learn].nunique(),column_support=q.wellcol[learn].nunique(),**dict(zip(D.columns,model.coef_))))
    q['adjusted']=q['log']-q['offset']
    q['adjusted_diff']=q.adjusted-q.plate_id.map(q[q.vehicle].groupby('plate_id').adjusted.mean())
    q['supported']=q.supported.astype(bool)
    return q,pd.DataFrame(pos)

def assemble(c):
    q,coef=wells(c)
    raw=counts/'study/cache_rna'
    v=read(raw/c/'profiles.tsv')
    sets=use[(use.context==c)&use.complete].copy()
    stocks=design[design.context.eq(c)][['parent_key','stock','group']].drop_duplicates().rename(columns={'stock':'epa_sample_id','group':'pg_id'})
    assert stocks.parent_key.is_unique and set(sets.parent_key)<=set(stocks.parent_key)
    t=v.merge(stocks,how='inner',on=['parent_key','epa_sample_id','pg_id'],validate='many_to_one')
    t=t.merge(sets[['parent_key','common','split_group','y']],on='parent_key',validate='many_to_one')
    assert not t.duplicated(['parent_key','dose_level']).any()
    t['sample_id']=t.sample_ids.str.split(';')
    t=t.explode('sample_id').merge(q,on=['pg_id','sample_id'],validate='one_to_one')
    assert not t.vehicle.any() and t.used.all()
    check=read(data.root/'validation/ahr_plate_wells.tsv.gz')
    check=check[check.context==c]
    m=t[t.dose_level.isin([4,6,8])].merge(check,on=['parent_key','sample_id','plate_id'],validate='one_to_one')
    assert len(m)==len(check)==len(sets)*9
    assert np.max(abs(m.CYP1A1-m.log))<1e-10 and np.max(abs(m.CYP1A1_veh-m.log_veh))<1e-10
    d=t[t.dose_level.isin([4,8])].copy()
    assert d.groupby(['parent_key','plate_id']).dose_level.nunique().eq(2).all()
    assert d.groupby('plate_id').log_veh.nunique().eq(1).all()
    shared=d[d.common].copy()
    p=shared[shared.dose_level.eq(4)]
    r=shared[shared.dose_level.eq(8)]
    def arrange(X,col):return X.pivot(index='parent_key',columns='plate_id',values=col)
    any_third=lambda x:(x>0).sum(1)
    inc=arrange(r,'log_diff')-arrange(p,'log_diff')
    untreated=arrange(r,'log')-arrange(p,'log')
    assert np.nanmax(np.abs(inc-untreated))<1e-12 and (inc.count(1)==3).all()
    z=sets[sets.common].set_index('parent_key').sort_index()
    assert set(z.index)==set(inc.index)
    assert np.max(abs(z.increase-inc.mean(1)))<1e-5
    z['original']=inc.mean(1)
    z['any_increase']=(z.original>0).astype(int)
    z['positive_plates']=any_third(inc)
    for col in ['adjusted_diff','cpm_diff','offset','edge']:
        z[col]=(arrange(r,col).astype(float)-arrange(p,col).astype(float)).mean(1)
    z['supported']=shared.groupby('parent_key').supported.all()
    z['interior']=~shared.groupby('parent_key').edge.any()
    z['noedge_mean']=inc.where((arrange(r,'edge')==False)&(arrange(p,'edge')==False)).mean(1)
    z['ngood']=inc.where((arrange(r,'edge')==False)&(arrange(p,'edge')==False)).count(1)
    valid=t[t.common].groupby('parent_key').sample_id.nunique().eq(24)
    series=t[t.common&t.parent_key.isin(valid.index[valid])].copy()
    assert series.groupby(['parent_key','dose_level']).plate_id.nunique().eq(3).all()
    avg=series.groupby(['parent_key','dose_level']).agg(y=('y','first'),dose=('dose_uM','first'),value=('log_diff','mean'),adjusted=('adjusted_diff','mean')).reset_index()
    avg['context']=c
    all8=avg.pivot(index='parent_key',columns='dose_level',values='value')
    assert all8.notna().all().all() and len(all8.columns)==8
    z['strictly_increasing']=pd.Series((np.diff(all8,axis=1)>0).all(1).astype(int),index=all8.index)
    z['levels_increasing']=pd.Series((np.diff(all8,axis=1)>0).sum(1),index=all8.index)
    rows=[]
    for tag,col,mask in [('Any rise','any_increase',z.index.isin(z.index)),('Primary','original',z.original.notna()),
                         ('Adjusted','adjusted_diff',z.original.notna()),('Adjusted supported','adjusted_diff',z.supported),
                         ('Library scaled','cpm_diff',z.original.notna()),('Non-edge pairs','noedge_mean',z.ngood.ge(1)),
                         ('All interior','original',z.interior),('Complete eight','original',z.levels_increasing.notna())]:
        x=z[mask].copy()
        if x.y.sum()<10 or (1-x.y).sum()<10: continue
        w=Bootstrap([x],seed=720311)(x)
        y=stats(x,list(set(['original',col])),w)
        gain=y[col][:,0]-y['original'][:,0]
        m=x[col]
        rows.append(dict(context=c,analysis=tag,**summ(x),pos_rise=int(((m>0)&x.y.eq(1)).sum()),neg_rise=int(((m>0)&x.y.eq(0)).sum()),
                    median_pos=m[x.y==1].median(),median_neg=m[x.y==0].median(),
                    **ci(y[col][:,0],'auc'),**ci(gain,'versus_primary')))
    parts=['context','parent_key','sample_id','pg_id','plate_id','dose_level','dose_uM','wellrow','wellcol','edge','count','library','size_factor','log','log_veh','log_diff','cpm_diff','offset','adjusted_diff','supported']
    t['context']=c
    return z.reset_index(),avg,pd.DataFrame(rows),t[parts],coef
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['archive','out','counts']:p.add_argument('--'+k,type=Path,required=True)
    cfg=p.parse_args()
    data=Data(cfg)
    counts=cfg.counts
    use=read(data.stats/'ahr_cases.tsv')
    design=read(data.stats/'culture_design.tsv')
    results=list(zip(*(assemble(c) for c in CELLS)))
    for name,t in zip(['ahr_location_cases','ahr_location_series','ahr_location_effects','ahr_location_wells','ahr_location_coefficients'],results):
        v=pd.concat(t)
        data.write(name,v)
        if name=='ahr_location_effects':print(v[['context','analysis','n','positive','pos_rise','neg_rise','auc','versus_primary']].round(5).to_string(index=False))

