import numpy as np, pandas as pd, os
from pathlib import Path
root=Path(os.environ['NEWD'])
def read(s):return pd.read_table(root/s,float_precision='round_trip',low_memory=False)
arms=['structure','PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG','eight','measured']
df=read('data/lists.tsv.gz').query("design=='all'").copy()
index=['context','endpoint','parent_key']
assert not df.duplicated(index).any() and len(df)==11097
rep=[]
for (cell,endpoint),task in df.groupby(index[:2]):
    assert len(task.outer_fold.unique())==5
    assert task.take_structure.sum()==int(np.ceil(.1*len(task)))
    for fold,g in task.groupby('outer_fold'):
        k=int(g.slots.iloc[0])
        assert g.slots.nunique()==1 and g.take_structure.sum()==k and g.candidate.sum()==k
        p=g.sort_values('rank')
        assert p.structure.is_monotonic_decreasing
        assert (p.take_structure==(p['rank']<=k)).all()
        assert (p.candidate==(p['rank'].between(k//2+1,k//2+k))).all()
        for a in arms:
            pred=p['take_'+a]
            z=p[p.candidate]
            t=z['take_'+a].astype(bool)
            assert (p['rank'].le(k//2)==pred).loc[~p.candidate].all()
            assert t.sum()==k-k//2 and pred.sum()==k
            assert z.loc[t,a].min()>=z.loc[~t,a].max()-1e-13
            if a in ('eight','measured','structure'):
                assert (t==(z['margin_'+a]>0)).all()
    for arm in arms:
        s=task['take_'+arm];q=task.take_structure
        rep.append(dict(context=cell,endpoint=endpoint,arm=arm,tests=s.sum(),hits=task.loc[s,'y'].sum(),changed=(s&~q).sum(),lost=task.loc[q&~s,'y'].sum(),gained=task.loc[~q&s,'y'].sum()))
tab=pd.DataFrame(rep)
tab['net']=tab.gained-tab.lost
vals=tab.columns[3:].tolist()
verify=read('figures/Fig6/b_c_active_calls.tsv').query("design=='all' and arm in @arms")
ix=['context','endpoint','arm']
a=tab.set_index(ix)[vals].sort_index()
b=verify.query("context!='all'").set_index(ix)[vals].sort_index()
pd.testing.assert_frame_equal(a,b,check_dtype=False)
agg=tab.groupby('arm')[vals].sum()
pd.testing.assert_frame_equal(agg,verify.query("context=='all'").set_index('arm')[vals].sort_index(),check_dtype=False)
assert agg.loc['structure','hits']==717 and agg.loc['eight','hits']==711 and agg.loc['measured','hits']==760
assert agg.drop('measured').hits.max()==717
print(agg.to_string())
assert (agg.tests==1114).all()
z=tab.pivot(index=index[:2],columns='arm',values='net')[['eight','measured']]
assert (z.measured>z.eight).sum()==11 and (z.measured==z.eight).sum()==1
assert z.loc[(slice(None),['ARE','MMP']),'measured'].sum()==29
print(z.to_string())
active=df.y==1;q=df.take_structure;v=df.take_eight;m=df.take_measured
assert (v&m).sum()==957 and (m&~v).sum()==(v&~m).sum()==157
assert (v&m&active).sum()==654 and (m&~v&active).sum()==106 and (v&~m&active).sum()==57
assert (v&active).sum()==654+57 and (m&active).sum()==654+106
print('At 10%: 957 shared tests, 654 active. 157 different tests per strategy with 106/157 vs 57/157 active. Percentages',100*106/157,100*57/157)
for t,k in [(q,362),(v,360),(m,385)]:
    assert df.loc[t&active,'parent_key'].nunique()==k
c=df.query("context=='MCF7' and endpoint=='MMP'")
assert len(c)==1230 and c.take_structure.sum()==123 and (c.take_structure&~c.candidate).sum()==61
for arm,x,y,n in [('eight',10,13,97),('measured',16,6,110)]:
    w=a.loc[('MCF7','MMP',arm)]
    assert [w.changed,w.gained,w.lost,w.hits]==[17,x,y,n]
d=read('figures/Fig6/d_capacity.tsv').query("policy=='cutoff' and design=='all'")
x=d.query("context!='all'").copy()
x['rate2']=x.hits*100/x.tests
rates=x.groupby(['percent','arm']).rate2.mean().unstack()
deltas=rates.sub(rates.structure,axis='index')
o=d.query("context=='all'").set_index(['percent','arm'])
for arm in ['eight','measured']:
    assert np.allclose(deltas[arm],o.xs(arm,level=1).sort_index().gain)
assert (deltas.measured>deltas.eight).all() and len(rates)==7
vsm=o.loc[(10,'measured')]
assert np.round([vsm.vs_eight,vsm.vs_eight_lo,vsm.vs_eight_hi],1).tolist()==[4.1,1.8,5.0]
assert o.loc[(2,'measured')].vs_eight_lo<0 and (o.xs('measured',level=1).loc[[5,10,15,20,25,30],'vs_eight_lo']>0).all()
print(deltas[['eight','measured']].to_string())
print('Direct measured vs predicted at 10%',vsm.vs_eight,vsm.vs_eight_lo,vsm.vs_eight_hi)
print('PASS')
cnt={arm:df.loc[df['take_'+arm]&active,'parent_key'].nunique() for arm in arms}
print('Distinct parents',cnt)
assert [cnt[k] for k in arms]==[362,356,364,367,365,366,361,369,366,360,385]
assert all(agg.loc[k,'lost']>=agg.loc[k,'gained']>0 for k in arms[1:9])
print('Confirmed active calls and distinct parents. PASS')
