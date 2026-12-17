"""Check Results against frozen scores and figure tables (no training or refitting).
Run with the root of the v1.10 VCtoxBench data archive, Python 3 and pandas.
"""
from pathlib import Path
import sys
from statistics import mean
import pandas as pd
import numpy as np
base=Path(sys.argv[1])
def read(rel):return pd.read_csv(base/rel,sep='\t',low_memory=False)
def fig(n,short):return read(f'figures/Fig{n}/{short}.tsv')
def data(file):return read('data/'+file)
def cors(x,y):return x.rank().corr(y.rank())
def auc(g,c):
    v=g[c].rank()
    n=int(g.y.sum())
    return (v[g.y==1].sum()-n*(n+1)*0.5)/(n*(len(g)-n))
def ma(d,c):return mean(auc(g,c) for _,g in d.groupby(['setting','assay']))
s=data('scores.tsv.gz')
assert len(s)==11097 and s.parent_key.nunique()==1839
p=data('primary.tsv')
assert len(p)==12 and ((p.p_holm<.05)&(p.delta_auroc_qv_minus_q>0)).sum()==0
assert round(ma(s,'Q_V')-ma(s,'Q'),3)==.002
vc=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
chg={k:round(ma(s,'Q_'+k)-ma(s,'Q'),3) for k in vc}
assert {k:v for k,v in chg.items() if v>0}=={'PR':.008,'DIC':.008}
ar=s[(s.setting=='HepaRG') & (s.assay=='Ames')]
assert auc(ar,'Q_PR')>auc(ar,'Q')>auc(ar,'Q_DIC')
assert [round(ma(s,c),3) for c in ['Q','Q_V8','Q_M']]==[.720,.716,.751]
assert [round(ma(s,c+'_M')-ma(s,c),3) for c in ('Q','QS','QS_full')]==[.032,.022,.015]
assert sum(auc(g,'Q_M')>auc(g,'Q_V8') for _,g in s.groupby(['setting','assay']))==10
assert {e for e,g in s.groupby('assay') if all(auc(j,'Q_V8')>auc(j,'Q') for _,j in g.groupby('setting'))}=={'ARE','MMP'}
print('Fig. 2 pooled scores and paired changes over 12 tasks',chg)
b=fig(3,'b_correlations')
print('Fig. 3 matched vs shuffled by setting and predictor', {k:round(cors(g.matched,g.shuffled),2) for k,g in b.groupby(['cell','model'])})
c=fig(3,'c_identification').query('cell=="HepaRG" and base=="DIC"').set_index('training')
assert (c.loc[['Frozen','Matched'],'id']*100).round(1).tolist()==[51.0,53.6]
d=fig(3,'d_profiles_and_assays')
assert (len(d),(d.delta_rho>0).sum(),(d.delta_auc>0).sum(),round(cors(d.delta_rho,d.delta_auc),3))==(36,36,12,-.004)
for assay,sign in [('Ames',1),('MMP',-1)]:
    v=d.loc[(d.model=='LDM')&(d.endpoint==assay)]
    assert len(v)==2 and (v.delta_auc*sign>0).all()
e=fig(3,'e_objectives')
v=(e.arm_auc-e.reference_auc).groupby([e.model,e.objective]).mean()
assert len(v)==9 and (v<0).all()
f=data('direct_scores.tsv.gz')
assert [round(ma(f,c),3) for c in ['CG','Head','LabelLoRA']]==[.528,.653,.662]
assert 0 < ma(f,'QS_LabelLoRA')-ma(s,'QS') < .001
print('Fig. 3 assay direction, matched objectives, identification and direct classification checked')
a=fig(4,'a_adjacent')
assert len(a)==1306 and (a.context=='MCF7').sum()==769
assert ((a.delta_structure!=0)&(a.delta_measured!=0)&(a.delta_eight!=0)).all()
ok=a.delta_structure>0
def bytask(x):return x.groupby([a.context,a.endpoint]).mean().mean()
assert round(100*bytask(ok),1)==52.4
for arm,correct,rate,frac in [('eight',52.7,40,50),('measured',64.1,42,64)]:
    picked=a['delta_'+arm]>0
    assert round(100*bytask(picked),1)==correct
    assert round(100*bytask(picked!=ok))==rate
    assert round(100*bytask(picked&~ok)/bytask(picked!=ok))==frac
    print('Fig. 4',arm,'task mean, pooled corrections & new errors',bytask(picked),(picked&~ok).sum(),(ok&~picked).sum())
r=fig(4,'b_d_ranking').query('design=="paired" and arm=="measured" and tasks==12')
q=r[r.rule=='adjacent'].iloc[0]
assert [round(100*q[c],1)for c in ['vs_eight','vs_eight_lo','vs_eight_hi']]==[11.4,6,18.2]
r=r[r.rule!='adjacent']
assert r.pairs.sum()==344916 and (100*r.gain.iloc[[0,-1]]).round(1).tolist()==[9.4,.3]
a8=fig('S8','a_similarity').query('rule=="adjacent"')
assert len(a8)==1306 and sum(a8.tanimoto>=.5)==12
m=fig(5,'a_aggregate').query('cell=="combined"').set_index('source').rho
assert [round(x,3) for x in [m[vc].min(),m[vc].max(),m['M2'],m['M2shared']]]==[-.002,.024,.055,.211]
v=fig(5,'b_paired').query('panel=="common16" and setting=="MCF7" and assay=="macro"').set_index('source')
assert v.loc[['ExPO','M'],'rho'].round(3).tolist()==[.102,.109] and v.loc['ExPO','n']==677
assert v.loc['ExPO',['auroc_gap','auroc_gap_lo','auroc_gap_hi']].astype(float).round(3).tolist()==[.016,.006,.029]
for key,y in [('all',.96),('single',.49)]:
    c=fig(5,'c_'+key)
    assert len(c)==62 and round(cors(c.ARE,c.MMP),2)==y
dv=fig(5,'d_doses').query('context=="MCF7" and level==8 and source=="ISR_mean"').set_index('status')
assert dv['mean'].idxmax()==3 and dv.n.tolist()==[438,45,38,61]
t=fig(5,'e_f_independent').query('setting=="MCF7" and dose==100').set_index('source')
assert (t.n==446).all() and (t.positive==54).all()
assert list(t.loc[['DIC','ExPO'],'across_pathways'].round(2))==[.56,.52]
assert list(t.loc[['DIC','ExPO','M2'],'within_pathway'].round(3))==[.027,.043,.050]
v=fig(5,'e_f_individual').query('setting=="MCF7" and dose==100 and source in ["DIC","ExPO"]')
for a,sign in [('TNFA_SIGNALING_VIA_NFKB',1),('E2F_TARGETS',-1),('G2M_CHECKPOINT',-1)]:
    vv=v[v.pathway==a]
    assert len(vv)==2 and (vv.source_effect*sign>0).all() and (vv.reference_effect*sign>0).all()
print('Fig. 5 pathway rankings, overlap, stress markers, group contrasts checked')
a=data('lists.tsv.gz').query('design=="all"')
assert len(a)==11097
hits={}
for arm in ['structure','eight','measured']+vc:
    selected=a[a['take_'+arm]==True]
    assert len(selected)==1114
    good=selected[selected.y==1]
    hits[arm]=good.groupby(['context','endpoint']).size()
    if arm in ['structure','eight','measured']:
        print('Fig. 6',arm,'hits / distinct',len(good),good.parent_key.nunique())
assert [hits[k].sum() for k in ['structure','eight','measured']]==[717,711,760]
assert max(hits[k].sum() for k in vc)==717
v=hits['measured']-hits['eight']
assert (v>0).sum()==11 and (v==0).sum()==1
w=hits['measured']-hits['structure']
assert w[w.index.get_level_values(1).isin(['MMP','ARE'])].sum()==29
m=a.query('context=="MCF7" and endpoint=="MMP"')
assert m.take_structure.sum()==123 and m.loc[m.take_structure,'y'].sum()==100
for arm,g,l in [('eight',10,13),('measured',16,6)]:
    add=(~m.take_structure)&m['take_'+arm]
    assert add.sum()==17 and m.loc[add,'y'].sum()==g and m.loc[m.take_structure & ~m['take_'+arm],'y'].sum()==l
b=fig(6,'d_capacity').query('design=="all" and policy=="cutoff" and context=="all" and arm=="measured"')
assert len(b)==7 and min(b.vs_eight)>0
ci=[round(100*(v/a.query('take_structure==True').groupby(['context','endpoint']).size()).mean(),1)]+b.loc[b.percent==10,['vs_eight_lo','vs_eight_hi']].values[0].round(1).tolist()
assert ci==[4.1,1.8,5.0]
print('Fig. 6 matched capacity, 11 wins, one tie, seven budgets. Difference and stored CI per 100:',ci)
print('PASS')
