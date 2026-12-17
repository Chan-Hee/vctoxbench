"""Recalculate additional comparisons in Figs. 5 and 6 from archived tables and predictions.
Usage: python verify_5_6.py path/to/VCtoxBench (pandas, numpy). Run results_check.py as well.
"""
from pathlib import Path
import sys,numpy as np,pandas as pd
root=Path(sys.argv[1])
def tab(n): return pd.read_table(root/(n+'.tsv'),float_precision='round_trip')
def fig(folder,n): return tab(f'figures/Fig{folder}/{n}')
def eq(x,y): np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)
a=fig(5,'a_measured').query("source=='M2'")
tnf=a.query("signature=='TNFA_SIGNALING_VIA_NFKB'")
assert len(a)==62 and tnf[['landmarks','complement']].values.tolist()==[[38,161]]
print('5a TNFα via NF-κB',tnf[['landmarks','complement']].values.tolist())
r=fig('S11','a_b_c_ranks').query("setting=='combined' and level=='integrated'").pivot(index='source',columns='group',values='rho')
for k in ['Mean8','M2','Repeat']: assert r.loc[k,'top16']>r.loc[k,'rest46']
rep=fig('S13','a_scores').query("population=='shared' and level=='integrated' and aggregation=='within' and target=='external_other'").set_index('source')
vc=['PR','DIC','LDM','ExPO','LPM','CPA','DCE','CG']
assert (rep.n==64).all() and rep.loc['M','rho']>rep.loc[vc,'rho'].max()
b=fig(5,'b_paired').query("panel=='common16' and setting=='MCF7'")
for col in ('rho','delta_auroc'):
    x=b.pivot(index='source',columns='assay',values=col)
    eq(x['macro'],x.drop(columns='macro').mean(axis=1))
x=b.query("assay=='macro'").set_index('source')
assert (x.loc[vc,'rho']-x.loc['M','rho']).abs().idxmin()=='ExPO'
eq(x.loc['M','delta_auroc']-x.loc['ExPO','delta_auroc'],x.loc['ExPO','auroc_gap'])
assert abs(x.loc['ExPO','delta_auroc'])<.0005
y=fig('S12','a_by_assay_call').query("panel=='common16' and setting=='MCF7' and assay=='macro'").set_index('source')
assert y.loc['ExPO','within_call_minus_measured_lo']>0
print('5b measured minus ExPO AUROC gain',x.loc['ExPO','auroc_gap'],'within-class correlation difference',y.loc['ExPO','within_call']-y.loc['M','within_call'])
d=fig(5,'d_markers')
eq(d[['DDIT3','CHAC1','ASNS','PCK2']].mean(axis=1),d.score)
assert len(d)==582 and d.groupby(['ARE','MMP']).size().tolist()==[438,45,38,61]
assert d.groupby(['ARE','MMP']).score.mean().idxmax()==(1,1)
c=fig('S14','c').query("cell=='MCF7' and population=='shared' and check=='matched_n'")
assert len(c)==2000 and c.rho.median()>.9
print('5c–d counts in neither, MMP alone, ARE alone, both',d.groupby(['ARE','MMP']).size().tolist(),'matched size control median',c.rho.median())
e=fig(5,'e_f_rotations').query("setting=='MCF7' and dose==100")
assert (e.groupby('source').size()==3).all()
m=e.groupby('source')[['across_pathways','within_pathway']].mean().sort_index()
ref=fig(5,'e_f_independent').query("setting=='MCF7' and dose==100").set_index('source').sort_index()
eq(m,ref[m.columns])
ex=tab('data/profile_exchange').query("setting=='MCF7' and dose==100 and score=='paired' and bins==10").set_index("source")
for k,v in [('DIC',.45),('ExPO',.52)]:
    # Random exchange across groups, matched in count to the QSAR-stratified control.
    eq(m.loc[k,'across_pathways'],ex.loc[k,'observed'])
    assert round(ex.loc[k,'random_median'],2)==v and ex.loc[k,'random_valid']==5000
    assert .45<ex.loc[k,'active_swapped']/54<.5
    print('5e–f/S15',k,'original and swapped median',ex.loc[k,'observed'],ex.loc[k,'random_median'])
l=pd.read_table(root/'data/lists.tsv.gz',low_memory=False).query("design=='all'")
mmp=l.query("context=='MCF7' and endpoint=='MMP'")
assert mmp.candidate.sum()==123 and (mmp.take_structure&~mmp.candidate).sum()==61
for arm,ins,outs,correct,t in [('eight',71,77,360,97),('measured',103,60,385,110)]:
    take='take_'+arm
    assert (mmp[take]&mmp.candidate).sum()==62 and mmp.loc[mmp[take],'y'].sum()==t
    assert l.loc[l[take]&~l.take_structure,'y'].sum()==ins
    assert l.loc[~l[take]&l.take_structure,'y'].sum()==outs
    assert l.loc[l[take]&(l.y==1),'parent_key'].nunique()==correct
    print('6a–c',arm,'gains, losses and distinct active chemicals',ins,outs,correct)
cal=tab('data/calibration').query("context=='all' and policy=='matched'").set_index('arm')
assert cal.loc['measured','hits']>cal.loc['eight','hits']
single=fig('S16','c_stress').query("analysis=='difference_in_ranks' and metric=='AUROC' and source in ['V8','M']")
assert len(single)==4 and (single.gain_lo<0).all() and (single.gain_hi>0).all()
k=fig('S17','b_c_selected').query("sample=='common' and source in ['measured','eight']").copy()
assert (k.groupby(['setting','source','policy']).parent_key.nunique()==582).all()
assert (k.groupby(['setting','source','policy'])[['chosen_ARE','chosen_MMP']].sum()==59).all().all()
k['active']=k.ARE*k.chosen_ARE+k.MMP*k.chosen_MMP
for (cell,arm),group in k.groupby(['setting','source']):
    z=group.pivot(index='parent_key',columns='policy',values='active')
    assert (z.joint==2).sum()>(z.separate==2).sum() and (z.joint>=1).sum()<(z.separate>=1).sum()
    print('S17',cell,arm,'dual and any activity totals (joint, separate)',(z==2).sum().tolist(),(z>=1).sum().tolist())
cap=fig(6,'d_capacity').query("context!='all' and arm in ['measured','eight']").copy()
cap['per_100']=100*cap.hits/cap.tests
r=cap.pivot(index=['percent','context','endpoint'],columns='arm',values='per_100')
assert r.shape==(12*7,2)
diff=(r.measured-r.eight).groupby(level=0).mean()
assert (diff>0).all() and round(diff.loc[10],1)==4.1
print('6d mean of the 12 paired rate differences, capacity to calls per 100',diff.round(4).to_dict())
print('PASS')
