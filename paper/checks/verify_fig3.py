from pathlib import Path
import os,sys,pandas as pd
data=Path(sys.argv[1])
b=pd.read_csv(data/'b_correlations.tsv',sep='\t')
c=pd.read_csv(data/'c_identification.tsv',sep='\t')
d=pd.read_csv(data/'d_profiles_and_assays.tsv',sep='\t')
assert not b.duplicated(['cell','model','parent_key']).any()
assert len(d)==36 and not d.duplicated(['cell','model','endpoint']).any()
for (cell,model),g in b.groupby(['cell','model']):
    r=g['matched'].rank().corr(g['shuffled'].rank())
    table=c[(c.cell==cell)&(c.base==model)].set_index('training')
    assert all(abs(g['id_'+k.lower()].mean()-table.at[k,'id'])<1e-8 for k in ('Matched','Shuffled'))
    acc=table['id'].mul(100)
    print(f'{cell} {model}: rho={r:.4f}, identification (%) frozen={acc.Frozen:.1f}, shuffled={acc.Shuffled:.1f}, matched={acc.Matched:.1f}')
    if model=='DIC':
        assert r<.4 and acc.Matched>acc.Shuffled
        assert round(acc.Matched,1)=={'HepaRG':53.6,'MCF7':52.6}[cell]
    else:assert r>.94 and abs(acc.Matched-50)<1
r=d.delta_rho.rank().corr(d.delta_auc.rank())
assert round(r,3)==-.004 and (d.delta_rho>0).all() and (d.delta_auc>0).sum()==12
dic=d[d.model=='DeepICER']
assert len(dic)==12 and (dic.delta_auc>0).sum()==3
for ep,sign in [('Ames',1),('MMP',-1)]:
    v=d.loc[(d.model=='LDM')&(d.endpoint==ep)]
    assert len(v)==2 and (v.delta_auc*sign>0).all()
print('DeepICER higher AUROC vs frozen in 3/12 tasks; total 12/36. Overall Spearman between gains =',r)
print('Fig. 3b–d: PASS')
e=pd.read_csv(data/'e_objectives.tsv',sep='\t')
m=pd.read_csv(data/'e_means.tsv',sep='\t').set_index(['model','objective'])
assert len(e)==108 and len(m)==9
assert e.arm.str.startswith('Q+').all() and e.reference.str.startswith('Q+').all() and not e.arm.str.contains('head').any()
assert (e.arm_auc-e.reference_auc-e.auc).abs().max()<1e-10
assert not e.duplicated(['model','cohort','endpoint','objective']).any()
for k,g in e.groupby(['model','objective']):
    assert len(g)==12 and abs(g.auc.mean()-m.loc[k,'mean'])<1e-10 and g.auc.mean()<0
    assert (g.auc>1e-12).sum()==m.loc[k,'higher']
print('3e',len(e),'tasks,',len(m),'model-objective means; change range',m['mean'].min(), m['mean'].max())
f=pd.read_csv(data/'f_assay_training.tsv',sep='\t')
f=f.loc[f.metric=='AUROC']
a=f[f.assay=='macro'].set_index(['structural','source','reference'])
assert len(a)==23
for k,g in f[f.assay!='macro'].groupby(['structural','source','reference']):
    assert len(g)==12
    for col in ['estimate','baseline','difference']:
        assert abs(g[col].mean()-a.loc[k,col])<1e-10
for k,col,val in [(('single','Head','CG'),'baseline',.528),(('single','Head','CG'),'estimate',.653),(('single','LabelLoRA','Head'),'estimate',.662),(('single','LoRA','CG'),'estimate',.531),(('QS','LabelLoRA','baseline'),'difference',.0003)]:
    obs=a.loc[k,col]
    print('3f',k,col,obs)
    assert round(obs,4 if val<0.001 else 3)==val
print('Fig. 3e–f: PASS')
