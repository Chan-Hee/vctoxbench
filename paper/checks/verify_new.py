from pathlib import Path
import sys,pandas as pd
r=Path(sys.argv[1])
def table(f):return pd.read_table(r/(f+'.tsv'))
p=table('tables/S4')
assert len(p)==12
sig=p[p['Holm P']<.05]
assert len(sig)==1 and sig.iloc[0]['Assay']=='ERα' and sig.iloc[0]['Screen']=='MCF-7' and sig.iloc[0]['Δ']=='−0.008'
d=table('figures/FigS2/a').query("arm=='Q+FV' and endpoint=='ERa' and scheme!='original'")
assert len(d)==4 and (d.gain_lo<0).all() and (d.gain_hi>0).all()
print('S4 and S2a. ERα decrease in MCF-7, adjusted P',sig.iloc[0]['Holm P'],'all four sensitivity intervals span zero.')
p=table('figures/Fig5/b_paired').query("panel=='common16' and assay=='macro'").pivot(index='source',columns='setting',values='rho')
assert len(p)==9 and p.HepaRG.idxmax()=='M' and p.MCF7.nlargest(2).index.tolist()==['M','ExPO']
assert p.MCF7.nlargest(2).round(3).tolist()==[.109,.102]
print('5b. HepaRG, MCF-7 top two correlations', p.HepaRG.nlargest(2).to_dict(),p.MCF7.nlargest(2).to_dict())
c=table('figures/FigS14/a').query("population=='shared' and positives=='all' and negatives=='neither'")
assert all((c[k]==v).all()for k,v in [('total',582),('are_pos',99),('mmp_pos',106),('are_neg',438),('mmp_neg',438)])
p=c.pivot(index='level',columns='context',values='rho')
assert list(p.index)==[4,6,8] and (p.idxmax()==8).all() and p.loc[8].round(2).to_dict()=={'HepaRG':.95,'MCF7':.96}
print('S14a. Population 582, peak at nominal 100 µM in both screens', p.to_dict())
k=table('figures/FigS17/b_c_selected').query("sample=='common' and source in ['eight','measured']").copy()
for arm,x in k.groupby('source'):
 a=x.assign(n=x.chosen_ARE*x.ARE+x.chosen_MMP*x.MMP).pivot(index=['setting','parent_key'],columns='policy',values='n')
 assert a.shape==(1164,2) and not a.isna().any().any()
 t=x.groupby(['policy','setting'])[['chosen_ARE','chosen_MMP']].sum()
 assert (t==59).all().all()
 tests=t.loc['joint'].sum().sum()
 assert tests==236
 delta=[round(100*((a.joint>=j).sum()-(a.separate>=j).sum())/tests,1) for j in (2,1)]
 assert delta=={'eight':[7.6,-8.9],'measured':[12.3,-10.2]}[arm]
 print('S17. Dual and distinct changes per 100 tests',arm,delta)
print('PASS')
