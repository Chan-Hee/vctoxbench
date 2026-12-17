from pathlib import Path
import pandas as pd,sys,numpy as np
root=Path(sys.argv[1])/'figures'
def read(name):return pd.read_table(root/(name+'.tsv'),float_precision='round_trip')
for label,na,nm,coords in [('all',99,106,[1.19,1.49]),('single',38,45,[.39,1.21])]:
    d=read('Fig5/c_'+label).set_index('signature')
    p=read('Fig5/c_'+label+'_rho').iloc[0]
    assert (p.total,p.are_pos,p.are_neg,p.mmp_pos,p.mmp_neg)==(582,na,438,nm,438)
    assert len(d)==62 and d.index.is_unique
    x=d.loc['TNFA_SIGNALING_VIA_NFKB',['ARE','MMP']].astype(float)
    assert x.round(2).tolist()==coords and (d.loc['E2F_TARGETS',['ARE','MMP']]<0).all()
    if label=="all":
        rank=d[['ARE','MMP']].rank(ascending=False).loc[['TNFA_SIGNALING_VIA_NFKB','E2F_TARGETS']]
        assert rank.values.tolist()==[[1,1],[61,61]]
        print('Ranking from largest standardised increase',rank.to_dict())
    rho=d.ARE.rank().corr(d.MMP.rank())
    assert abs(rho-p.rho)<1e-10
    print(label,'TNFA',coords,'E2F',d.loc['E2F_TARGETS',['ARE','MMP']].tolist(),'Spearman',rho)
    assert round(rho,2)=={'all':.96,'single':.49}[label]
assert 438+38+45+61==582 and 99-61==38 and 106-61==45
h=read('Fig5/d_doses').query("context=='MCF7' and level==8 and source=='ISR_mean'").set_index('status')
assert h['mean'].idxmax()==3
print('ISR response at 100 µM, highest in dual actives',h['mean'].to_dict())
for src in ['DIC','ExPO','M2']:
    z=read('Fig5/e_f_individual').query("setting=='MCF7' and dose==100 and source==@src").set_index('pathway')
    assert len(z)==62 and all(z.n==446) and all(z.positive==54)
    for dest in ('reference_effect','source_effect'):
        assert z.loc['TNFA_SIGNALING_VIA_NFKB',dest]>0 and z.loc['E2F_TARGETS',dest]<0 and z.loc['G2M_CHECKPOINT',dest]<0
    a=read('Fig5/e_f_rotations').query("setting=='MCF7' and dose==100 and source==@src")
    assert len(a)==3
    y=a[['across_pathways','within_pathway']].mean()
    assert np.allclose(y.within_pathway,z.rho.mean())
    assert (round(y.across_pathways,2),round(y.within_pathway,3))=={'DIC':(.56,.027),'ExPO':(.52,.043),'M2':(.67,.050)}[src]
    print(src,y.to_dict())
    if src!='M2':
        q=read('FigS15/a_b_draws').query("setting=='MCF7' and dose==100 and source==@src")
        assert len(q)==5000 and round(q['random'].median(),2)=={'DIC':.45,'ExPO':.52}[src]
        print('S15 exchange within test folds, unstratified median',q['random'].median())
za=read("FigS14/a").query("population=='shared' and positives=='all' and negatives=='neither'")
for cell,corr in [('HepaRG',.95),('MCF7',.96)]:
    a=za[za.context==cell].set_index('level').rho
    assert len(a)==3 and a.idxmax()==8 and round(a[8],2)==corr
    print(cell,'pathway agreement by nominal 1, 10, 100 µM',a.to_dict())
b=read("FigS14/c").query("population=='shared' and cell=='MCF7' and level==8 and source=='Whole' and check=='matched_n'")
assert len(b)==2000 and b.draw.nunique()==2000 and round(b.rho.median(),2)==.91
print('At matched group sizes with overlap allowed, median correlation of 2000 draws',b.rho.median())
d=read("Fig5/d_doses").query("context=='MCF7' and level==4 and source=='ISR_mean'")
assert len(d)==4 and abs(d['mean']).max()<.08
s=read('Fig5/e_f_rotations').query("setting=='MCF7' and dose==100 and source!='M2'")
assert len(s)==24 and (s.groupby('source').size()==3).all()
ranks=s.groupby('source').across_pathways.mean().sort_values(ascending=False)
assert ranks.index.tolist()[:2]==['DIC','ExPO']
print('Agreement across pathways in all eight models',ranks.to_dict())
print('PASS')
