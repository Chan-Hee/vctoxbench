"""Exploratory concentration contrast. Compare the same parents and outcomes.
Fixed level 8 minus level 6 comparisons, motivated by the plotted eight-level profiles.
The two additional populations are not matched to one another. Do not calculate
a paired difference of changes outside the common exposure set.
"""
from metrics import *
import multiprocessing as mp
def make(c):
    z=records[records.context.eq(c)&records.complete].set_index('parent_key').sort_index()
    k=read(data.root/f'study/cache_inputs/matched_{c}.tsv')
    k=k[k.parent_key.isin(z.index)]
    assert k.groupby('parent_key').size().eq(3).all()
    z['smiles']=k.groupby('parent_key').smiles.first()
    for j in [4,6,8]:
        t=k[k.dose_level==j].set_index('parent_key').loc[z.index]
        z['dose'+str(j)]=t.dose_uM
        ww=wells[wells.context.eq(c)&wells.dose_level.eq(j)].copy().sort_values(['parent_key','plate_id'])
        ww['rep']=ww.groupby('parent_key').cumcount()+1
        for key in ['log_diff','cpm_diff','adjusted_diff','log']:
            q=ww.pivot(index='parent_key',columns='rep',values=key)
            assert len(q)==len(z) and q.notna().all().all()
            if key=='log_diff':
                for rep in range(1,4):z['rep'+str(rep)+'_'+str(j)]=q[rep]
            z[key+'_'+str(j)]=q.mean(1)
            if key=='log_diff':
                assert max(abs(z[key+'_'+str(j)]-z[{4:'low',6:'middle',8:'high'}[j]]))<1.e-5
        z['targets_'+str(j)]=z['targets_'+{4:'low',6:'middle',8:'high'}[j]]
    z['concordant']=ncats.loc[z.index,'AhR'].eq(1)
    z['eight']=z.strictly_increasing.notna()
    return z

def one(job):
    name,method=job
    frames=selections[name]
    keys=[method+'_'+str(k) for k in [6,8]]
    bs=Bootstrap([frames[0]],seed=720311)
    rows=[];diffs=[]
    for v in frames:
        w=bs(v)
        stat=stats(v,keys,w)
        lo,hi=[stat[k][:,0] for k in keys]
        diffs.append(hi-lo)
        values={}
        for y in [0,1]:
            m=v.y.to_numpy()==y
            x=v[keys[1]].to_numpy()-v[keys[0]].to_numpy()
            delta=w[:,m]@x[m]/w[:,m].sum(1)
            values.update(ci(delta,'mean_increment_'+str(y)))
        rows.append(dict(population=name,method=method,context=v.context.iloc[0],**summ(v),**ci(lo,'middle'),**ci(hi,'high'),
                         **ci(hi-lo,'high_vs_mid'),**values))
    if len(diffs)==2:
        assert frames[0].index.equals(frames[1].index) and frames[0].y.equals(frames[1].y)
        rows.append(dict(population=name,method=method,context='H_minus_F',**summ(frames[0]),**ci(diffs[0]-diffs[1],'high_vs_mid')))
    return rows

if __name__=='__main__':
    cfg=parse(__doc__)
    data=Data(cfg)
    records=read(data.stats/'ahr_cases.tsv').merge(read(data.stats/'ahr_location_cases.tsv')[['context','parent_key','strictly_increasing']],how='left',on=['context','parent_key'],validate='one_to_one')
    wells=read(data.stats/'ahr_location_wells.tsv')
    ncats=read(data.root/'validation/ncats_mask.tsv').set_index('parent_key')
    h0,f0=[make(c) for c in CELLS]
    ix=h0.index.intersection(f0.index)
    h,f=h0.loc[ix],f0.loc[ix]
    assert len(ix)==612 and h.y.equals(f.y) and h.split_group.equals(f.split_group)
    ratio=np.stack([np.maximum(h['dose'+str(j)]/f['dose'+str(j)],f['dose'+str(j)]/h['dose'+str(j)]) for j in [4,6,8]]).max(0)
    aligned=(h.smiles==f.smiles)&(ratio<=1.1)
    masks={'All matched':np.ones(len(h),bool),'Dose and structure':aligned,'Common top dose':(h.dose8==100)&(f.dose8==100),
        'Concordant':h.concordant,'Omit largest':~h.split_group.eq(data.big),'Eight levels':(h.eight&f.eight)}
    selections={name:[h[mask],f[mask]] for name,mask in masks.items()}
    for c,z in zip(CELLS,[h0,f0]):
        selections['Additional '+c]=[z[~z.common]]
    jobs=[(name,m) for name in selections for m in ['log_diff','targets']]
    jobs+=[('All matched',m) for m in ['cpm_diff','adjusted_diff','log','rep1','rep2','rep3']]
    with mp.get_context('fork').Pool(cfg.j) as pool:
        v=pd.DataFrame(itertools.chain.from_iterable(pool.map(one,jobs)))
    data.write('ahr_dose_contrasts',v)
    data.write('ahr_dose_masks',pd.DataFrame(masks,index=ix).reset_index())
    print(v.query('method=="log_diff"')[['population','context','n','positive','middle','high','high_vs_mid','high_vs_mid_lo','high_vs_mid_hi','mean_increment_0','mean_increment_1']].round(4).to_string(index=False))

