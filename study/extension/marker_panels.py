"""Common uncertainty calculation for marker panels and the one-gene comparison.
Use the held-out five-family ensemble. The folds and scores are fixed. No markers are selected here.
"""
from metrics import *
import multiprocessing as mp
program={'LDH':'Magnitude','Ames':'p53','ARE':'NRF2','MMP':'ISR','AhR':'AhR','ERa':'ER'}
def one(job):
    c,e,sub=job
    z=raw[raw.endpoint.eq(e)&raw.context.eq(c)].set_index('parent_key')
    idx=data.index.get_indexer(z.index)
    d=data.panel.loc[idx,['parent_key','split_group','outer_fold',e]].copy()
    assert (d.outer_fold.values==z.outer.values).all()
    d['y']=d.pop(e).astype(int)
    for k in z.columns[3:]:d[k]=z[k].values
    d['QS']=z.QS.to_numpy()
    mask=data.eligible.both.loc[idx].eq(1)
    use={'both':mask,'single':~mask,'new_group':~d.split_group.isin(data.panel.split_group[data.eligible.both.eq(1)])}[sub]
    d=d[use].copy()
    code=program[e]
    tags=dict(context=c,endpoint=e,subset=sub,programme=code,**summ(d))
    ok=d.y.sum()>=10 and (1-d.y).sum()>=10
    src=orig[orig.context.eq(c)&orig.endpoint.eq(e)&orig.subset.eq(sub)].iloc[0]
    assert (len(d),d.y.sum(),ok)==(src.n,src.positive,np.isfinite(src.gain_lo))
    if not ok:return [{**tags,'scope':'pooled','metric':'AUROC','arm':code,'reference':'QS','estimable':False}]
    w=Bootstrap([d],seed=720311)(d)
    pairs=[(code,'QS')]
    if code!='Magnitude':pairs+=[('Magnitude','QS'),('Magnitude+'+code,'Magnitude'),('Magnitude+'+code,'QS')]
    rows=[]
    for fw in [False,True]:
        val=stats(d,list(dict.fromkeys(x for p in pairs for x in p)),w,fw)
        save_metrics(rows,val,pairs,{**tags,'estimable':True},fw)
    assert abs(rows[0]['change']-src.gain)<1.e-12
    if code=='AhR':
        q=ahr[ahr.context.eq(c)&ahr.subset.eq(dict(both='both',single='additional',new_group='novel')[sub])].iloc[0]
        for k in ['change','change_lo','change_hi']:
            assert abs(rows[0][k]-q[k])<1e-12,(job,k,q[k],rows[0][k])
    return rows

if __name__=='__main__':
    opt=parse(__doc__)
    data=Data(opt)
    raw=read(data.root/'validation/marker_ensemble.tsv.gz')
    orig=read(data.root/'source/FigS16/c.tsv')
    ahr=read(data.stats/'ahr_comparison.tsv').query('metric=="AUROC" and scope=="pooled" and arm=="QS+AhR" and not complete')
    with mp.get_context('fork').Pool(opt.j) as pool:
        rec=list(itertools.chain.from_iterable(pool.map(one,itertools.product(CELLS,MAIN,['both','single','new_group']))))
    z=pd.DataFrame(rec)
    data.write('marker_panels',z)
    print(z.query('metric=="AUROC" and scope=="pooled" and reference=="Magnitude" and subset=="both"')[['context','endpoint','n','positive','change','change_lo','change_hi']].round(4).to_string(index=False))

