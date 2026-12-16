"""Hold the negative groups fixed when removing dual positives from the pathway contrasts."""
from metrics import *
from scipy.stats import spearmanr

def corr(a,b):
    r,s=[rankdata(v,axis=1,method='average') for v in [a,b]]
    r-=r.mean(axis=1)[:,None]
    s-=s.mean(axis=1)[:,None]
    result=(r*s).sum(1)/np.sqrt((r*r).sum(1)*(s*s).sum(1))
    assert np.allclose(result[0],spearmanr(a[0],b[0]).statistic)
    return result
def run():
    data=Data(parse(__doc__))
    cohort=data.panel
    old=data.tab('paired_pathway_similarity.tsv')
    entries=[]
    contrasts=[]
    effects=[]
    trends=[]
    for c,pop in itertools.product(CELLS,['shared','single']):
        sample=cohort.loc[data.eligible[c].eq(1)&data.eligible.both.eq(int(pop=='shared'))&cohort.ARE.notna()&cohort.MMP.notna()]
        call=sample.ARE.to_numpy(int)+2*sample.MMP.to_numpy(int)
        if pop=='shared':assert np.array_equal(np.bincount(call),[438,38,45,61])
        units=Bootstrap([sample],seed=17022,draws=2000)(sample).astype(float)
        w=units[np.stack([units[:,call==v].sum(1)>0 for v in range(4)]).all(0)]
        n=w.sum(1,keepdims=True)
        with np.load(data.root/'validation'/('signatures_'+c+'_500.npz'),allow_pickle=False) as z:
            ix=np.searchsorted(z['index'],sample.index)
            assert np.array_equal(z['index'][ix],sample.index)
            raw=z['D_Whole'][ix].astype(float)
            names=z['names']
        assert raw.shape==(len(sample),3,62)
        for i,level in enumerate((4,6,8)):
            x=raw[:,i]
            mean=lambda mask:(w[:,mask]@x[mask])/w[:,mask].sum(1,keepdims=True)
            sd=np.sqrt((w@(x*x)-(w@x)**2/n)/(n-1))
            assert np.min(sd)>0
            rhos={}
            summary=dict(context=c,population=pop,level=level,total=len(sample),scaffolds=sample.split_group.nunique())
            for keep,control in itertools.product(['all','single'],['assay','neither']):
                a=(call%2==1) if keep=='all' else call==1
                m=(call>=2) if keep=='all' else call==2
                na=(call%2==0) if control=='assay' else call==0
                nm=(call<2) if control=='assay' else call==0
                aa=(mean(a)-mean(na))/sd
                mm=(mean(m)-mean(nm))/sd
                rho=corr(aa,mm)
                rhos[keep,control]=rho
                if (keep=='all')==(control=='assay'):
                    tag='all' if keep=='all' else 'exclusive'
                    sel=old.query('population==@pop and cell==@c and level==@level and source=="Whole" and comparison==@tag')
                    assert len(sel)==1
                    rec=sel.iloc[0]
                    assert np.allclose([rho[0],*np.quantile(rho[1:],[.025,.975])],[rec.spearman,rec.spearman_lo,rec.spearman_hi],rtol=0,atol=1e-10)
                info=dict(**summary,positives=keep,negatives=control)
                if c=='MCF7' and pop=='shared' and level==8:
                    centred=aa-aa.mean(1,keepdims=True)
                    slopes=(centred*mm).sum(1)/(centred**2).sum(1)
                    intercepts=mm.mean(1)-slopes*aa.mean(1)
                    assert np.allclose(np.polyfit(aa[0],mm[0],1),[slopes[0],intercepts[0]])
                    for v in np.linspace(aa[0].min(),aa[0].max(),101):
                        trends.append(dict(**info,x=v,**ci(slopes*v+intercepts,'fit')))
                entries.append(dict(**info,are_pos=a.sum(),are_neg=na.sum(),mmp_pos=m.sum(),mmp_neg=nm.sum(),
                    **ci(rho,'rho')))
                for k,signature in enumerate(names):
                    effects.append(dict(**info,signature=signature,**ci(aa[:,k],'ARE'),**ci(mm[:,k],'MMP')))
            for change,a,b in [('drop_dual_assay',('single','assay'),('all','assay')),
                               ('drop_dual_neither',('single','neither'),('all','neither')),
                               ('replace_negatives_all',('all','neither'),('all','assay')),
                               ('replace_negatives_single',('single','neither'),('single','assay')),
                               ('original_two_changes',('single','neither'),('all','assay'))]:
                contrasts.append(dict(**summary,contrast=change,**ci(rhos[a]-rhos[b],'change')))
    data.write('stress_factor_trends',trends)
    for name,rows in [('stress_factor',entries),('stress_factor_contrasts',contrasts),('stress_factor_effects',effects)]:
        tab=pd.DataFrame(rows)
        data.write(name,tab)
        if rows is not effects:print(tab.query('context=="MCF7" and population=="shared" and level==8').round(5).to_string(index=False))
if __name__=='__main__':run()

