"""Assess neighbours by a structural criterion independent of ensemble scores.
Match before viewing either label. Never mix test folds or let labels set pair membership.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from numba import njit
from rerank import load,weights,scores,ROOT,OUT
def ci(x,name):
    a=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(a,[.025,.975]) if len(a)>=1000 else (np.nan,np.nan)
    return {name:x[0],name+'_lo':lo,name+'_hi':hi,name+'_B':len(a)}
@njit(cache=True)
def sample(w,pa,ne,same,v):
    out=np.empty((len(w),v.shape[1]))
    for x in range(len(w)):
        mass=0.
        out[x]=0.
        for i in range(len(pa)):
            m=w[x,pa[i]]*(1 if same[i] else w[x,ne[i]])
            out[x]+=v[i]*m
            mass+=m
        if mass>0:out[x]/=mass
        else:out[x]=np.nan
    return out
def choose(d,a,mode):
    ia=[];ib=[];tc=[]
    for fold,t in d.groupby('outer_fold'):
        p=t.index.to_numpy()
        ix=np.argsort(t['hash'].values)
        p=p[ix]
        x=a[p];f=x@x.T
        sim=f/(x.sum(1)[:,None]+x.sum(1)[None,:]-f)
        if mode=='adjacent':
            order=np.argsort(-d.QS.values[p],kind='stable')
            i,j=order[:len(order)//2*2].reshape(-1,2).T
        elif mode=='mutual':
            np.fill_diagonal(sim,-1)
            nn=sim.argmax(1)
            v=np.arange(len(nn))
            i=v[(nn[nn]==v)&(nn>v)];j=nn[i]
        else:
            i,j=np.triu_indices(len(p),1)
            z=np.argsort(-sim[i,j],kind='stable')
            used=set()
            choice=[]
            for idx in z:
                if sim[i[idx],j[idx]]<mode:break
                if i[idx] in used or j[idx] in used:continue
                used.update((i[idx],j[idx]))
                choice.append(idx)
            i=i[choice];j=j[choice]
        assert len(set(np.r_[i,j]))==2*len(i)
        ia.extend(p[i]);ib.extend(p[j]);tc.extend(sim[i,j])
    return np.asarray(ia,int),np.asarray(ib,int),np.asarray(tc)
def run():
    m=load()
    levels,wp=weights(m.split_group,20261218)
    raw=pd.read_table(ROOT/'input/structures.tsv').set_index('parent_key')
    g=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    fp=np.stack([g.GetFingerprintAsNumPy(Chem.MolFromSmiles(x)) for x in raw.smiles]).astype('f4')
    arms=scores(m,'paired')
    results=[];details=[]
    def add(c,e,mode,k,hits):
        for j,arm in enumerate(arms):
            v=hits[:,j]
            results.append(dict(setting=c,assay=e,rule=mode,pairs=k,arm=arm,**ci(v,'correct'),
                                **ci(v-hits[:,0],'gain'),**ci(v-hits[:,2],'vs_eight')))
    for mode in ('adjacent','mutual',.3,.5,.7):
        name='greedy_'+str(mode) if isinstance(mode,float) else mode
        tasks=[];alln=0
        for (c,e),t in m.groupby(['context','endpoint']):
            d=t.reset_index(drop=True)
            w=wp[:,levels.get_indexer(d.split_group)]
            a=fp[raw.index.get_indexer(d.parent_key)]
            i,j,s=choose(d,a,mode)
            yi,yj=d.y.values[i],d.y.values[j]
            diff=(yi!=yj)
            if not diff.any():continue
            pa=np.where(yi==1,i,j)[diff];ne=np.where(yi==0,i,j)[diff]
            assert (d.y.values[pa]==1).all() and (d.y.values[ne]==0).all()
            v=d[list(arms.values())].values
            same=d.split_group.values[pa]==d.split_group.values[ne]
            delta=v[pa]-v[ne]
            vals=(delta>0)+.5*(delta==0)
            hit=sample(np.ascontiguousarray(w),pa,ne,same,vals)
            assert np.allclose(hit[0],np.mean(vals,0))
            add(c,e,name,len(pa),hit);tasks.append(hit);alln+=len(pa)
            details.append(pd.DataFrame(dict(setting=c,assay=e,rule=name,
                fold=d.outer_fold.values[pa],active=d.parent_key.values[pa],inactive=d.parent_key.values[ne],
                tanimoto=s[diff],same_group=same,selected=d.selected.values[pa],
                **{arm+'_active':v[pa,r] for r,arm in enumerate(arms)},
                **{arm+'_inactive':v[ne,r] for r,arm in enumerate(arms)})))
        if len(tasks)==12:
            est=np.mean(tasks,axis=0)
            if np.isfinite(est[1:,0]).sum()>0:add('both','macro',name,alln,est)
    info=pd.concat(details,ignore_index=True)
    ori=pd.read_table(OUT/'adjacent.tsv.gz',float_precision='round_trip').query("design=='paired'")
    chk=ori.merge(info.query("rule=='adjacent'"),left_on=['context','endpoint','fold','active','inactive'],right_on=['setting','assay','fold','active','inactive'],validate='one_to_one')
    assert len(chk)==1306 and (chk.tanimoto>=.5).sum()==12
    for v in arms:np.testing.assert_allclose(chk['delta_'+v],chk[v+'_active']-chk[v+'_inactive'],atol=1.e-13,rtol=0)
    # Two pre-existing stress readouts. Each illustrative pair maximizes fingerprint similarity in its MCF-7 adjacent pairs.
    dd=info.query("setting=='MCF7' and assay in ['ARE','MMP'] and rule=='adjacent'").sort_values(['tanimoto','active'],ascending=[False,True]).groupby('assay').head(1).copy()
    for role in ['active','inactive']:dd[role+'_smiles']=raw.loc[dd[role],'smiles'].values
    dd.to_csv(OUT/'examples.tsv',sep='\t',index=False)
    res=pd.DataFrame(results)
    res.to_csv(OUT/'neighbour_effects.tsv',sep='\t',index=False)
    info.to_csv(OUT/'neighbours.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    print(res.query("setting=='both' and arm in ['structure','eight','measured']")[['rule','pairs','arm','correct','vs_eight','vs_eight_lo','vs_eight_hi','vs_eight_B']].round(3).to_string(index=False))
    print(dd[['assay','tanimoto','selected','active','inactive','structure_active','structure_inactive','eight_active','eight_inactive','measured_active','measured_inactive']].round(4).to_string(index=False))
if __name__=='__main__':run()
