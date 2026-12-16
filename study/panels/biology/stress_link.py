"""Separate two levels of pathway recovery in the same chemicals.
A rank-biserial group contrast for each pathway within fold, then correlation across pathways.
A distinct question ranks chemicals within pathway and then averages across pathways.
"""
import os,sys
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import rankdata,spearmanr
from numba import njit,prange,set_num_threads
from rank_utils import recovery
from inputs import MODELS,CELLS,R
sys.path.insert(0,str(R.parent))
from inference import Resample,ci,corr_rows
O=R/'results';O.mkdir(exist_ok=True)
@njit(parallel=True,cache=True)
def numer(order,ties,w,y):
    # Descending order. A favourable active-inactive comparison contributes +1, an inversion -1.
    n1,n2=order.shape
    nb=len(w)
    val=np.empty((n1,nb))
    for k in prange(n1):
        for r in range(nb):
            pos=0.;neg=0.;area=0.;i=0
            while i<n2:
                a=0.;b=0.;end=ties[k,i]
                for j in range(i,end):
                    h=order[k,j]
                    if y[h]:a+=w[r,h]
                    else:b+=w[r,h]
                area+=pos*b-neg*a
                pos+=a;neg+=b
                i=end
            val[k,r]=area
    return val
def comp(x,y,w,fold):
    n,m,p=x.shape
    v=np.zeros((m*p,len(w)))
    den=np.zeros(len(w))
    for j in np.unique(fold):
        mask=fold==j
        q=y[mask]
        if len(np.unique(q))<2:continue
        a=x[mask].reshape(mask.sum(),-1).T
        b=np.ascontiguousarray(w[:,mask])
        order=np.argsort(-a,axis=1,kind='stable').astype('i4')
        s=np.take_along_axis(a,order,axis=1)
        end=np.broadcast_to(np.arange(1,len(q)+1,dtype='i4'),order.shape).copy()
        end[:,:-1][s[:,:-1]==s[:,1:]]=len(q)
        end=np.minimum.accumulate(end[:,::-1],axis=1)[:,::-1].copy()
        u=numer(order,end,b,q)
        for k in range(2):
            obs=np.repeat(a,b[k].astype(int),axis=1)
            qq=np.repeat(q,b[k].astype(int))
            pos=qq.sum();neg=len(qq)-pos
            if pos>0 and neg>0:
                direct=2*rankdata(obs,axis=1)[:,qq==1].sum(1)-pos*(pos+1)-pos*neg
                assert np.array_equal(direct,u[:,k])
        v+=u
        den+=b[:,q==1].sum(1)*b[:,q==0].sum(1)
    assert den.min()>0
    return (v/den).reshape(m,p,len(w))
def getfull():
    d=pd.read_table(R.parent/'ranking/input/outer.tsv.gz',float_precision='round_trip',keep_default_na=False)
    key=['idx','parent_key','split_group','outer']
    cols=['setting','assay']
    tab=d.query("assay in ['ARE','MMP']").pivot(index=key,columns=cols,values='y').dropna()
    assert len(tab)==582 and np.array_equal(tab['MCF7'],tab['HepaRG'])
    s=tab['MCF7'].astype(int).reset_index()
    old=pd.read_table(R.parent/'source_data/Fig5/c.tsv')
    assert len(s.merge(old,on=['parent_key','ARE','MMP'],validate='one_to_one'))==582
    assert sorted(s.groupby(['ARE','MMP']).size().tolist())==[38,45,61,438]
    return s,d
def check(whole,s):
    ref=s.ARE.eq(0)&s.MMP.eq(0)
    for f in ['d','e']:
        old=pd.read_table(R.parent/f'source_data/Fig5/{f}.tsv')
        for ep in ['ARE','MMP']:
            pos=s[ep].eq(1)
            if f=='e':pos&=(s.ARE+s.MMP).eq(1)
            delta=(whole[pos].mean(0)-whole[ref].mean(0))/whole.std(0,ddof=1)
            np.testing.assert_allclose(delta,old[ep],atol=2.e-10,rtol=0)
def main():
    set_num_threads(int(os.environ.get('THREADS','9')))
    s,_=getfull()
    w=Resample(s.split_group,2000,seed=71708)(s.split_group)
    ass=s.ARE.values+s.MMP.values; left=s.ARE.values-s.MMP.values
    definitions={'both_vs_neither':(ass==2,ass==0),'ARE_vs_MMP':(left==1,left==-1),
                 'AREonly_vs_neither':(left==1,ass==0),'MMPonly_vs_neither':(left==-1,ass==0)}
    tab=[]; points=[]; trac=[]
    for cell in CELLS:
        with np.load(R/'input'/(cell+'.npz')) as z:
            ix=pd.Index(z['index']).get_indexer(s.idx)
            assert ix.min()>=0
            ss=['Comp','M']+MODELS
            genes=z['names']
            scores=np.stack([z['D_'+m][ix] for m in ss],axis=1)
            if cell=='MCF7':check(z['D_Whole'][ix,2],s)
        for l,nominal in enumerate([1,10,100]):
            for rule,(yes,no) in definitions.items():
                u=(yes|no);assert (~(yes&no)).all()
                x=scores[u,:,l];y=yes[u].astype(int)
                wt=np.ascontiguousarray(w[:,u]);fo=s.outer.to_numpy()[u]
                effects=comp(x,y,wt,fo)
                desc=dict(setting=cell,dose=nominal,contrast=rule,n=len(y),positive=int(y.sum()))
                if rule in ['both_vs_neither','ARE_vs_MMP']:
                    dct={m:x[:,jj] for jj,m in enumerate(ss[1:],1)}
                    ranks=recovery(s.idx.to_numpy()[u],{'comp':x[:,0]},dct,wt,strata=fo)
                else:ranks=None
                for j,m in enumerate(ss):
                    a=effects[j]
                    result=corr_rows(a.T,effects[0].T)
                    # A constant profile has zero ability to distinguish the groups. It cannot supply a directional correlation.
                    flat=np.ptp(a,axis=0)<1.e-14
                    result[flat]=np.nan
                    details={}
                    if ranks is not None and j:
                        r=ranks[m,'comp']
                        details=ci(r.mean(0),'within_pathway')
                    tab.append(dict(**desc,source=m,**ci(result,'across_pathways'),flat_draws=flat.sum(),**details))
                    for z,tag in enumerate(genes):
                        points.append(dict(**desc,source=m,pathway=tag,**ci(a[z],'effect'),
                        **(ci(r[z],'rank_rho') if ranks is not None and j else {})))
                if rule=='both_vs_neither':print(cell,nominal,rule,flush=True)
    report=pd.DataFrame(tab)
    for k,obj in [('stress_summary',report),('stress_pathways',pd.DataFrame(points))]:
        obj.to_csv(O/(k+'.tsv'),sep='\t',index=False)
    print(report.query("setting=='MCF7' and dose==100 and contrast in ['both_vs_neither','ARE_vs_MMP']")[['contrast','source','across_pathways','across_pathways_lo','across_pathways_hi','within_pathway','within_pathway_lo','within_pathway_hi']].round(3).to_string(index=False))
if __name__=='__main__':main()
