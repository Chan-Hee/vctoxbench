"""Within the stress panel, disentangle group differences from ordering individual chemicals.
Independent-culture test using two cultures for landmark measurements, the third for all reference genes.
"""
import sys,os
from pathlib import Path
import numpy as np,pandas as pd
from numba import set_num_threads
from stress_link import comp,getfull
from rank_utils import recovery
from inputs import MODELS,CELLS,R
sys.path.insert(0,str(R.parent))
from inference import Resample,ci,corr_rows
O=R/'results'
def run():
    set_num_threads(int(os.environ.get('THREADS','8')))
    full,_=getfull()
    both=(full.ARE+full.MMP==2)
    neither=(full.ARE+full.MMP==0)
    s=full[both|neither].reset_index(drop=True)
    assert len(s)==499
    w=Resample(full.split_group,n=2000,seed=71708)(s.split_group)
    tab=[];points=[]; records=[]
    for cell in CELLS:
        with np.load(R/'input'/(cell+'_cultures.npz')) as z,np.load(R/'input'/(cell+'.npz')) as a:
            assert np.array_equal(z['names'],a['names'])
            names=z['names']
            use=s.idx.isin(z['index']).values
            ix=pd.Index(z['index']).get_indexer(s.idx[use])
            jx=pd.Index(a['index']).get_indexer(s.idx[use])
            assert ix.min()>=0 and jx.min()>=0
            ss=['Comp','M2']+MODELS
            gene=np.stack([a['D_'+m][jx] for m in MODELS],axis=1)
            mats=[]
            for j,h in enumerate(['23','13','12'],1):
                mats.append(np.concatenate([z['Ref_'+str(j)][ix,None],z['X_'+h][ix,None],gene],axis=1))
        wt=np.ascontiguousarray(w[:,use]);fo=s.outer.values[use]
        y=s.ARE.values[use]
        assert np.array_equal(y,s.MMP.values[use])
        for level,dose in enumerate([1,10,100]):
            cond=dict(setting=cell,dose=dose,n=int(use.sum()),positive=int(y.sum()),scaffolds=s.split_group[use].nunique())
            pathrho=[];allpaths=[]; chemicalrho=[]; effects=[]
            for rot,mat in enumerate(mats,1):
                x=mat[:,:,level]
                v=comp(x,y,wt,fo)
                effects.append(v[:,:,0])
                rho=corr_rows(v.transpose(0,2,1),np.broadcast_to(v[0].T,(len(ss),v.shape[-1],v.shape[1])))
                rho[np.ptp(v,axis=1)<1.e-14]=np.nan
                pathrho.append(rho[1:])
                cand={m:x[:,i] for i,m in enumerate(ss[1:],1)}
                raw=[]
                for st in (fo,fo*2+y):
                    r=recovery(s.idx.values[use],{'comp':x[:,0]},cand,wt,strata=st)
                    raw.append(np.stack([r[m,'comp'] for m in ss[1:]],axis=0))
                grid=np.stack(raw)
                allpaths.append(grid[:,:,:,0])
                chemicalrho.append(grid.mean(axis=2))
                for j,m in enumerate(ss[1:]):
                    records.append(dict(**cond,reference=rot,source=m,across_pathways=rho[1+j,0],
                             within_pathway=grid[0,j,:,0].mean(),within_status=grid[1,j,:,0].mean()))
            eff=np.mean(effects,axis=0)
            rank=np.mean(allpaths,axis=0)
            rhos=np.mean(pathrho,axis=0)
            res=np.mean(chemicalrho,axis=0)
            for j,m in enumerate(ss[1:]):
                tab.append(dict(**cond,source=m,**ci(rhos[j],'across_pathways'),
                  **ci(res[0,j],'within_pathway'),**ci(res[1,j],'within_status'),
                  **ci(res[0,0]-res[0,j],'measured_gap'),**ci(res[0,j]-res[1,j],'status_drop')))
                for g,tag in enumerate(names):
                    points.append(dict(**cond,source=m,pathway=tag,reference_effect=eff[0,g],source_effect=eff[1+j,g],
                                       rho=rank[0,j,g],rho_within_status=rank[1,j,g]))
            print(cell,dose,'positives',y.sum(),'n',len(y),flush=True)
    df=pd.DataFrame(tab)
    for k,d in [('independent',df),('individual',pd.DataFrame(points)),('rotations',pd.DataFrame(records))]:
        d.to_csv(O/('stress_'+k+'.tsv'),sep='\t',index=False)
    print(df.query("dose==100")[['setting','source','across_pathways','across_pathways_lo','across_pathways_hi','within_pathway','within_pathway_lo','within_pathway_hi','within_status']].round(3).to_string(index=False))
if __name__=='__main__':run()
