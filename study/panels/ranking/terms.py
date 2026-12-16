"""Separate the RNA term from joint reweighting of structure in every held-out fold.
Uses the same outer training partitions, components and validation choices as Fig. 2.
"""
import os,sys
from contextlib import ExitStack
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'model_choice'))
import more_models as fit
from more_models import b,BASIC
from rerank import load
def run():
    allrows=load()
    data=[]
    for cell,e,i in b.tasklist(b.cells):
        s=b.Split(cell,e,i)
        t=b.Stacker(s,['chemical','core']+BASIC[3:])
        t.choose()
        h=b.contexts(cell)
        n=len(s.tr)
        raw=allrows.query('context==@cell and endpoint==@e and outer_fold==@i').set_index('idx').loc[s.test]
        selected=raw.selected.unique().item()
        for ref in ['paired','all']:
            with ExitStack() as ctx:chem=fit.setup(s,t,ctx,ref=='all')[-1]
            base='QS' if ref=='paired' else 'QS_full'
            baseline=raw[('QS' if ref=='paired' else 'QS_all')].values
            out=pd.DataFrame(dict(context=cell,endpoint=e,outer_fold=i,idx=s.test,
                                   parent_key=raw.parent_key.values,design=ref,selected=selected,
                                   structure=baseline,recalibrated=b.logit(chem[:n],s.y[s.tr],chem[n:])))
            np.testing.assert_allclose(raw[base],out.recalibrated,atol=1e-10,rtol=0)
            for name in BASIC+['M']:
                mat=np.column_stack((chem,t.pred[h+name]))
                m=b.make_pipeline(b.StandardScaler(),b.LogisticRegression(**b.cfg['fixed_readout']))
                m.fit(mat[:n],s.y[s.tr])
                z=m[0].transform(mat[n:])
                p=m[-1].coef_[0]
                term=z[:,-1]*p[-1]
                a=m[-1].intercept_[0]+z[:,:-1]@p[:-1]
                np.testing.assert_allclose(a+term,m.decision_function(mat[n:]),atol=1.e-10,rtol=0)
                np.testing.assert_allclose(expit(a+term),raw[base+'_'+name],atol=1.e-10,rtol=0)
                out[name+'_structural_only']=expit(a)
                out[name+'_frozen_structure']=expit(logit(baseline)+term)
                out[name+'_term']=term
                if name==selected:
                    for k in ['structural_only','frozen_structure','term']:out['eight_'+k]=out[name+'_'+k]
            data.append(out)
    d=pd.concat(data,ignore_index=True)
    assert len(d)==22194
    k=['context','endpoint','outer_fold','parent_key','design']
    check=pd.read_table(Path(os.environ['AOT_ANALYSIS'])/'results/component_scores.tsv',float_precision='round_trip')
    check['design']=check.design.replace('full','all')
    c=d.merge(check,on=k,validate='one_to_one')
    assert len(c)==len(d)
    for a,h in [('M_structural_only','M_zero'),('M_frozen_structure','M_fixed'),('M_term','M_logit')]:
        np.testing.assert_allclose(c[a],c[h],atol=1.e-10,rtol=0)
    d.to_csv(R/'input/terms.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    print('Verified',len(d),'fold-specific test records against both joint and separate score components.')
if __name__=='__main__':run()
