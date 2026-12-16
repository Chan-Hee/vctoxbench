"""Export the two gene spaces, the disjoint-culture reference and exposure-specific scores.
The supplied data contain summaries of expression profiles and previously held-out predictions.
"""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
OUT=R/'input'; OUT.mkdir(exist_ok=True)
MODELS=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
CELLS=['HepaRG','MCF7']
def main():
    W=Path(os.environ['W'])
    p=W/'validation'
    d=pd.read_table(R.parent/'ranking/input/outer.tsv.gz')
    for c in CELLS:
        with np.load(p/f'signatures_{c}_500.npz') as z,np.load(p/f'signatures_plate_{c}.npz') as b:
            ix=z['index']; jj=b['index']
            assert np.array_equal(z['names'],b['names']) and len(z['names'])==62
            mask=np.isin(ix,jj)
            assert np.array_equal(ix[mask],jj)
            assert np.all(np.isin(d.query('setting==@c').idx,ix))
            data={k:z[k] for k in ['index','names','collection']}
            data['complete']=mask
            for k in MODELS+['M','Comp']:
                data['X_'+k]=z['X_'+k]
                data['D_'+k]=z['D_'+k]
            data['D_Whole']=z['D_Whole']
            for k in ('X_12','X_13','X_23','Ref_1','Ref_2','Ref_3'):data[k]=b[k]
            # Retain exact double precision and all exposure levels. No model was fit for this export.
            np.savez_compressed(OUT/(c+'.npz'),**data)
    stats=pd.read_table(W/'stats/signature_recovery.tsv')
    targets=MODELS+['M2','M2shared','M1other']
    stats=stats.query("scope=='triplicate' and collection=='All' and minimum==5 and footprint==500 and reference=='Comp1' and source in @targets")
    stats.to_csv(OUT/'aggregate_reference.tsv',sep='\t',index=False)
if __name__=='__main__':main()
