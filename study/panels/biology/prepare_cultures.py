"""Recover concentration-resolved pathway scores from the original three cultures.
Use the existing plate, stock and QC checks and compare each integrated score with the archived score.
All derived files are written into this extension.
"""
import sys,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ['W'])/'src'))
import replicate_budget as rep,signature_profiles as sp
def record(cell,ix,land,delta):
    _,_,picks=sp.axes()
    assert np.array_equal(land,picks['M'])
    with np.load(R/'input'/(cell+'.npz')) as z:
        assert np.array_equal(ix,z['index'][z['complete']])
        a=dict(index=ix,names=z['names'])
        for j in range(3):
            retained=[k for k in range(3) if k!=j]
            for space,col,arm in [('M',retained,'X_'+''.join(str(k+1) for k in retained)),('Comp',[j],'Ref_'+str(j+1))]:
                d=np.empty((len(ix),3,len(a['names'])),dtype=float)
                for subset in np.array_split(np.arange(len(ix)),1+len(ix)//44):
                    rows=(subset[:,None]*3+np.arange(3)).ravel()
                    t=sp.ranked_delta(delta(rows,col)[:,:,picks[space]])
                    np.testing.assert_array_equal(sp.score(t.mean(1),space),z[arm][subset])
                    d[subset]=sp.score(t,space)
                assert np.isfinite(d).all()
                a[arm]=d
                print(cell,arm,d.shape,flush=True)
        np.savez_compressed(R/'input'/(cell+'_cultures.npz'),**a)
if __name__=='__main__':
    with patch.object(sp,'physical',record):
        for cell in ('MCF7','HepaRG'):rep.prepare(cell,split=True)
