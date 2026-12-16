"""Refit the common-screen QSARs and check against the distributed fit records.

Use the CPU environment for classic and the structure environment for graph.
The optional worker slice (0-based index, total workers) partitions endpoint
and fold combinations across devices. An interrupted job can be resumed with
the same command and output directory.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
for var in ('PR','MS','DD'):
    os.environ.pop(var,None)
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'benchmark'
REFERENCE = ROOT/'panels/biology/input/qfit'
sys.path.insert(0,str(ARCHIVE/'src'))
import base


def compare(path):
    orig = REFERENCE/path.name
    error = 0.
    with np.load(path) as a, np.load(orig) as b:
        assert set(a.files)==set(b.files)
        for k in a:
            if a[k].dtype.kind=='f':
                error=max(error,float(abs(a[k]-b[k]).max()))
                np.testing.assert_allclose(a[k],b[k],atol=1.e-6,rtol=0)
            else:
                np.testing.assert_array_equal(a[k],b[k])
    if path.stem.endswith('_graph'):
        out = json.loads(path.with_suffix('.json').read_text())
        ref = json.loads(orig.with_suffix('.json').read_text())
        assert set(out)==set(ref)
        for x,rows in out.items():
            assert len(rows)==len(ref[x])
            for a,b in zip(rows,ref[x]):
                assert a.keys()==b.keys()
                for k in a:
                    if k=='history':
                        # A full-training refit has no validation loss. Check the
                        # location of missing values before the numeric comparison.
                        def unpack(h):
                            valid = np.array([[v is not None for v in epoch] for epoch in h])
                            mat = np.asarray(h, dtype=float)
                            assert mat.shape == valid.shape and np.isfinite(mat[valid]).all()
                            return valid, mat[valid]
                        va, ha = unpack(a[k])
                        vb, hb = unpack(b[k])
                        np.testing.assert_array_equal(va, vb)
                        np.testing.assert_allclose(ha, hb, atol=1e-6, rtol=0)
                    else:
                        assert a[k]==b[k], (k,a[k],b[k])
    return error


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch',choices=['classic','graph','verify'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('-j',type=int,default=3)
    parser.add_argument('--slice',nargs=2,type=int,default=(0,1))
    cfg=parser.parse_args()
    ix,k=cfg.slice
    if not __debug__ or cfg.j < 1 or not 0<=ix<k:raise ValueError('Invalid workers or assertions disabled.')
    folder=cfg.output.resolve()
    assert folder!=ROOT and ROOT not in folder.parents
    (folder/'qfit').mkdir(parents=True,exist_ok=True)
    jobs = [('both',ep,i) for ep in base.eps for i in range(1,6)][ix::k]
    tic=time.monotonic()
    if cfg.branch=='classic':
        import qclassical as c
        c.W=folder
        with mp.get_context('fork').Pool(cfg.j) as pool:
            for j,rec in enumerate(pool.imap_unordered(c.job,jobs)):
                print(j+1,len(jobs),rec,flush=True)
    if cfg.branch=='graph':
        import qgraph as g
        g.W=folder
        run=g.Runner(g.GraphData(g.training.graph_table(base.f.smiles)))
        run.check(np.random.default_rng(1234).permutation(base.N))
        for j,job in enumerate(jobs):
            g.job(run,*job)
            print(j+1,len(jobs),job,round(time.monotonic()-tic,1),flush=True)
    for b in (['classic','graph'] if cfg.branch=='verify' else [cfg.branch]):
        maxerr=max(compare(folder/'qfit'/('_'.join(map(str,job))+'_'+b+'.npz')) for job in jobs)
        print('Checked',len(jobs),b,'jobs. Max prediction error',maxerr)
