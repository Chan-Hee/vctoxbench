"""Regenerate and compare the post-review score analyses. Never overwrite inputs."""
import os
for key in ['OPENBLAS','MKL','NUMEXPR','NUMBA','OMP']:
    os.environ[key+'_NUM_THREADS']='1'
import sys
sys.dont_write_bytecode=True
import importlib
import argparse
from pathlib import Path
import pandas as pd
from common import ROOT,read

MODULES = ('pathways','ranking','pairs','models','xpert','calibrate','contrasts',
           'resolution','coverage','screening','cultures','plate_terms','sensitivity')

def main():
    if not __debug__:
        raise RuntimeError('Re-run with assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',choices=MODULES,nargs='+')
    parser.add_argument('--out',type=Path,help='Optional new directory for regenerated TSV files')
    ns=parser.parse_args()
    if ns.out:
        ns.out.mkdir(exist_ok=False,parents=True)
    d=read('data/scores.tsv.gz')
    assert d.parent_key.nunique()==1839 and d.split_group.nunique()==1068 and len(d)==11097
    result=set()
    for mod in ns.only or MODULES:
        tables=importlib.import_module(mod).analyse(d)
        for name,t in tables.items():
            filename = name+'.tsv'
            expected = read('revision/tables/'+filename)
            pd.testing.assert_frame_equal(t.reset_index(drop=True),expected,check_dtype=False,
                check_exact=False,atol=1e-10,rtol=1e-11,check_names=False)
            result.add(filename)
            if ns.out:
                t.to_csv(ns.out/filename,sep='\t',index=False)
            print('Verified',filename,len(t),'rows',flush=True)
    if not ns.only:
        assert result=={p.name for p in (ROOT/'revision/tables').glob('*.tsv')}
    if result: print('Verified',len(result),'tables. No upstream retraining.')

if __name__=='__main__':
    main()
