"""Run the released DeepICER checkpoint for the separate HepaRG series."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--models',type=Path,required=True)
args = parser.parse_args()
root = args.archive.resolve()
out = args.out.resolve()/'transfer'
home = out/'checkpoints'
home.mkdir(exist_ok=True,parents=True)
if not (home/'models').exists():
    (home/'models').symlink_to(args.models.resolve(),target_is_directory=True)
assert (home/'models').resolve() == args.models.resolve()
os.environ.update(MS=str(root/'study'),PR=str(home),DD=str(root/'design'))
sys.path.insert(0,str(root/'src'))
import deepicer
(out/'raw').mkdir(exist_ok=True)
if not (out/'raw/external_HepaRG.tsv').exists():
    shutil.copyfile(root/'raw/external_HepaRG.tsv',out/'raw/external_HepaRG.tsv')
assert deepicer.sha(root/'raw/external_HepaRG.tsv') == deepicer.sha(out/'raw/external_HepaRG.tsv')
(out/'tmp').mkdir(exist_ok=True)
deepicer.W = out
deepicer.main('external')
req = pd.read_table(root/'raw/external_HepaRG.tsv')
with np.load(out/'profiles/external/DIC.npz') as z, np.load(root.parent/'panels/transfer/inputs/DeepICER.npz') as test:
    np.testing.assert_array_equal(z['ids'], req.parent_key)
    cols = pd.Index(z['genes']).get_indexer(test['genes'])
    assert cols.min() >= 0 and len(cols) == 835
    jj = pd.Index(test['ids']).get_indexer(req.parent_key)*3+req.dose_level.values//2-2
    assert len(set(jj)) == 310*3 and min(jj)==0
    x = np.zeros((310*3,len(cols)))
    np.add.at(x,jj,z['delta'][:,cols])
    v = (x/np.bincount(jj)[:,None]).astype('f4').reshape(310,3,-1)
    np.testing.assert_allclose(v,test['delta'],rtol=0,atol=1.e-7)
print('Matched the 835-gene graph predictions on 310 parents.')
