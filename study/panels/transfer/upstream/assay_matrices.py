"""Collect 835 matched-gene inputs for the five fitted response models.

Use held-out expression at training time, including double exclusions for
the assay calibrators. Include no assay labels or predictions of activity.
"""
import hashlib
import itertools
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
B = ROOT/'benchmark'
DEST = ROOT/'panels/transfer/inputs/training'
DEST.mkdir(exist_ok=True)
W = Path(os.environ['W'])
MODELS = dict(CPA='chemCPA', ExPO='ExPO', LPM='LPM', DCE='DeepCE', CG='CellGemma')
meta = pd.read_table(B/'study/analysis/panel/compounds.tsv')
with np.load(B/'study/cache_inputs/HepaRG.npz') as raw, np.load(ROOT/'analysis/transfer/M.npz') as other:
    genes = pd.Index(raw['genes']).get_indexer(other['genes'])
    assert len(genes) == 835 and genes.min() >= 0 and len(set(genes)) == 835
    ids = pd.Index(meta.parent_key).get_indexer(raw['ids'])
    assert ids.min() >= 0
manifest = pd.read_table(ROOT/'panels/biology/input/nested/training_inputs.tsv')
for fold in range(1,6):
    block = meta.loc[ids,f'inner_{fold}'].values
    for size in [1,2]:
        for ex in itertools.combinations(range(1,5),size):
            key = 'x'+''.join(map(str,ex))
            data = dict(idx=ids[np.isin(block,ex)])
            for short, model in MODELS.items():
                path = W/f'rna/main/{model}/{fold}/{key}/response.npz'
                ref = manifest.loc[(manifest.outer==fold) & (manifest.exclusion==key) &
                                   (manifest.source==short),'sha256'].item()
                assert hashlib.sha256(path.read_bytes()).hexdigest() == ref
                with np.load(path) as x:
                    idx = x['ctx']==0
                    np.testing.assert_array_equal(x['mol'][idx],data['idx'])
                    values = x['mean'][idx].mean(1)[:,genes]
                    assert np.isfinite(values).all() and values.dtype == np.float32
                    data[short] = values
            np.savez_compressed(DEST/f'{fold}_{key}.npz', **data)
    print('5 models, ten inner training blocks, outer fold', fold, flush=True)
