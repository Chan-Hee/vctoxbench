"""Optional upstream export from an expanded response-model workspace.

Requires the local HGNC mapping, signature_map and nested response.npz files.
The release contains only scores and hashes of the inputs, not the gene sets.
Specify W, PR, DD and MS for the full study. Never writes to those inputs.
"""
import hashlib
import itertools
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from inputs import CELLS, MODELS, R
sys.path.insert(0, str(Path(os.environ['W']) / 'src'))
from signature_profiles import score, members
from readout import trained, folds, groups, W, key

OUTPUT = R / 'input/nested'


def checksum(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def export(job):
    outer, sub = job
    ids = {}
    original = {}
    _, annotation = members(500)
    for cell in CELLS:
        with np.load(R / f'input/{cell}.npz') as a:
            np.testing.assert_array_equal(a['names'], annotation.signature.to_numpy())
            ids[cell] = a['index']
            if not sub:
                original[cell] = {m: a['X_' + m] for m in MODELS[3:]}
    pool = np.concatenate(list(ids.values()))
    block = folds[pool, outer]
    test = np.flatnonzero(np.isin(block, sub or (0,)))
    train = np.flatnonzero(~np.isin(block, (0, *sub)))
    assert not np.intersect1d(groups[pool[train]], groups[pool[test]]).size
    serial = []
    outputs = {}
    for model in MODELS[3:]:
        source = W / 'rna/main' / trained[model] / str(outer) / key(sub) / 'response.npz'
        with np.load(source) as z:
            np.testing.assert_array_equal(z['tr'], train)
            np.testing.assert_array_equal(z['te'], test)
            np.testing.assert_array_equal(z['mol'], pool[test])
            np.testing.assert_array_equal(z['ctx'], (test >= len(ids[CELLS[0]])).astype(int))
            x = z['mean']
            assert np.isfinite(x).all() and x.shape == (len(test), 3, 969)
            sig = score(x.mean(1), 'M', 500)
            for ci, cell in enumerate(CELLS):
                pick = z['ctx'] == ci
                idx = z['mol'][pick]
                assert np.unique(idx).size == len(idx)
                if not sub:
                    pos = np.searchsorted(ids[cell], idx)
                    np.testing.assert_array_equal(ids[cell][pos], idx)
                    np.testing.assert_array_equal(sig[pick], original[cell][model][pos])
                else:
                    outputs[cell + '_index'] = idx
                    outputs[cell + '_' + model] = sig[pick]
        serial.append(dict(outer=outer, exclusion=key(sub), source=model, train=len(train),
                           query=len(test), path=str(source.relative_to(W)), sha256=checksum(source)))
    if sub:
        np.savez_compressed(OUTPUT / f'{outer}_{key(sub)}.npz', **outputs)
    return serial


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True, parents=True)
    items = [(o, s) for o in range(1, 6) for k in range(3)
             for s in itertools.combinations(range(1, 5), k)]
    with mp.get_context('fork').Pool(4) as pool:
        results = pool.map(export, items)
    data = pd.DataFrame(itertools.chain.from_iterable(results))
    assert len(data) == 275
    data.to_csv(OUTPUT / 'training_inputs.tsv', sep='\t', index=False)
    print('Verified 275 nested response sets and exported 50 inner partitions.')
