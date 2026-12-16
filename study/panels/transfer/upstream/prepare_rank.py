"""Align disjoint pathway gene spaces for two HepaRG studies, without assay labels.

Requires the signature mapping licensed separately from the code. Only derived
scores and coverage counts are shared. The first invocation can use --repeat
before predictions for the new structures are available.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parents[1]
ARCHIVE = HERE.parents[1]
DATA = HERE / 'inputs'
SRC = Path(os.environ['W'])
XF = Path(os.environ['XF'])
sys.path.insert(0, str(SRC/'src'))
from signature_profiles import axes, members, predicted, ranked_delta, design
from readout import trained

FROZEN = ['PR','LDM','DIC']
LEARNED = ['CPA','ExPO','LPM','DCE','CG']
LOCAL = SRC/'profiles/external'
EXTERNAL = ARCHIVE/'analysis/transfer'
INDEX = SRC/'raw/external_HepaRG.tsv'


def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def score_matrix(columns, sets, meta, kind):
    assert columns.is_unique
    n = len(columns)
    w = np.zeros((n,len(meta)))
    counts = []
    for j, row in enumerate(meta.itertuples()):
        v = sets[(sets.signature == row.signature) & (sets.collection == row.collection)]
        u = columns.get_indexer(v.hgnc_id)
        match = u >= 0
        count = int(match.sum())
        weights = v.weight.to_numpy()[match]
        assert len(set(u[match])) == count
        if count >= 5:
            scale = 1/(count*(n-count)) if row.collection == 'Hallmark' else 1/(n*np.linalg.norm(weights))
            w[u[match],j] = weights*scale
        counts.append(count)
    print(kind,n,'genes,',sum(np.array(counts)>=5),'eligible pathway scores',flush=True)
    return w, np.array(counts)


def project(x,w):
    assert np.isfinite(x).all() and x.ndim == 3 and x.shape[1:] == (3,len(w))
    z = np.stack([x.mean(1),x[:,2]])
    return (rankdata(z,axis=-1) - .5*(x.shape[2]+1)) @ w


def aggregate(req, vals, ids):
    key = pd.Index(ids).get_indexer(req.parent_key)*3+req.dose_level.values//2-2
    assert key.min() == 0 and key.max() == 3*len(ids)-1
    result = np.zeros((3*len(ids),vals.shape[-1]))
    np.add.at(result,key,vals)
    return (result/np.bincount(key)[:,None]).reshape(len(ids),3,-1).astype('f4')


def external_arrays(flags_only=False):
    req = pd.read_table(INDEX)
    with np.load(EXTERNAL/'M.npz') as z:
        ids, labels, values = z['ids'], z['genes'], z['delta']
    assert len(ids) == 310 and len(labels) == 835
    with np.load(EXTERNAL/'exact_symbols.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        symbols, matrix = z['genes'], z['delta']
    common, land, _ = axes()
    narrow = pd.Index(land.set_index('gene_symbol').loc[labels].hgnc_id)
    shared = common.set_index('symbol').loc[symbols]
    non = ~shared.hgnc_id.isin(land.hgnc_id).values
    complement = pd.Index(shared.hgnc_id[non])
    assert len(complement) == 14151 and len(set(complement) & set(narrow)) == 0
    g, meta = members(500)
    assert len(meta) == 62
    w, n1 = score_matrix(narrow,g,meta,'landmark')
    u, n2 = score_matrix(complement,g,meta,'other')
    ok = (n1>=5)&(n2>=5)
    info = meta[['signature','collection','landmarks','complement']].assign(
        matched_landmarks=n1, matched_other=n2, included=ok)
    info.to_csv(DATA/'coverage.tsv',sep='\t',index=False)
    w, u = w[:,ok], u[:,ok]
    other_symbols = symbols[non]
    names = meta.signature[ok].to_numpy(str)
    target = dict(ids=ids, names=names, study=project(ranked_delta(values),w),
                  reference=project(ranked_delta(matrix[:,:,non]),u))
    with np.load(SRC/'profiles/whole/HepaRG.npz') as z:
        assert np.array_equal(z['genes'],common.symbol)
        gi = pd.Index(z['genes']).get_indexer(other_symbols)
        assert gi.min() >= 0 and len(set(gi)) == len(gi)
        old = z['ids']
        ids0 = np.intersect1d(old,ids)
        assert len(ids0) == 64
        a, b = pd.Index(old).get_indexer(ids0),pd.Index(ids).get_indexer(ids0)
        assert a.min() >= 0 and b.min() >= 0
        whole = ranked_delta(z['delta'][a][:,:,gi])
    first = dict(ids=ids0, names=names, other=project(whole,u))
    from base import pos, C
    with np.load(C/'HepaRG.npz') as z:
        np.testing.assert_array_equal(z['ids'],old)
        keep = pd.Index(z['genes']).get_indexer(labels)
        assert np.all(keep>=0)
        first['M'] = project(ranked_delta(z['delta'][a][:,:,keep]),w)
        first['dose'] = z['dose_uM'][a]
    for k in FROZEN+LEARNED:
        if k in FROZEN:
            with np.load(SRC/f'profiles/main/matched_HepaRG_{dict(PR="PRnet", LDM="Perturbed-GE-LDM", DIC="DeepICER")[k]}.npz') as z:
                np.testing.assert_array_equal(z['genes'][keep],labels)
                np.testing.assert_array_equal(z['ids'],old)
                raw = ranked_delta(z['delta'][a][:,:,keep])
        else:
            raw = predicted('HepaRG',k,pos(old))[a][:,:,keep]
        first[k] = project(raw,w)
    print(len(names),'common pathways,',len(ids0),'shared parents')
    np.savez_compressed(DATA/'shared.npz',**first)
    if flags_only:
        np.savez_compressed(XF/'validation_only.npz',**target)
        return
    deployment = []
    for k in FROZEN:
        with np.load(LOCAL/f'{k}.npz') as z:
            assert z['request_sha256'].item() == fingerprint(INDEX)
            np.testing.assert_array_equal(z['ids'],req.parent_key)
            np.testing.assert_array_equal(z['genes'][keep],labels)
            raw = aggregate(req,z['delta'][:,keep],ids)
            target[k] = project(ranked_delta(raw),w)
    states = []
    for outer in range(1,6):
        pred = {}
        for k in LEARNED:
            path = XF/f'{trained[k]}_{outer}.npz'
            with np.load(path) as z:
                np.testing.assert_array_equal(z['ids'],ids)
                assert float(z['max_error']) < 1.e-6 and z['request'].item() == fingerprint(INDEX)
                raw = z['mean'][:,:,keep]
                pred[k] = raw.mean(1)
                states.append(dict(source=k,fold=outer,refit_sha256=str(z['source'].item()),
                                   heldout_sha256=str(z['original'].item()), 
                                   request_sha256=str(z['request'].item()),
                                   max_error=z['max_error'].item(),mean_error=z['mean_error'].item(),
                                   **{f'epochs_{s}':e for s,e in zip(z['seed'],z['epoch'])}))
                target[f'{k}_{outer}'] = project(raw,w)
        deployment.append(pred)
    pd.DataFrame(states).to_csv(DATA/'source_checks.tsv',index=False,sep='\t')
    np.savez_compressed(DATA/'independent.npz',**target)
    with np.load(XF/'validation_only.npz') as z:
        for k in z.files:
            np.testing.assert_array_equal(z[k],target[k])
    data = pd.read_table(ARCHIVE/'benchmark/validation/transfer/eligibility.tsv',index_col=0)
    idx = pd.Index(ids).get_indexer(data.index)
    assert len(idx) == 93 and idx.min() >= 0
    for j, pred in enumerate(deployment,1):
        np.savez_compressed(DATA/f'test_{j}.npz',ids=ids[idx],
                            **{k:v[idx] for k,v in pred.items()})
    with np.load(LOCAL/'DIC.npz') as z:
        np.savez_compressed(DATA/'DeepICER.npz',ids=ids,
                            delta=aggregate(req,z['delta'][:,keep],ids),genes=labels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat',action='store_true')
    external_arrays(parser.parse_args().repeat)
