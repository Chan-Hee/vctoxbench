"""Carry each model's response into a separate HepaRG study on new scaffolds.

Use the original HepaRG training folds, source-only structural choice and
source-only calibration. The activity labels have the same provenance as in
the main study. This tests transfer across exposures, not independent labels.
"""
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import argparse
import itertools
import multiprocessing as mp
import os
import sys
import tempfile
import numpy as np
import pandas as pd

from pathway_ranks import A, B, R, INP, OUT, MODELS, groups
from inference import Resample, ci, aucs

os.environ.update(MS=str(B/'study'),PR=str(B/'upstream'),DD=str(B/'design'))
sys.path[:0] = [str(B/'src'), str(B.parent/'extension')]
import base as b
import readout as read
import combine
import transport_new as transfer
import qclassical as chemical
from assemble import COLS
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

ENDPOINTS = ['ARE','MMP','p53']
BOOT = 5000
SEED = 618278


def set_up(folder):
    global ext, selections, raw_x, fresh_x
    ext = pd.read_table(B/'validation/transfer/eligibility.tsv',index_col=0)
    elig = groups()
    assert len(ext) == 93 and elig.loc[ext.index,'new'].all()
    assert np.array_equal(b.ids[ext.pos],ext.index)
    # Erase external outcomes before fitting. Study code never uses the
    # existing predictions on these compounds during parameter selection.
    b.f.loc[ext.pos, list(transfer.MAIN+transfer.EXTRA)] = np.nan
    assert b.f.loc[ext.pos, ENDPOINTS].isna().all().all()
    selections = pd.read_table(R.parents[1]/'figure2/source_data/selections.tsv')
    selections = selections.query("setting == 'HepaRG'").set_index(['assay','outer'])
    assert selections.index.is_unique
    mols = [Chem.MolFromSmiles(s) for s in ext.external_smiles]
    mg = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    transfer.external_fp = np.stack([mg.GetFingerprintAsNumPy(x) for x in mols]).astype('f4')
    transfer.external_desc = np.array([[getattr(Descriptors,col)(m) for col in COLS] for m in mols])
    assert np.isfinite(transfer.external_desc).all()
    transfer.b, transfer.r, transfer.chem = b, read, chemical
    transfer.root, transfer.d, transfer.ext = B, A/'transfer', ext
    transfer.a = SimpleNamespace(counts=None)
    transfer.f = b.f
    transfer.origin = np.flatnonzero(b.cohort_mask('HepaRG'))
    raw_x, fresh_x = transfer.scoresets()
    with np.load(INP/'DeepICER.npz') as z:
        pos = pd.Index(z['ids']).get_indexer(ext.index)
        assert pos.min() >= 0
        fresh_x['HDIC'] = b.ranked_delta(z['delta'][pos]).mean(1)
        with np.load(B/'profiles/main/matched_HepaRG_DeepICER.npz') as ref:
            keep = pd.Index(ref['genes']).get_indexer(z['genes'])
            assert keep.min() >= 0
            np.testing.assert_array_equal(b.ids[transfer.origin],ref['ids'])
            raw_x['HDIC'] = transfer.extend(b.ranked_delta(ref['delta'][:,:,keep]).mean(1),transfer.origin)
    read.outpath = lambda s, name: folder/name/(s.key+'.npz')
    combine.outpath = read.outpath


@lru_cache(maxsize=11)
def nested(fold, exclude):
    key = ''.join(map(str,sorted(exclude)))
    path = INP/'training'/f'{fold}_x{key}.npz'
    with np.load(path) as z:
        p = z['idx']
        assert np.array_equal(np.unique(p),p) and set(b.folds[p,fold]) == set(exclude)
        assert not np.intersect1d(b.groups[p],b.groups[b.folds[:,fold]==0]).size
        return p, {k:z[k] for k in MODELS[3:]}


def assay_fit(s, source, target):
    # Each assay classifier is trained on cross-fitted response features.
    # Calibration additionally excludes the complete inner validation block.
    prob = pd.Series(index=s.tr,dtype=float)
    for j in range(5):
        hold = () if not j else (j,)
        train, query = s.parts(hold)
        assert set(s.y[train]) == {0,1}
        if source in MODELS[3:]:
            x = np.full((len(train),835),np.nan,dtype='f4')
            for k in s.blocks:
                if k == j:
                    continue
                where, data = nested(s.i, (*hold,k))
                idx = np.flatnonzero(s.fold[train] == k)
                x[idx] = data[source][read.local_index(where,train[idx])]
            if j:
                where, data = nested(s.i, hold)
                z = data[source][read.local_index(where,query)]
            else:
                z = target[source]
        else:
            x = raw_x['H'+source][train]
            z = raw_x['H'+source][query] if j else fresh_x['H'+source]
        assert np.isfinite(x).all() and np.isfinite(z).all() and x.shape[1] == z.shape[1] == 835
        values = read.logit(x,s.y[train],z)
        if j:
            assert prob.loc[query].isna().all()
            prob.loc[query] = values
        else:
            prediction = values
    assert prob.notna().all()
    return np.r_[prob.to_numpy(),prediction]


def fit(job):
    assay, fold = job
    read.W = A if assay == 'p53' else B
    s = b.Split('HepaRG',assay,fold)
    assert not np.intersect1d(b.groups[s.sel],b.groups[ext.pos]).size
    assert (s.y[ext.pos] == -1).all() and (s.y[s.test]==-1).all()
    read.read_chemical(s)
    t = combine.Stacker(s,['chemical'])
    t.choose()
    parts, errors = {}, {}
    n = len(s.tr)
    for fam in combine.qfams:
        ext_score, errors[fam] = transfer.predict_struct(s,t,fam)
        parts[fam] = np.r_[t.pred[fam][:n],ext_score]
    idx = t.choices['Q']['selected'][0]
    pick = [j for j in combine.qfams if (j if j=='DMP' else t.choices[j]['selected'][0]) == idx]
    assert len(pick) == 1
    # The single QSAR chooses across all families inside each calibration
    # split. Only its test predictions come from the selected full fit.
    np.testing.assert_array_equal(t.pred['Q'][n:], t.pred[pick[0]][n:])
    parts['Q'] = np.r_[t.pred['Q'][:n], parts[pick[0]][n:]]
    with np.load(INP/f'test_{fold}.npz') as z:
        np.testing.assert_array_equal(z['ids'],ext.index)
        extra = {m:z[m] for m in MODELS[3:]}
    for source in [*MODELS,'M']:
        parts['H'+source] = assay_fit(s,source,extra)
    selected = selections.loc[(assay,fold),'selected'] if assay in ENDPOINTS[:2] else None
    out = pd.DataFrame(index=ext.index)
    for baseline, cols in [('Q',['Q']),('QS',combine.qfams)]:
        for m in ['baseline', *MODELS, 'M']:
            key = baseline if m == 'baseline' else baseline+'+H'+m
            inputs = cols if m=='baseline' else cols+['H'+m]
            x = np.column_stack([parts[k] for k in inputs])
            out[key] = read.logit(x[:n],s.y[s.tr],x[n:])
        if selected is not None:
            out[baseline+'+HV8'] = out[baseline+'+H'+selected]
    out['selected'] = selected
    out['structural_choice'] = idx
    out['source_fold'] = fold
    out['endpoint'] = assay
    out['max_structural_error'] = max(errors.values())
    return out.rename_axis('parent_key').reset_index()


def evaluate(predictions):
    # Restore activity labels only after all predictions are held in memory.
    panel = pd.read_table(B/'study/analysis/panel/compounds.tsv').set_index('parent_key')
    cols = ['Q','QS',*[a+'+H'+m for a in ('Q','QS') for m in [*MODELS,'M','V8']]]
    n = predictions.groupby(['parent_key','endpoint']).source_fold
    assert n.nunique().eq(5).all() and n.size().eq(5).all()
    blocks = []
    for ep in ENDPOINTS:
        q = predictions[predictions.endpoint.eq(ep)]
        p = q.groupby('parent_key')[cols].mean()
        p['y'] = panel.loc[p.index,ep]
        p['endpoint'] = ep
        p['cluster'] = ext.loc[p.index,'cluster']
        p['matched'] = ext.loc[p.index,'exact']
        blocks.append(p.dropna(subset=['y']).reset_index())
    scores = pd.concat(blocks,ignore_index=True)
    orig = pd.read_table(A/'results/independent_scores_wide.tsv',float_precision='round_trip')
    compare = ['Q','QS','Q+HM','QS+HM','Q+HPR','Q+HLDM','QS+HPR','QS+HLDM']
    keys = ['parent_key','endpoint','y']
    m = scores.merge(orig,on=keys,validate='1:1',suffixes=('','_original'))
    assert len(m) == len(scores) == 191
    np.testing.assert_array_equal(m.split_group,m.cluster)
    for k in compare:
        print(k,'max abs',abs(m[k]-m[k+'_original']).max(),flush=True)
        np.testing.assert_allclose(m[k],m[k+'_original'],atol=1.e-10,rtol=0)
    print('Recovered all 191 QSAR, measured RNA, PRnet and LDM reference rows.',flush=True)
    assert scores.parent_key.nunique() == 86 and scores.cluster.nunique() == 84
    predictions.to_csv(OUT/'external_folds.tsv.gz',sep='\t',index=False,
                       compression={'method':'gzip','mtime':0})
    scores.to_csv(OUT/'external_predictions.tsv',sep='\t',index=False)
    result = []
    for name, u in [('all',scores),('same',scores[scores.matched])]:
        sample = Resample(u.cluster, BOOT, SEED)
        for ep, q in u.groupby('endpoint'):
            w = sample(q.cluster)
            for baseline in ('Q','QS'):
                start = aucs(q.y, q[baseline], w)
                r = aucs(q.y, q[baseline+'+HM'], w)
                for src in [*MODELS,'M'] + (['V8'] if ep != 'p53' else []):
                    values = aucs(q.y, q[baseline+'+H'+src], w)
                    for j, metric in enumerate(['auroc','ap']):
                        result.append(dict(population=name,assay=ep,n=len(q),groups=q.cluster.nunique(),
                                           active=int(q.y.sum()),reference=baseline,source=src,metric=metric,
                                           **ci(start[:,j],'baseline'),**ci(values[:,j],'estimate'),
                                           **ci(values[:,j]-start[:,j],'gain'),
                                           **ci(r[:,j]-values[:,j],'measured_gap')))
    z = pd.DataFrame(result)
    z.to_csv(OUT/'external_effects.tsv',sep='\t',index=False)
    print(z.query("population == 'all' and reference == 'QS' and metric == 'auroc'")[
        ['assay','source','n','active','baseline','gain','gain_lo','gain_hi']].round(3).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-j',type=int,default=3)
    args = parser.parse_args()
    if args.j < 1 or not __debug__:
        raise ValueError('Use at least one worker and enable assertions.')
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        set_up(Path(tmp))
        with mp.get_context('fork').Pool(args.j) as pool:
            out = pool.map(fit,list(itertools.product(ENDPOINTS,range(1,6))))
    evaluate(pd.concat(out,ignore_index=True))
