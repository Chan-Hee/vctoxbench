"""Store the eight fixed RNA inputs to the inner combiner.

Requires a research workspace with model-specific profiles from the upstream
refits. The distributed sensitivity analysis reads the compact outputs.
"""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np

FAMILIES = ['PR', 'LDM', 'DIC', 'CPA', 'ExPO', 'LPM', 'DCE', 'CG']


def extract(job):
    from combine import (Split, Stacker, contexts, groups, logit, local_index,
                         read_x, response)
    def take(pair, ix):
        ids, x = pair
        return x[local_index(ids, ix)]
    c, e, i = job
    s = Split(c, e, i)
    h = contexts(c)
    assert (s.y[s.test] == -1).all() and len(h) == 1
    t = Stacker(s, ['chemical','core','CPA','ExPO','LPM','CG','DCE'])
    t.choose()
    saved = dict(key=s.key, columns=FAMILIES)
    for j, valid in s.blocks.items():
        tr, check = s.parts([j])
        assert np.array_equal(valid, check) and np.array_equal(check, t.order[t.source==j])
        assert not np.intersect1d(groups[tr], groups[np.r_[valid,s.test]]).size
        splits = {k:s.fold[tr]==k for k in s.blocks if k!=j}
        fit, score, errors = [], [], []
        for m in FAMILIES:
            name = h + m
            if m in FAMILIES[:3]:
                raw = read_x(name)
                x, xt = take(raw,tr), take(raw,valid)
            else:
                parts = [(tr[pos], take(response(s,name,(j,k)),tr[pos]))
                         for k,pos in splits.items()]
                order = np.argsort(np.concatenate([ids for ids,_ in parts]))
                x = np.concatenate([v for _,v in parts])[order]
                xt = take(response(s,name,(j,)), valid)
            assert x.shape == (len(tr),969) and xt.shape == (len(valid),969)
            vval = t.pred[name][t.source==j]
            err = np.max(np.abs(logit(x,s.y[tr],xt)-vval))
            assert err < 1e-7, (s.key,j,m,err)
            v = np.full(len(tr),np.nan)
            for pos in splits.values():
                v[pos] = logit(x[~pos], s.y[tr[~pos]], x[pos])
            assert np.isfinite(v).all()
            fit.append(v)
            score.append(vval)
            errors.append(err)
        p = 'x'+str(j)
        saved.update({p+'_tr':tr, p+'_va':valid, p+'_fit':np.column_stack(fit),
                      p+'_score':np.column_stack(score), p+'_check':errors})
    np.savez_compressed(OUT/(s.key+'.npz'), **saved)
    return s.key


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('-j',type=int,default=4)
    args = parser.parse_args()
    sys.path.insert(0,str(args.workspace.resolve()/'src'))
    from combine import tasklist, W
    assert W.resolve()==args.workspace.resolve() and not sys.flags.optimize
    OUT = args.output.resolve()/'rna'
    OUT.mkdir(exist_ok=True,parents=True)
    jobs = tasklist(['HepaRG','MCF7'])
    assert len(jobs)==60
    with get_context('fork').Pool(args.j) as workers:
        for label in workers.imap_unordered(extract,jobs,chunksize=1):
            print(label,flush=True)
