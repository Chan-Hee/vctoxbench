"""Select the RNA source on paired inner validation gains. No outer outcomes are read."""

import os, sys
from pathlib import Path
from multiprocessing import get_context
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc

HERE = Path(__file__).resolve().parent
SRC = HERE / "source_data"
SRC.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(os.environ["W"]) / "src"))
from combine import (
    Split,
    Stacker,
    logit,
    response,
    read_x,
    local_index,
    contexts,
    cells,
    tasklist,
    W,
    key,
    groups,
)

FAMS = ["PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "DCE", "CG"]
NAMES = [
    "PRnet",
    "Perturbed-GE-LDM",
    "DeepICER",
    "chemCPA",
    "ExPO",
    "LPM",
    "DeepCE",
    "CellGemma E4B",
]


def subset(pair, idx):
    ids, x = pair
    return x[local_index(ids, idx)]


def choose_one(job):
    c, e, i = job
    s = Split(c, e, i)
    h = contexts(c)
    t = Stacker(s, ["chemical", "core", "CPA", "ExPO", "LPM", "CG", "DCE"])
    t.choose()
    assert (s.y[s.test] == -1).all() and len(h) == 1
    path = W / "qfit" / s.key
    records = []
    with np.load(str(path) + "_classic.npz") as cl, np.load(str(path) + "_graph.npz") as gr:
        assert list(cl["columns"]) + ["DMP"] == t.choices["Q"]["columns"]
        for j, valid in s.blocks.items():
            # The entire fit for scoring j, including configuration choice, omits j.
            train, check = s.parts([j])
            assert np.array_equal(valid, check) and np.array_equal(valid, t.order[t.source == j])
            assert not np.intersect1d(groups[train], groups[np.r_[valid, s.test]]).size
            a = s.y[train]
            b = s.y[valid]
            # Reuse the training-side predictions of the fixed structural configuration.
            # Graph stopping and hyperparameter selection occur within these three blocks.
            qidx = t.choices["Q"]["idx"][j]
            qfit = np.full(len(train), np.nan)
            splits = {}
            for k, block in s.blocks.items():
                if k == j:
                    continue
                pos = s.fold[train] == k
                assert np.array_equal(train[pos], block)
                pair = key((j, k))
                qfit[pos] = (
                    subset((cl[pair + "_ix"], cl[pair]), block)[:, qidx]
                    if qidx < 12
                    else gr[key((j,)) + "v" + str(k)].mean(0)
                )
                splits[k] = pos
            qval = t.pred["Q"][t.source == j]
            assert np.array_equal(t.pred[t.choices["Q"]["selected"][j]][t.source == j], qval)
            q = logit(qfit[:, None], a, qval[:, None])
            base = auc(b, q)
            for m in FAMS:
                name = h + m
                if m in FAMS[:3]:
                    x = subset(read_x(name), train)
                    xtest = subset(read_x(name), valid)
                else:
                    # Every profile in the training matrix omits both its own block and j.
                    # This matrix stays fixed within the fitting partition for j.
                    parts = [
                        (train[pos], subset(response(s, name, (j, k)), train[pos]))
                        for k, pos in splits.items()
                    ]
                    order = np.argsort(np.concatenate([idx for idx, _ in parts]))
                    x = np.concatenate([z for _, z in parts])[order]
                    xtest = subset(response(s, name, (j,)), valid)
                assert x.shape == (len(train), 969) and xtest.shape == (len(valid), 969)
                vval = t.pred[name][t.source == j]
                # Reproduce the stored raw validation score from its source profiles.
                diff = np.max(np.abs(logit(x, a, xtest) - vval))
                assert diff < 1e-7, (s.key, j, m, diff)
                vfit = np.full(len(train), np.nan)
                for pos in splits.values():
                    vfit[pos] = logit(x[~pos], a[~pos], x[pos])
                combo = logit(np.column_stack((qfit, vfit)), a, np.column_stack((qval, vval)))
                joint = auc(b, combo)
                records.append(
                    dict(
                        setting=c,
                        assay=e,
                        outer=i,
                        inner=j,
                        method=m,
                        qsar=t.choices["Q"]["selected"][j],
                        n_fit=len(a),
                        n_valid=len(b),
                        active=int(b.sum()),
                        q_auc=base,
                        combined_auc=joint,
                        gain=joint - base,
                        readout_check=diff,
                    )
                )
    r = pd.DataFrame(records)
    scores = r.pivot(index="inner", columns="method", values="gain")[FAMS]
    assert scores.shape == (4, 8) and scores.notna().all().all()
    gain = scores.mean()
    w = gain.round(12).idxmax()
    return r, dict(
        setting=c,
        assay=e,
        outer=i,
        selected=w,
        inner_gain=gain.max(),
        ties=int((gain.round(12) == gain.round(12).max()).sum()),
        structural=t.choices["Q"]["selected"][0],
        n_test=len(s.test),
        **gain.to_dict()
    )


def main():
    with get_context("fork").Pool(8) as pool:
        out = pool.map(choose_one, tasklist(cells), chunksize=1)
    a = pd.concat([x[0] for x in out], ignore_index=True)
    b = pd.DataFrame([x[1] for x in out])
    assert len(a) == 1920 and len(b) == 60
    a.to_csv(SRC / "validation.tsv", sep="\t", index=False)
    b.to_csv(SRC / "selections.tsv", sep="\t", index=False)
    print(b.groupby(["setting", "assay"]).selected.value_counts().unstack(fill_value=0))
    print(b.selected.value_counts(), b.ties.value_counts(), a.readout_check.max())


if __name__ == "__main__":
    main()
