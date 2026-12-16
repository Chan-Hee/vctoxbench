"""Independent reconstruction of the locked primary probabilities, including deeper re-selection.
Uses the original validation and stacking routines to verify all identifiers and calibration rows.
"""

from base import *
from training import response_readout, stack
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import argparse, multiprocessing as mp


def calc(z, cpu, y, a, b):
    x = z[cpu]
    return response_readout().fit(x[a], y[a]).predict_proba(x[b])[:, 1]


def validate(cell, ep, o):
    s = Split(cell, ep, o)
    n = s.key
    cc = s.cohort
    with np.load(W / "scores/core" / f"{n}.npz") as z:
        new = pd.DataFrame(z["pred"], columns=z["columns"], index=z["index"]).loc[s.test]
    h = "H" if cc == "HepaRG" else "F"
    with np.load(C / f"{cc}.npz") as z:
        ii = pos(z["ids"])
        feats = {"M": put(ii, z["M"])}
    for lab, name in [("P", "PRnet"), ("L", "Perturbed-GE-LDM")]:
        with np.load(W / "profiles/main" / f"matched_{cc}_{name}.npz") as z:
            assert np.array_equal(pos(z["ids"]), ii)
            d = z["delta"]
            independent = (
                (np.sign(d) * rankdata(abs(d), axis=2, method="average") / 969.0)
                .astype("f4")
                .mean(1)
            )
            feats[lab] = put(ii, independent)
    target = W / "qfit" / (n + "_classic")

    def predictions(holdout, valid):
        base = "x" + (str(holdout) if holdout else "")
        qr = "x" + "".join(sorted(str(j) for j in (valid, holdout) if j))
        wanted = s.blocks[valid] if valid else s.test if not holdout else s.blocks[holdout]
        with (
            np.load(target / (qr + ".npz")) as z1,
            np.load(W / "qfit" / (n + "_graph") / (base + ".npz")) as z2,
        ):
            assert not np.intersect1d(groups[z1["train"]], groups[wanted]).size
            pick = pd.Index(z1["rows"]).get_indexer(wanted)
            assert pick.min() >= 0
            z = z2[base + (f"v{valid}" if valid else "")]
            probs = np.column_stack([z1["pred"][pick], np.mean(z, axis=0)])
        tr = s.tr[~np.isin(s.fold[s.tr], [holdout, valid])]
        assert np.array_equal(
            tr,
            np.setdiff1d(
                s.tr,
                np.r_[
                    s.blocks.get(holdout, np.empty(0, int)), s.blocks.get(valid, np.empty(0, int))
                ],
            ),
        )
        return (
            wanted,
            probs,
            np.stack([calc(feats, c, s.y, tr, wanted) for c in ["P", "L", "M"]], axis=1),
        )

    v = np.full((N, 3), np.nan)
    for omit in [0, 1, 2, 3, 4]:
        acc = []
        rna = []
        for val in range(1, 5):
            if val == omit:
                continue
            ids1, pr, vv = predictions(omit, val)
            acc.append([roc_auc_score(s.y[ids1], r) for r in pr.T])
            rna.append([roc_auc_score(s.y[ids1], r) for r in vv.T[:2]])
        j = np.argmax(np.mean(acc, 0))
        k = np.argmax(np.mean(rna, 0))
        ii, pr, vv = predictions(omit, 0)
        v[ii] = np.column_stack([pr[:, j], vv[:, k], vv[:, -1]])
    diffs = []
    for cols, tag in [
        ([0], "Q"),
        ([1], h + "V"),
        ([0, 1], "Q+" + h + "V"),
        ([2], h + "M"),
        ([0, 2], "Q+" + h + "M"),
    ]:
        b = s.tr
        expected = stack(v[b][:, cols], s.y[b], v[s.test][:, cols], groups[b], s.fold[b], s.fold[b])
        diffs.append(float(np.max(abs(new[tag].to_numpy() - expected))))
    assert max(diffs) < 1e-8, diffs
    print(s.key, "maximum absolute error", max(diffs), flush=True)
    return dict(
        context=cell,
        endpoint=ep,
        outer=o,
        **dict(zip(["Q", "V", "Q_plus_V", "M", "Q_plus_M"], diffs)),
    )


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4, maxtasksperchild=10) as pool:
        result = pool.starmap(
            validate, [(c, e, i) for c in cells for e in eps for i in range(1, 6)]
        )
    frame = pd.DataFrame(result)
    assert len(frame) == 60
    frame.to_csv(W / "validation/rebuilt_core.tsv", sep="\t", index=False)
    print("Verified", len(frame), float(frame.iloc[:, 3:].max().max()))
