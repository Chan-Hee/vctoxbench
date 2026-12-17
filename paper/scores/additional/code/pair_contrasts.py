"""Re-form the same adjacent QSAR pairs before comparing image and dose controls."""

from contrasts import joint, estimate
import pandas as pd, numpy as np, sys, hashlib
from pathlib import Path

path = Path(sys.argv[1])
adj = pd.read_table(sys.argv[2], float_precision="round_trip")


def cal(d, cols, mode, combos):
    d["tie"] = d.parent_key.map(lambda k: hashlib.sha256(k.encode("ascii")).hexdigest())
    d = d.sort_values(
        ["context", "endpoint", "outer_fold", "QS", "tie"], ascending=[1, 1, 1, 0, 1]
    ).reset_index(drop=True)
    c = d.groupby(["context", "endpoint", "outer_fold"], sort=False).cumcount()
    r = d.index[(c % 2 == 1) & (d.y != d.y.shift())]
    good = d.loc[r, "y"].to_numpy() == 1
    act = d.loc[np.where(good, r, r - 1)].reset_index(drop=True)
    neg = d.loc[np.where(good, r - 1, r)].reset_index(drop=True)
    chk = act[["context", "endpoint", "outer_fold", "parent_key"]].rename(
        columns={"parent_key": "active", "outer_fold": "fold"}
    )
    chk["inactive"] = neg.parent_key
    block = adj[adj.context.isin(d.context.unique())]
    matched = chk.merge(block, on=list(chk), validate="1:1", how="left")
    assert matched.delta_structure.notna().all() and len(matched) == len(block)
    assert abs(matched.delta_structure - act.QS + neg.QS).max() < 1.0e-9
    lv, weights = joint(d)
    common = {}
    for key, j in chk.groupby(["context", "endpoint"]).groups.items():
        w = (
            weights[:, lv.get_indexer(act.split_group[j])].astype("f8")
            * weights[:, lv.get_indexer(neg.split_group[j])]
        )
        norm = w.sum(1)
        p = np.array(
            [0.5 + 0.5 * np.sign(act.loc[j, k].values - neg.loc[j, k].values) for k in cols]
        ).T
        out = w @ p / np.where(norm > 0, norm, np.nan)[:, None]
        common[key] = dict(zip(cols, out.T))
    means = {k: np.mean([z[k] for z in common.values()], axis=0) for k in cols}
    print(mode, "n", len(matched))
    for k in cols:
        res.append([mode, len(matched), k, "accuracy", *estimate(means[k])])
    for a, b in combos:
        res.append([mode, len(matched), a, b, *estimate(means[a] - means[b])])


res = []
cal(
    pd.read_table(path / "imaging_scores.tsv.gz", float_precision="round_trip"),
    ["QS", "QS+V8", "QS+M", "QS+Image", "QS+Image+V8", "QS+Image+M"],
    "imaging",
    [
        ("QS+Image", "QS"),
        ("QS+Image+M", "QS+Image"),
        ("QS+Image+V8", "QS+Image"),
        ("QS+Image+M", "QS+Image+V8"),
    ],
)
if (path / "dose_models.tsv.gz").is_file():
    cal(
        pd.read_table(path / "dose_models.tsv.gz", float_precision="round_trip"),
        ["QS", "M_Lower", "M_High", "M_All", "V8_Lower", "V8_High", "V8_All"],
        "dose",
        [
            ("M_High", "M_Lower"),
            ("V8_High", "V8_Lower"),
            ("M_High", "V8_High"),
            ("M_Lower", "V8_Lower"),
        ],
    )
out = pd.DataFrame(
    res,
    columns=["analysis", "pairs", "arm", "reference", "estimate", "lower", "upper", "valid"],
)
out.to_csv(path / "pair_contrasts.tsv", sep="\t", index=False)
print(out.round(5).to_string(index=False))
