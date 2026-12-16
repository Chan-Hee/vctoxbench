"""Review label counts, scaffold imbalance and identical fingerprints without outcome modelling."""

from pathlib import Path
import sys, numpy as np, pandas as pd

root = Path(sys.argv[1]).resolve()
A = root / "analysis"
sys.path.insert(0, str(A))
from prep_panel import split_panel, PRIMARY
from assemble import read_panel

out = Path(__file__).resolve().parents[1] / "validation"
out.mkdir(exist_ok=True)
df = read_panel().set_index("parent_key")
m = pd.read_table(A / "checks/tier_eligibility.tsv").set_index("parent_key")
assert df.index.equals(m.index)
cols = ["outer_fold"] + ["inner_" + str(i) for i in range(1, 6)]
orig = split_panel(df)
assert (orig[cols] == df[cols]).all().all()
with np.load(root / "cache_inputs/chemical.npz") as arr:
    assert np.array_equal(arr["ids"], df.index)
    df["fp"] = [p.tobytes() for p in np.packbits(arr["morgan"], axis=1)]
counts = []
for spec in ("original", "omit_largest_group"):
    group = df.loc[m.both.eq(1), "split_group"].value_counts().idxmax()
    x = df if spec == "original" else df[df.split_group != group].copy()
    if spec != "original":
        split = split_panel(x)
        split.to_csv(out / "sensitivity_folds.tsv", sep="\t")
        x.loc[:, cols] = split.loc[:, cols]
    for ctx in ["HepaRG", "MCF7", "both", "screening"]:
        for e in PRIMARY:
            valid = x[e].notna()
            test = valid & m.loc[x.index, ctx].eq(1)
            train = valid if ctx == "screening" else test.copy()
            for f in range(1, 6):
                ev = x[test & x.outer_fold.eq(f)]
                tr = x[train & x.outer_fold.ne(f)]
                assert not set(ev.split_group) & set(tr.split_group)
                yy = (
                    tr.groupby("inner_" + str(f))[e]
                    .agg(["count", "sum"])
                    .reindex(range(1, 5), fill_value=0)
                )
                nmin = int(min(yy["sum"].min(), (yy["count"] - yy["sum"]).min()))
                counts.append(
                    [
                        spec,
                        ctx,
                        e,
                        f,
                        len(ev),
                        int(ev[e].sum()),
                        ev.split_group.nunique(),
                        int(ev.split_group.eq(group).sum()),
                        int(ev.loc[ev.split_group.eq(group), e].sum()),
                        int(ev.fp.isin(tr.fp).sum()),
                        nmin,
                    ]
                )
cc = pd.DataFrame(
    counts,
    columns=[
        "split",
        "setting",
        "endpoint",
        "outer",
        "n_test",
        "positive",
        "groups",
        "n_dominant",
        "positive_dominant",
        "fingerprint_match",
        "inner_min_class",
    ],
)
cc.to_csv(out / "split_review.tsv", sep="\t", index=False)
print(
    "Largest group",
    group,
    "full n",
    int(df.split_group.eq(group).sum()),
    "common exact DTXSID matches",
    df.loc[m.both.eq(1), "same_DTXSID"].sum(),
)
print(cc.query('setting=="both" and outer==3 and split=="original"').to_string(index=False))
print(
    cc.query('split=="original" and setting=="screening"')
    .groupby("endpoint")
    .fingerprint_match.sum()
)
print(cc.groupby(["split", "setting"])[["n_test", "groups", "inner_min_class"]].min())
print("Failed trainable inner splits", int((cc.inner_min_class == 0).sum()))
pp = pd.read_table(root / "cache_rna/MCF7/profiles.tsv")
q = pp[pp.dose_level.isin([4, 6])].groupby(["parent_key", "epa_sample_id"]).dose_level.nunique()
print("MCF7 4,6 eligible", q[q == 2].index.get_level_values(0).nunique())
