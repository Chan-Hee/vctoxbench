"""Construct two-dose MCF-7 sensitivity cohorts. The same stock must pass levels 4 and 6."""

from base import *
from pack_profiles import reduce_rows

src = MS / "cache_rna/MCF7"
meta = pd.read_table(src / "profiles.tsv")
lm = pd.read_table(A / "rna/landmark_map.tsv")
keep = lm.both_observed.astype(str).str.lower().isin(["1", "true"])
with np.load(src / "landmarks.npz", allow_pickle=False) as z:
    assert (z["row_id"] == meta.row_id.values).all()
    delta = z["delta"][:, keep].copy()
    genes = z["genes"][keep].astype(str)
    assert np.isfinite(delta).all()
x = meta[meta.dose_level.isin([4, 6])].copy()
q = x.loc[x.groupby(["parent_key", "epa_sample_id"]).dose_level.transform("nunique").eq(2)].copy()
q = q.merge(f[["parent_key", "smiles"]], on="parent_key", validate="many_to_one")
cols = ["parent_key", "epa_sample_id", "dose_level", "cell", "exposure_h", "dose_uM", "smiles"]
q = q.sort_values(cols[:3]).reset_index(drop=True)
q["seed"] = 20261214 + np.arange(len(q)) * 8
q[cols + ["seed"]].to_csv(W / "raw/low_MCF7.tsv", sep="\t", index=False)
keys, z = reduce_rows(q, delta[q.row_id.values], [4, 6])
signed = ranked_delta(z)
assert len(keys) == 1651 and np.array_equal(ids[cohort_mask("lowMCF7")], keys)
save_npz(
    W / "profiles/low_measure.npz",
    ids=keys,
    levels=[4, 6],
    genes=genes,
    delta=z,
    signed_rank=signed,
    M=signed.mean(1),
)
base = pd.read_table(C / "matched_MCF7.tsv")
assert set(base.parent_key) <= set(q.parent_key)
before = set(zip(base.parent_key, base.epa_sample_id))
after = set(zip(q.parent_key, q.epa_sample_id))
print(len(before), len(after), len(after - before))
assert before <= after
pf = f.parent_key[cohort_mask("lowMCF7") & ~cohort_mask("MCF7")]
assert len(pf) == 30
print(f[f.parent_key.isin(pf)][eps].agg(["sum", "count"]))
