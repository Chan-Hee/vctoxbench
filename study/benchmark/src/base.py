"""Shared compound indices for the locked study. Every matrix uses the full master index unless explicitly limited."""

import numpy as np, pandas as pd, os, hashlib, json, sys
from functools import lru_cache
from pathlib import Path

W = Path(__file__).resolve().parents[1]
P = Path(os.environ.get("PR", W / "upstream"))
MS = Path(os.environ.get("MS", W / "study"))
DD = Path(os.environ.get("DD", W / "design"))
A = MS / "analysis"
C = MS / "cache_inputs"
sys.path.append(str(A))
from assemble import read_panel, sha, ranked_delta

cfg = json.loads((W / "src/protocol.json").read_text())
seeds = cfg["fit"]["seeds"]
eps = cfg["primary"]
cells = list(cfg["settings"])
f = read_panel()
ids = f.parent_key.to_numpy(str)
N = len(f)
index = pd.Index(ids)


def pos(ss):
    ix = index.get_indexer(ss)
    if ix.min() < 0:
        raise ValueError("unknown parent")
    return ix


def put(ix, x, dtype=np.float32):
    assert len(np.unique(ix)) == len(ix)
    a = np.full((N, *x.shape[1:]), np.nan, dtype=dtype)
    a[ix] = x
    return a


def save_npz(p, **kw):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp." + str(os.getpid()) + ".npz")
    np.savez(t, **kw)
    t.replace(p)


def save_json(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp." + str(os.getpid()) + ".json")
    t.write_text(
        json.dumps(
            x,
            allow_nan=False,
            default=lambda z: z.tolist() if isinstance(z, np.ndarray) else z.item(),
        )
        + "\n"
    )
    t.replace(p)


coverage = pd.read_table(A / "checks/tier_eligibility.tsv")
assert np.array_equal(coverage.parent_key, ids)
with np.load(C / "chemical.npz") as a:
    assert np.array_equal(a["ids"], ids)
    fp = a["morgan"]
    desc = a["descriptors"]
groups = pd.factorize(f.split_group)[0]
assert len(np.unique(groups)) == 5391
foldnames = ["outer_fold"] + [f"inner_{i}" for i in range(1, 6)]
folds = f[foldnames].values.astype(int)
big = np.argmax(np.bincount(groups))
assert (groups == big).sum() == 1975
repeats = ["fp", "r1", "r2", "r3"]
xprep = ["xp" + str(r) + c for r in [1, 2, 3] for c in ["HepaRG", "MCF7"]]
fixedrep = ["r" + str(r) + c for r in [1, 2, 3] for c in ["tsg", "exact"]]


def fixed_support(c):
    return c[2:] if c in fixedrep else c


repeatsets = [rep + c for rep in repeats for c in ["HepaRG", "MCF7", "both"]]


@lru_cache(maxsize=6)
def altpanel(code):
    t = (
        pd.read_table(W / "validation" / ("alternative_" + code + ".tsv"))
        .set_index("parent_key")
        .loc[ids]
    )
    assert t.index.is_unique and t.groupby("split_group")[foldnames].nunique().max().max() == 1
    return t


def foldtable(cohort):
    if cohort in repeatsets + fixedrep:
        return altpanel(cohort[:2])[foldnames].to_numpy(int)
    if cohort in xprep:
        r = cohort[2]
        z = (
            pd.read_table(W / "raw/xpert" / ("inner_r" + r + ".tsv"))
            .set_index("parent_key")
            .loc[ids, foldnames]
            .to_numpy(int)
        )
        ref = altpanel("r" + r)[foldnames].to_numpy(int)
        assert np.array_equal(z[:, 0], ref[:, 0]) and np.array_equal(z == 0, ref == 0)
        return z
    if cohort.startswith("xp"):
        z = (
            pd.read_table(W / "raw/xpert/inner.tsv")
            .set_index("parent_key")
            .loc[ids, foldnames]
            .to_numpy(int)
        )
        assert np.array_equal(z[:, 0], folds[:, 0]) and np.array_equal(z == 0, folds == 0)
        return z
    if cohort.startswith("omit"):
        x = pd.read_table(DD / "validation/sensitivity_folds.tsv").set_index("parent_key")
        assert len(x) == N - (groups == big).sum()
        z = x.reindex(ids)[foldnames].fillna(-1).to_numpy(dtype=int)
        assert ((z[:, 0] < 0) == (groups == big)).all()
        return z
    return folds


def cohort_mask(cohort, ep=None):
    key = cohort[2:] if cohort in repeatsets + fixedrep else cohort
    if key in xprep:
        key = "xp" + key[3:]
    for prefix in ["omit", "ncats"]:
        if key.startswith(prefix):
            key = key[len(prefix) :]
    if key.startswith("rep") and key[3:] in cells:
        eligible = pd.read_table(W / "validation" / ("rep_" + key[3:] + ".tsv"))
        v = index.isin(eligible[eligible.replicated].parent_key)
        assert v.sum() == (1155 if key[3:] == "HepaRG" else 1617)
    elif key.startswith("clean") and key[5:] in cells:
        v = (coverage[key[5:]].values == 1) & (f.smiles_count.values == 1)
        assert v.sum() == (969 if key[5:] == "HepaRG" else 1289)
    elif key == "screening":
        v = f.any_primary.values == 1
    elif key == "graphscreening":
        v = (f.any_primary.values == 1) & (ids != "NSQLIUXCMFBZME")
        assert v.sum() == 11219
    elif key in ("HepaRG", "MCF7", "both"):
        v = coverage[key].values == 1
    elif key.startswith("xp"):
        v = index.isin(pd.read_table(W / "raw/xpert" / (key[2:] + ".tsv")).parent_key)
        assert v.sum() == {"xpHepaRG": 189, "xpMCF7": 261}[key]
    elif key == "tsg":
        v = index.isin(pd.read_table(W / "raw/tsg/rows.tsv").parent_key)
        assert v.sum() == 198
    elif key == "exact":
        v = index.isin(pd.read_table(W / "raw/exact_HepaRG.tsv").parent_key)
        assert v.sum() == 1000
    elif key == "lowMCF7":
        a = pd.read_table(MS / "cache_rna/MCF7/profiles.tsv")
        n = (
            a[a.dose_level.isin([4, 6])]
            .groupby(["parent_key", "epa_sample_id"])
            .dose_level.nunique()
        )
        v = index.isin(n[n == 2].index.get_level_values(0))
        assert v.sum() == 1651 and np.all(v[coverage.MCF7 == 1])
    else:
        raise ValueError(key)
    if cohort.startswith("omit"):
        v &= groups != big
    if ep:
        v &= f[ep].notna().to_numpy()
        if cohort.startswith("ncats"):
            match = pd.read_table(W / "validation/ncats_mask.tsv").set_index("parent_key")
            if ep in match:
                v &= match.loc[ids, ep].eq(1).to_numpy()
    return v


class Split:
    def __init__(self, cohort, ep, i):
        self.cohort = cohort
        self.ep = ep
        self.i = i
        self.key = f"{cohort}_{ep}_{i}"
        self.fold = foldtable(cohort)[:, i]
        m = cohort_mask(cohort, ep)
        self.sel = np.flatnonzero(m)
        self.tr = np.flatnonzero(m & (self.fold > 0))
        self.y = np.full(N, -1, dtype=int)
        if ep:
            self.y[self.tr] = f.iloc[self.tr][ep].values.astype(int)
        if cohort.endswith("screening"):
            m &= f.screening.values == 1
        self.test = np.flatnonzero(m & (self.fold == 0))
        self.blocks = {j: self.tr[self.fold[self.tr] == j] for j in range(1, 5)}
        if ep:
            assert all(len(np.unique(self.y[b])) == 2 for b in self.blocks.values()), self.key
        assert len(self.tr) and len(self.test) and self.y[self.test].max() == -1
        for j in [1, 2, 3, 4]:
            assert not np.intersect1d(
                groups[self.blocks[j]], groups[np.r_[self.test, self.tr[self.fold[self.tr] != j]]]
            ).size
        assert self.fold[self.sel].min() >= 0

    def parts(self, excluded):
        a = np.setdiff1d(self.tr, self.tr[np.isin(self.fold[self.tr], excluded)])
        b = np.sort(np.concatenate([self.blocks[j] for j in excluded])) if excluded else self.test
        assert len(a) and len(b) and not np.intersect1d(groups[a], groups[b]).size
        return a, b


if __name__ == "__main__":
    for cohort in [
        "HepaRG",
        "MCF7",
        "both",
        "screening",
        "omitHepaRG",
        "omitMCF7",
        "omitboth",
        "ncatsHepaRG",
        "ncatsMCF7",
        "lowMCF7",
    ]:
        for ep in eps:
            alltest = np.concatenate([Split(cohort, ep, i).test for i in range(1, 6)])
            assert len(np.unique(alltest)) == len(alltest)
            print(cohort, ep, len(alltest), int(f.iloc[alltest][ep].sum()))
