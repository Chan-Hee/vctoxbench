"""Assemble dose-resolved, parent-aligned inputs; never fit a prediction model."""

from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, Descriptors
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

D = Path(__file__).resolve().parent
CONFIG = json.loads((D / "protocol.json").read_text())
CACHE = D.parent / "cache_inputs"
COLS = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumAromaticRings",
    "NumHeteroatoms",
    "NumSaturatedRings",
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_panel():
    manifest = json.loads((D / "panel/manifest.json").read_text())
    for f in ["compounds.tsv", "folds.tsv", "samples.tsv"]:
        check(sha(D / "panel" / f) == manifest["files_sha256"][f], f + " changed")
    df = pd.read_table(D / "panel/compounds.tsv", keep_default_na=False, na_values=[""])
    check(df.parent_key.is_unique and df.parent_key.notna().all(), "ambiguous compound")
    for f in range(1, 6):
        col = "inner_" + str(f)
        check((df[col].eq(0) == df.outer_fold.eq(f)).all(), "outer leakage")
        check(set(df[col]) == set(range(5)), "inner imbalance")
        check(df.groupby("split_group")[col].nunique().max() == 1, "inner leakage")
    check(df.groupby("split_group").outer_fold.nunique().max() == 1, "scaffold overlap")
    return df


def ranked_delta(x):
    """Signed percentile of absolute change, averaged ranks for ties."""
    check(np.isfinite(x).all(), "resolve gene missingness before ranking")
    return (np.sign(x) * rankdata(np.abs(x), axis=-1, method="average") / x.shape[-1]).astype("f4")


def chemical_features(df):
    f = CONFIG["features"]
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=f["radius"], fpSize=f["bits"], includeChirality=f["chirality"]
    )
    fp = np.empty((len(df), f["bits"]), dtype=np.uint8)
    desc = np.empty((len(df), len(COLS)), dtype=np.float64)
    for i, s in enumerate(df.smiles):
        mol = Chem.MolFromSmiles(s)
        check(mol is not None and mol.GetNumAtoms() > 0, "empty molecule " + str(i))
        fp[i] = gen.GetFingerprintAsNumPy(mol)
        desc[i] = [getattr(Descriptors, c)(mol) for c in COLS]
    check(np.isfinite(desc).all(), "nonfinite descriptors")
    np.savez_compressed(
        CACHE / "chemical.npz",
        ids=df.parent_key.to_numpy(dtype=str),
        morgan=fp,
        descriptors=desc,
        names=COLS,
    )
    return {"morgan": list(fp.shape), "descriptors": list(desc.shape)}


def profiles(df, cell):
    path = D.parent / "cache_rna" / cell
    meta = pd.read_table(path / "profiles.tsv")
    lm = pd.read_table(D / "rna/landmark_map.tsv")
    ix = lm.both_observed.astype(str).str.lower().isin(["true", "1"]).values
    with np.load(path / "landmarks.npz", allow_pickle=False) as arr:
        check(np.array_equal(meta.row_id.values, arr["row_id"]), cell + " row mismatch")
        check(
            np.array_equal(arr["genes"].astype(str), lm.gene_symbol.astype(str)),
            cell + " gene order mismatch",
        )
        genes = arr["genes"][ix].astype(str)
        delta = arr["delta"][:, ix]
        mask = arr["observed_mask"][:, ix]
        check(mask.all() and np.isfinite(delta).all(), cell + " missing direct observations")
    check(len(np.unique(genes)) == len(genes), "gene duplication")
    check(meta.parent_key.isin(df.parent_key).all(), "chemical mismatch")
    check(meta.exposure_h.eq(CONFIG["settings"][cell]["hours"]).all(), "time mismatch")
    tiers = CONFIG["nominal_levels"]

    def aggregate(minrep):
        work = meta.loc[meta.dose_level.isin(tiers) & (meta.n_replicates >= minrep)].copy()
        # Weight duplicate samples equally at each nominal level, then give each level 1/3.
        sample_keys = ["parent_key", "epa_sample_id"]
        ok = work.groupby(sample_keys).dose_level.transform("nunique").eq(len(tiers))
        work = work.loc[ok].copy()
        counters = work.groupby(["parent_key", "dose_level"]).size()
        return work, counters

    work, counters = aggregate(1)
    ids = np.array(sorted(work.parent_key.unique()), dtype=str)
    a = np.zeros((len(ids), len(tiers), len(genes)), dtype="f4")
    doses = np.zeros((len(ids), len(tiers)), dtype="f8")
    n = np.zeros_like(doses, dtype=int)
    for (p, l), g in work.groupby(["parent_key", "dose_level"]):
        i, j = np.searchsorted(ids, p), tiers.index(int(l))
        a[i, j] = delta[g.row_id.to_numpy()].mean(axis=0)
        doses[i, j] = np.exp(np.log(g.dose_uM).mean())
        n[i, j] = len(g)
    check(n.min() > 0, "tier absent")
    ranks = ranked_delta(a)
    np.savez_compressed(
        CACHE / (cell + ".npz"),
        ids=ids,
        genes=genes,
        levels=tiers,
        dose_uM=doses,
        n_samples=n,
        delta=a,
        signed_rank=ranks,
        M=ranks.mean(1),
    )
    work.to_csv(CACHE / (cell + "_records.tsv"), sep="\t", index=False)
    return set(ids), {
        "parents": len(ids),
        "n_direct_genes": len(genes),
        "profiles": len(work),
        "parents_min_two_replicates": int(aggregate(2)[0].parent_key.nunique()),
        "levels": tiers,
        "median_uM": np.median(doses, axis=0).tolist(),
        "source_sha256": sha(path / "landmarks.npz"),
    }


def main():
    CACHE.mkdir(exist_ok=True)
    out = D / "checks"
    out.mkdir(exist_ok=True)
    df = read_panel()
    stats = {
        "protocol_sha256": sha(D / "protocol.json"),
        "folds_sha256": sha(D / "panel/folds.tsv"),
        "chemical": chemical_features(df),
        "n_parent": len(df),
    }
    subsets = {}
    for name in CONFIG["settings"]:
        subsets[name], stats[name] = profiles(df, name)
    subsets.update(
        {
            "both": subsets["HepaRG"] & subsets["MCF7"],
            "either": subsets["HepaRG"] | subsets["MCF7"],
            "screening": set(df.loc[df.screening.eq(1), "parent_key"]),
        }
    )
    check(subsets["either"].isdisjoint(subsets["screening"]), "screening overlap")
    flags = df[["parent_key", "outer_fold"]].copy()
    rows = []
    for ctx, keys in subsets.items():
        flag = df.parent_key.isin(keys)
        flags[ctx] = flag.astype("int8")
        for ep in CONFIG["primary"]:
            y = df.loc[flag & df[ep].notna(), [ep, "outer_fold"]]
            p = y.groupby("outer_fold")[ep].sum().reindex(range(1, 6), fill_value=0)
            rows.append([ctx, ep, len(keys), len(y), int(y[ep].sum()), *p.astype(int)])
    pd.DataFrame(
        rows,
        columns=[
            "context",
            "endpoint",
            "parents",
            "n",
            "positive",
            "pos_f1",
            "pos_f2",
            "pos_f3",
            "pos_f4",
            "pos_f5",
        ],
    ).to_csv(out / "tier_counts.tsv", sep="\t", index=False)
    flags.to_csv(out / "tier_eligibility.tsv", sep="\t", index=False)
    stats["artifacts"] = {p.name: sha(p) for p in sorted(CACHE.glob("*.npz"))}
    stats["sets"] = {k: len(v) for k, v in subsets.items()}
    (out / "assembly.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats["sets"]), flush=True)


if __name__ == "__main__":
    main()
