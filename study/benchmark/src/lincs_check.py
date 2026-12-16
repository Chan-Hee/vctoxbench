"""Native-platform interpretation. One context and one concentration. Restrict to genuinely plate and time-matched controls."""

from base import *
from prep_panel import identity, scaffold, rdBase
import h5py
from functools import lru_cache

D = W / "profiles/lincs"


def read_col(q, k, ix):
    g = q[k]
    if isinstance(g, h5py.Group):
        a = g["codes"][:][ix]
        return np.where(a < 0, "", g["categories"].asstr()[:][a])
    if g.dtype.kind == "O":
        return g.asstr()[:][ix]
    return g[:][ix]


@lru_cache(None)
def parent(s):
    k, v = identity(s)
    if not k:
        return ("", "")
    return k, scaffold(v, k)


def exposure():
    D.mkdir(exist_ok=True, parents=True)
    source = P / "models/Perturbed-GE-LDM/Lincs_L1000.h5ad"
    order = pd.read_table(A / "models_audit/landmark_order.tsv")
    with h5py.File(source) as fh:
        assert np.array_equal(order.ldm_gene_symbol, fh["var/_index"].asstr()[:])
        obs = fh["obs"]
        ci = obs["cell_id"]["categories"].asstr()[:].tolist().index("MCF7")
        take = (obs["cell_id"]["codes"][:] == ci) & (obs["pert_time"][:] == 6)
        control = obs["control"][:] == 1
        ix = np.flatnonzero(take & (control | (obs["pert_dose"][:] == 10.0)))
        attrs = {
            k: read_col(obs, k, ix)
            for k in [
                "rna_plate",
                "det_plate",
                "canonical_smiles",
                "dose",
                "control",
                "pert_type",
                "pert_iname",
                "index",
                "4foldcv_0",
                "SMILES",
                "pert_dose_unit",
            ]
        }
        x = pd.DataFrame(attrs)
        x["idx"] = ix
        b = x.control.eq(1)
        assert x.loc[~b, "pert_type"].eq("trt_cp").all() and x.loc[b, "pert_iname"].eq("DMSO").all()
        assert x.loc[~b, "dose"].eq(10).all()
        print("units", x.loc[~b, "pert_dose_unit"].value_counts().to_dict(), flush=True)
        x["plate"] = np.where(x.rna_plate.isin(["", "nan", "NA"]), x.det_plate, x.rna_plate)
        assert not x.plate.isin(["", "nan", "NA"]).any()
        g = x[b].groupby("plate").size()
        assert g.reindex(x.plate).min() >= 2 and x.plate.isin(g.index).all()

        # Small contiguous reads by observation rather than a dense materialization of all 883,269 profiles.
        def subset(fh):
            z = fh["X"]
            block = 4096
            arr = []
            for k in np.unique(ix // block):
                j = ix[ix // block == k]
                arr.append(z[j[0] : j[-1] + 1][j - j[0]])
            return np.concatenate(arr)

        y = subset(fh)
        assert np.isfinite(y).all()
        with h5py.File(P / "models/PRnet/dataset/Lincs_L1000.h5ad") as fhp:
            assert np.array_equal(order.prnet_gene_symbol, fhp["var/_index"].asstr()[:])
            assert np.array_equal(x["index"], fhp["obs/index"].asstr()[:][ix])
            assert np.allclose(subset(fhp), y)
    print("original records", len(x), "vehicle", int(b.sum()), "plates", len(g), flush=True)
    rng = np.random.default_rng(102025)
    ma = {}
    mb = {}
    mm = {}
    for plate, rows in x[b].groupby("plate", sort=True):
        a, c = np.array_split(rng.permutation(rows.index.values), 2)
        assert len(a) > 0 and len(c) > 0 and not np.intersect1d(a, c).size
        ma[plate] = y[a].mean(0)
        mb[plate] = y[c].mean(0)
        mm[plate] = y[rows.index].mean(0)
    fixed = np.median(y[b], axis=0)
    z = x[~b].copy()
    with rdBase.BlockLogs():
        idx = [parent(q) for q in z.canonical_smiles]
    z["parent_key"] = [q[0] for q in idx]
    z["scaffold"] = [q[1] for q in idx]
    lost = (z.parent_key == "").sum()
    z = z[z.parent_key != ""].copy()
    u = (
        z.groupby("parent_key", sort=True)
        .agg(
            smiles=("canonical_smiles", "first"),
            scaffold=("scaffold", "first"),
            records=("idx", "size"),
            plates=("plate", "nunique"),
            n_structure=("canonical_smiles", "nunique"),
            split=("4foldcv_0", "first"),
        )
        .reset_index()
    )
    for k in ["PRnet", "LDM"]:
        roster = pd.read_table(P / f"outputs/models/{k}_training_structures.tsv")
        with rdBase.BlockLogs():
            known = set(parent(str(q))[0] for q in roster.smiles[roster.in_training_split])
        u[k + "_listed"] = u.parent_key.isin(known)
    mapping = pd.Index(u.parent_key).get_indexer(z.parent_key)
    assert np.all(mapping >= 0)
    # Use a single representative SMILES for each parent in both baseline conditions.
    # Compare a different parent at each target but retain the vehicle and the latent noise.
    p = rng.permutation(len(u))
    q = np.zeros(len(u), int)
    q[p] = np.roll(p, 1)
    assert (q != np.arange(len(q))).all()
    u["permutation"] = q
    u["fold"] = np.array(
        [int(hashlib.sha256(v.encode()).hexdigest()[:10], 16) % 5 + 1 for v in u.parent_key]
    )
    kept = order.both_observed.to_numpy(dtype=bool)
    src = np.stack([ma[n] for n in z.plate])
    alt = np.stack([mb[n] for n in z.plate])
    whole = np.stack([mm[n] for n in z.plate])
    save_npz(
        D / "series.npz",
        genes=order.prnet_gene_symbol.to_numpy(str),
        keep=kept,
        rows=z.idx.to_numpy(),
        mapping=mapping,
        A=src,
        B=alt,
        matched=whole,
        fixed=fixed,
        post=y[z.index],
        parent_key=u.parent_key.to_numpy(str),
    )
    u.to_csv(D / "parents.tsv", sep="\t", index=False)
    z.to_csv(D / "records.tsv", sep="\t", index=False)
    summary = dict(
        eligible_wells=int((~b).sum()),
        retained_wells=len(z),
        excluded=lost,
        parents=len(u),
        n_plates=len(g),
        vehicle=int(b.sum()),
        missing_PR=int((~u.PRnet_listed).sum()),
        missing_LDM=int((~u.LDM_listed).sum()),
        median_controls=float(g.median()),
        sources_equal=True,
    )
    save_json(W / "validation/lincs_native.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    exposure()
