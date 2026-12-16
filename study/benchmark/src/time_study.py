"""MCF-7 medium-by-duration diagnostic in the pilot experiment. No compound selected by its response.
The published reference compounds, untreated samples, and exogenous RNA standards are not part of the test panel.
"""

from time_meta import *
from scipy.stats import rankdata
from itertools import combinations

out = W / "profiles/time"
out.mkdir(parents=True, exist_ok=True)


def load_counts():
    q = D / "filtered_counts.npz"
    if q.exists():
        return
    f1 = pd.read_csv(D / "GSE162855_httr_mcf7_pilot_count_data.csv.gz", low_memory=False)
    f2 = pd.read_csv(D / "GSE249377_mcf7_pilot_counts_2.csv.gz", index_col=0, low_memory=False)
    info = pd.read_csv(D / "GSE162855_hWTv1_mcf7_probes.csv.gz").set_index("Probe_Name")
    sel = info[info.Probe_Flag.eq("OK")].index
    genes = sel.intersection(f2.index).intersection(f1.columns)
    print("probe overlap", len(genes), len(f2), len(sel), f1.shape, flush=True)
    assert len(genes) >= 20000 and genes.is_unique
    a = f1.set_index("sample_id")[genes]
    b = f2.loc[genes].T
    lib = pd.concat([a, b], axis=0)
    assert lib.index.is_unique and not lib.isna().any().any() and lib.min().min() >= 0
    sam = pd.read_table(D / "samples.tsv")
    sam = sam.set_index("id").loc[lib.index]
    sam["stock"] = sam.epa_sample_id.notna()
    sam["vehicle"] = sam.treatment.str.contains("vehicle control")
    assert not (sam.stock & sam.vehicle).any()
    flags = f1.set_index("sample_id").qc_flag.reindex(sam.index)
    assert flags[sam.study.eq("GSE162855")].notna().all()
    sam["flag"] = flags.fillna("not_reported")
    sam["total"] = lib.sum(1)
    sam["detected"] = lib.gt(0).sum(1)
    sam["qc"] = sam.total.ge(100000) & sam.detected.ge(5000) & sam.flag.isin(["OK", "not_reported"])
    print(
        "library summary",
        sam.groupby(["study", "stock", "vehicle"])["qc"].agg(["size", "sum"]).to_string(),
        flush=True,
    )
    print("vehicle counts", sam[sam.vehicle].groupby("plate").qc.sum().value_counts(), flush=True)
    assert sam[sam.vehicle].groupby("plate").qc.sum().min() >= 2
    v = sam.qc & (sam.stock | sam.vehicle)
    lib = lib.loc[v]
    # The probe labels contain an exact original HGNC symbol followed by the numeric probe ID.
    stripped = pd.Index([s.rsplit("_", 1)[0] for s in genes])
    print(
        "symbols matching manifest",
        np.mean(info.loc[genes, "Gene_Symbol"].values == stripped),
        flush=True,
    )
    lib.columns = stripped
    lib = lib.T.groupby(level=0, sort=True).sum().T
    db = pd.read_table(A / "rna/MCF7_symbol_map.tsv").set_index("original_symbol")
    gene = db.reindex(lib.columns)
    use = gene.keep.fillna(False).astype(bool) & gene.hgnc_id.notna()
    raw = lib.to_numpy(dtype="f8")
    vehicle = sam.loc[lib.index].vehicle.to_numpy()
    keep = np.all(raw[vehicle] > 0, axis=0)
    ref = np.exp(np.log(raw[vehicle][:, keep]).mean(0))
    fac = np.median(raw[:, keep] / ref, axis=1)
    print("size factors", keep.sum(), (fac <= 0).sum(), flush=True)
    assert np.isfinite(fac).all() and fac[vehicle].min() > 0
    sam.loc[lib.index, "factor"] = fac
    sam.loc[lib.index[fac <= 0], "qc"] = False
    sam["used"] = sam.qc & (sam.stock | sam.vehicle)
    sam.index.name = "id"
    sam.to_csv(D / "libraries.tsv", sep="\t")
    counts = lib.loc[fac > 0, use.values].copy()
    counts.columns = gene.hgnc_id[use]
    counts = counts.T.groupby(level=0, sort=True).sum().T
    lm = pd.read_table(A / "rna/landmark_map.tsv").query("both_observed")
    g = pd.Index(lm.hgnc_id).intersection(counts.columns)
    assert len(g) >= 875 and pd.Index(g).is_unique
    chosen = sam.loc[counts.index]
    assert chosen.used.all()
    x = np.log2(counts[g].to_numpy() / chosen.factor.to_numpy()[:, None] + 0.5)
    cv = chosen.vehicle
    veh = pd.DataFrame(x[cv], index=chosen.plate[cv]).groupby(level=0).mean()
    y = x - veh.loc[chosen.plate].values
    assert np.isfinite(y).all()
    save_npz(q, id=chosen.index.to_numpy(str), genes=g.to_numpy(str), delta=y.astype("f4"))


def load():
    q = pd.read_table(D / "libraries.tsv")
    with np.load(D / "filtered_counts.npz") as z:
        assert np.array_equal(q.loc[q.used, "id"], z["id"])
        q = q[q.used].reset_index(drop=True)
        y = z["delta"]
        genes = z["genes"]
    q["medium"] = np.where(q.media.str.contains("charcoal"), "CS", "HI")
    q["hours"] = q.time.str.replace("h", "").astype(int)
    q["group"] = q.medium + q.hours.astype(str)
    print("genes", len(genes), "test wells", q.stock.sum(), "vehicles", q.vehicle.sum(), flush=True)
    assert q.loc[q.stock, "epa_sample_id"].nunique() == 44
    return q, y, genes


def norm(x):
    z = rankdata(x, axis=-1)
    z -= z.mean(-1, keepdims=True)
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def assess(q, y, genes):
    ctx = ["HI6", "HI12", "HI24", "CS6", "CS12", "CS24"]
    x = q[q.stock & q.tier.isin([4, 6, 8])].copy()
    x.tier = x.tier.astype(int)
    x["conc_raw"] = x["conc"].astype(str).str.split(" ").str[0].astype(float)
    counts = (
        x.groupby(["epa_sample_id", "group", "tier"]).size().unstack(["group", "tier"]).fillna(0)
    )
    print("condition minimum", counts.min(1).value_counts().sort_index().to_dict(), flush=True)
    print(
        "concentration mismatch",
        x.groupby(["epa_sample_id", "tier"]).conc_raw.nunique().value_counts().to_dict(),
        flush=True,
    )
    assert x.groupby(["epa_sample_id", "tier"]).conc_raw.nunique().max() == 1
    reps = []
    individual = []
    for minrep in [1, 2]:
        ids = counts[counts.min(1) >= minrep].index
        assert len(ids) > 10
        rq = x[x.epa_sample_id.isin(ids)]
        ix = pd.MultiIndex.from_frame(rq[["group", "epa_sample_id", "tier"]])
        aligned = pd.MultiIndex.from_product([ctx, ids, [4, 6, 8]])
        mat = (
            pd.DataFrame(y[rq.index], index=ix)
            .groupby(level=[0, 1, 2])
            .mean()
            .loc[aligned]
            .to_numpy()
            .reshape(6, len(ids), 3, -1)
        )
        z = ranked_delta(mat)
        if minrep == 1:
            save_npz(
                out / "common.npz", stocks=ids.to_numpy(str), contexts=ctx, genes=genes, delta=mat
            )
        rng = np.random.default_rng(20261214)
        wei = np.asarray(
            [
                np.bincount(x, minlength=len(ids))
                for x in rng.integers(len(ids), size=(2000, len(ids)))
            ]
        )
        w = np.vstack([np.ones(len(ids)), wei])
        pair_n = w.sum(1) ** 2 - np.square(w).sum(1)
        for nm, val in zip(
            ["low", "middle", "high", "integrated"], [z[:, :, 0], z[:, :, 1], z[:, :, 2], z.mean(2)]
        ):
            vec = norm(val)
            for j, k in combinations(range(6), 2):
                kind = "time" if j // 3 == k // 3 else ("medium" if j % 3 == k % 3 else "both")
                mat = vec[j] @ vec[k].T
                row = dict(
                    kind=kind,
                    minrep=minrep,
                    level=nm,
                    n=len(ids),
                    genes=len(genes),
                    medium_a=ctx[j][:2],
                    medium_b=ctx[k][:2],
                    hours_a=int(ctx[j][2:]),
                    hours_b=int(ctx[k][2:]),
                    first=ctx[j],
                    second=ctx[k],
                )
                same = np.diag(mat)
                different = mat - np.diag(same)
                similarity = w @ same / len(ids)
                null = np.sum((w @ different) * w, axis=1) / pair_n

                def prob(z):
                    gaps = np.diag(z)[:, None] - z
                    hit = (gaps > 1e-9) + 0.5 * (np.abs(gaps) <= 1e-9)
                    np.fill_diagonal(hit, 0.0)
                    return np.sum((w @ hit) * w, axis=1) / pair_n

                for col, draws in zip(
                    ["rho", "unmatched", "specific", "id"],
                    [similarity, null, similarity - null, 0.5 * (prob(mat) + prob(mat.T))],
                ):
                    row[col] = draws[0]
                    row[col + "_lo"], row[col + "_hi"] = np.quantile(draws[1:], [0.025, 0.975])
                reps.append(row)
                for stock, r, s in zip(ids, same, different.sum(1) / (len(ids) - 1)):
                    individual.append(
                        dict(
                            minrep=minrep,
                            level=nm,
                            first=ctx[j],
                            second=ctx[k],
                            epa_sample_id=stock,
                            rho=r,
                            unmatched=s,
                        )
                    )
    full = pd.DataFrame(reps)
    pd.DataFrame(individual).to_csv(out / "parent.tsv", sep="\t", index=False)
    full.to_csv(W / "stats/time.tsv", sep="\t", index=False)
    print(
        full.query("minrep==2 and level=='integrated' and kind!='both'")[
            ["first", "second", "n", "rho", "unmatched", "specific", "id"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    load_counts()
    assess(*load())
