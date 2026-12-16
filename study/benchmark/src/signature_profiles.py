"""Scores for non-overlapping landmark and complement genes, across matched doses.
The ordering of genes and compounds is checked for each matrix. No assay labels are used.
"""

from gene_sets import *
from matrices import gen, fixed, short, getmat, root
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
import multiprocessing as mp


def edges(limit=500):
    return V / f"signature_coverage_{limit}.tsv"


def path(cell, limit=500):
    return V / f"signatures_{cell}_{limit}.npz"


def split_path(cell):
    return V / f"signatures_plate_{cell}.npz"


def permutations(n=100):
    rng = np.random.default_rng(111476)
    return np.array([np.arange(969)] + [rng.permutation(969) for j in range(n)])


@lru_cache(maxsize=None)
def axes():
    genes = pd.read_table(A / "rna/common_genes.tsv")
    lm = (
        pd.read_table(A / "rna/landmark_map.tsv")
        .query("both_observed")
        .sort_values("model_gene_index")
    )
    land = pd.Index(genes.hgnc_id).get_indexer(lm.hgnc_id)
    non = np.setdiff1d(np.arange(len(genes)), land)
    assert len(non) == 17948 and len(land) == len(set(land)) == 969 and land.min() >= 0
    return genes, lm, dict(M=land, Comp=non, Whole=np.arange(len(genes)))


@lru_cache(maxsize=None)
def members(limit):
    g, t = panel(limit)
    info = t.loc[t.eligible].reset_index(drop=True)
    return g, info


@lru_cache(maxsize=None)
def design(space, limit=500):
    genes, lm, picks = axes()
    loc = pd.Index(genes.hgnc_id.iloc[picks[space]])
    n = len(loc)
    g, info = members(limit)
    A = np.zeros((n, len(info)), dtype=np.float64)
    scale = np.zeros(len(info))
    for r in info.itertuples():
        q = g[(g.signature == r.signature) & (g.collection == r.collection)]
        ix = loc.get_indexer(q.hgnc_id)
        use = ix >= 0
        m = int(use.sum())
        expected = {"M": r.landmarks, "Comp": r.complement, "Whole": r.shared_genes}
        assert m == expected[space] and 5 <= m < n
        val = q.weight.to_numpy()[use]
        A[ix[use], r.Index] = val
        if r.collection == "Hallmark":
            assert (val == 1).all()
            scale[r.Index] = 1 / (m * (n - m))
        else:
            scale[r.Index] = 1 / (n * np.linalg.norm(val))
    return csr_matrix(A.T), scale


def project(ranks, space, limit=500):
    mat, scale = design(space, limit)
    n = ranks.shape[-1]
    assert n == mat.shape[1]
    z = (mat @ ranks.reshape(-1, n).T).T * scale
    return z.reshape(*ranks.shape[:-1], len(scale))


def centered(x):
    assert np.isfinite(x).all()
    return rankdata(x, axis=-1, method="average") - (x.shape[-1] + 1) / 2


def score(x, space="M", limit=500):
    return project(centered(x), space, limit)


def observed(cell, ix, delta, picks, limits, tables):
    genes, lm, _ = axes()
    with np.load(root / f"whole/{cell}.npz") as z:
        assert np.array_equal(pos(z["ids"]), ix) and np.array_equal(genes.symbol, z["genes"])
        raw = z["delta"]
    # The broad matrix uses float64 summation and the narrow matrix uses float32.
    diff = np.abs(raw[:, :, picks["M"]] - delta)
    with np.load(C / f"{cell}.npz") as z:
        assert np.all(z["n_samples"][np.any(diff != 0, axis=2)] >= 3)
    assert diff.max() <= np.finfo("f4").eps
    q0 = diff.any(2)
    if q0.any():
        assert np.array_equal(ranked_delta(raw[:, :, picks["M"]][q0]), ranked_delta(delta[q0]))
    print(cell, "maximum landmark discrepancy before ranking", diff.max(), flush=True)
    for tag in ["Comp", "Whole"]:
        for a in tables.values():
            n = len(a["names"])
            a["X_" + tag] = np.empty((len(ix), n))
            a["D_" + tag] = np.empty((len(ix), 3, n))
        for u in np.array_split(np.arange(len(ix)), 1 + len(ix) // 44):
            d = ranked_delta(np.ascontiguousarray(raw[u][:, :, picks[tag]]))
            q = centered(d.mean(1))
            dose = centered(d)
            for l, a in tables.items():
                a["X_" + tag][u] = project(q, tag, l)
                a["D_" + tag][u] = project(dose, tag, l)
        print(cell, tag, "aligned", flush=True)


def predicted(cell, tag, ix):
    from readout import trained
    from controls import control_file

    if tag in fixed:
        ii, a = gen("matched", cell, tag)
        assert np.array_equal(ii, ix)
        return ranked_delta(a)
    acc = None
    for o in range(1, 6):
        choose = folds[ix, 0] == o
        ii = ix[choose]
        if tag in ["kNN", "Ridge", "Mean"]:
            with np.load(control_file(cell, o, ())) as z:
                assert np.array_equal(z["mol"], ii) and np.all(folds[z["train"], 0] != o)
                pred = z[{"Mean": "rmean", "kNN": "rnn", "Ridge": "rridge"}[tag]]
                if pred.ndim == 2:
                    pred = np.broadcast_to(pred, (len(ii), *pred.shape))
                pred = ranked_delta(pred)
        else:
            with np.load(W / "rna" / "main" / trained[tag] / str(o) / "x" / "response.npz") as z:
                v = z["ctx"] == cells.index(cell)
                assert np.array_equal(z["mol"][v], ii)
                pred = z["mean"][v]
        if acc is None:
            acc = np.full((len(ix), *pred.shape[1:]), np.nan, dtype=pred.dtype)
        acc[choose] = pred
    assert np.isfinite(acc).all()
    return acc


def calculate(cell):
    from readout import trained

    genes, lm, picks = axes()
    h = short[cell]
    with np.load(C / f"{cell}.npz") as z:
        ix = pos(z["ids"])
        assert np.array_equal(ix, np.flatnonzero(cohort_mask(cell)))
        assert np.array_equal(lm.gene_symbol, z["genes"])
        m = z["signed_rank"]
        assert np.array_equal(m, ranked_delta(z["delta"]))
        delta = z["delta"]
        dose = z["dose_uM"]
    limits = (500, 1000)
    tables = {}
    for lim in limits:
        _, info = members(lim)
        assert len(info) == (62 if lim == 500 else 63)
        tables[lim] = dict(
            index=ix,
            names=info.signature.to_numpy(str),
            collection=info.collection.to_numpy(str),
            dose=dose,
        )
    with np.load(root / f"xpert/{cell}.npz") as z:
        u = pos(z["ids"])
        assert np.array_equal(u, np.flatnonzero(cohort_mask("xp" + cell))) and np.array_equal(
            z["genes"], lm.gene_symbol
        )
        for lim, a in tables.items():
            a["xp_index"] = u
            a["xp_score"] = score(ranked_delta(z["delta"]).mean(1), "M", lim)
            jj, x = getmat(h + "XP", expand=False)
            assert np.array_equal(u, jj) and np.array_equal(a["xp_score"], score(x, "M", lim))
    for tag in ["M", "Mean", "kNN", "Ridge", *fixed, *trained]:
        r = m if tag == "M" else predicted(cell, tag, ix)
        x = r.mean(1) if r.ndim == 3 else r
        if tag in ["M", *fixed]:
            ii, s = getmat(h + tag, expand=False)
            assert np.array_equal(ix, ii) and np.array_equal(s, x)
        q = centered(x)
        d = centered(r) if r.ndim == 3 else None
        for lim, a in tables.items():
            a["X_" + tag] = project(q, "M", lim)
            if d is not None:
                a["D_" + tag] = project(d, "M", lim)
        print(cell, tag, x.shape, flush=True)
    observed(cell, ix, delta, picks, limits, tables)
    for lim, a in tables.items():
        for key, value in a.items():
            if key not in ["names", "collection"]:
                assert np.isfinite(value).all()
        save_npz(path(cell, lim), **a)
        print(cell, lim, len(a), "fields", flush=True)


def physical(cell, ix, land, delta):
    """Called after reassembling three cultures identified by plate and parent."""
    from replicate_budget import folder

    _, _, picks = axes()
    assert np.array_equal(land, picks["M"])
    assert np.array_equal(ix, np.load(folder / f"{cell}_index.npy"))
    _, info = members(500)
    a = dict(index=ix, names=info.signature.to_numpy(str), collection=info.collection.to_numpy(str))
    for j in range(3):
        duo = "".join(str(k + 1) for k in range(3) if k != j)
        q = np.load(folder / f"{cell}_M_{duo}.npy")
        single = np.load(folder / f"{cell}_M_{j + 1}.npy")
        a["X_" + duo] = score(q)
        a["X_" + str(j + 1)] = score(single)
        out = np.empty_like(a["X_" + duo])
        for part in np.array_split(np.arange(len(ix)), 1 + len(ix) // 44):
            rows = (part[:, None] * 3 + np.arange(3)).ravel()
            y = delta(rows, [j])
            assert np.array_equal(ranked_delta(y[:, :, land]).mean(1), single[part])
            assert np.array_equal(
                ranked_delta(delta(rows, [k for k in range(3) if k != j])[:, :, land]).mean(1),
                q[part],
            )
            out[part] = score(ranked_delta(y[:, :, picks["Comp"]]).mean(1), "Comp")
        a["Ref_" + str(j + 1)] = out
        print(cell, duo, "vs", j + 1, "validated all exposures", flush=True)
    save_npz(split_path(cell), **a)


def block_table(cell):
    from replicate_budget import folder

    q = pd.read_table(folder / (cell + "_sources.tsv")).query("dose_level==4").copy()
    u = pos(q.parent_key)
    assert np.array_equal(u, np.load(folder / (cell + "_index.npy")))
    q["plates"] = q.plate_ids.map(lambda s: "|".join(sorted(s.split(";"))))
    q["fold"] = folds[u, 0]
    q["block"] = pd.factorize(pd.MultiIndex.from_frame(q[["plates", "fold"]]), sort=True)[0]
    q[["parent_key", "plates", "fold", "block"]].to_csv(
        V / f"sig_blocks_{cell}.tsv", sep="\t", index=False
    )


def resolve(cell):
    from replicate_budget import prepare

    prepare(cell, split=True)
    block_table(cell)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plates", action="store_true")
    p.add_argument("--scores", action="store_true")
    args = p.parse_args()
    for lim in (500, 1000):
        _, t = panel(lim)
        t.to_csv(edges(lim), sep="\t", index=False)
    with mp.Pool(2) as pool:
        if args.scores:
            pool.map(calculate, cells)
        if args.plates:
            pool.map(resolve, cells)
