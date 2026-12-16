"""Specificity of the disjoint-gene, disjoint-culture comparison.
Use a fixed reference, assigning landmark genes only among genes in the same
joint basal-expression decile bin. The compact replay starts from correlations.
"""

from signature_profiles import *
from replicate_budget import folder
import itertools

sources = ["M2", "PR", "LDM", "DIC", "ExPO"]


def assignments():
    genes, lm, pick = axes()
    g = pd.read_table(V / "gene_panels.tsv")
    assert np.array_equal(genes.hgnc_id, g.hgnc_id)
    labels = (g.HepaRG_decile * 100 + g.MCF7_decile).values[pick["M"]]
    parts = [np.flatnonzero(labels == j) for j in np.unique(labels)]
    rng = np.random.default_rng(551107)
    mat, scale = design("M")
    q = mat.tocoo()
    order = np.arange(len(labels))
    for j in range(101):
        if j:
            for sub in parts:
                order[sub] = rng.permutation(sub)
        assert np.array_equal(labels, labels[order]) and len(np.unique(order)) == len(order)
        yield csr_matrix((q.data, (q.row, order[q.col])), shape=q.shape), scale


def correlations(ix, a, ref):
    r = np.zeros(ref.shape[0])
    total = 0

    def units(x):
        y = centered(x.T)
        z = np.linalg.norm(y, axis=-1, keepdims=True)
        return np.divide(y, z, out=np.zeros_like(y), where=z > 0)

    for b in range(1, 6):
        ok = folds[ix, 0] == b
        total += ok.sum()
        obs = units(a[ok])
        r += (ref[:, ok] * obs).sum(-1) * ok.sum()
    assert total == len(ix)
    return r / total


def calc(task):
    cell, model, ref_index = task
    with np.load(split_path(cell)) as z:
        ix = z["index"]
        ref = z["Ref_" + str(ref_index)]
        if model == "M2":
            choice = ["23", "13", "12"][ref_index - 1]
            x = np.load(folder / f"{cell}_M_{choice}.npy")
            assert np.array_equal(ix, np.load(folder / f"{cell}_index.npy"))
            original = z["X_" + choice]
    if model != "M2":
        if model == "ExPO":
            ii = np.flatnonzero(cohort_mask(cell))
            x = predicted(cell, model, ii).mean(1)
        else:
            ii, x = getmat(short[cell] + model, False)
        order = np.searchsorted(ii, ix)
        assert np.array_equal(ii[order], ix)
        x = x[order]
        with np.load(path(cell)) as z:
            assert np.array_equal(ii, z["index"])
            original = z["X_" + model][order]
    r = centered(x)
    y = np.zeros_like(ref.T)
    for k in range(1, 6):
        ok = folds[ix, 0] == k
        h = centered(ref[ok].T)
        z = np.linalg.norm(h, axis=-1, keepdims=True)
        y[:, ok] = np.divide(h, z, out=np.zeros_like(h), where=z > 0)
    result = []
    for j, (mat, scale) in enumerate(assignments()):
        a = (mat @ r.T).T * scale
        if not j:
            assert np.array_equal(a, original)
        result.append(correlations(ix, a, y))
    print(*task, np.mean(result[0]), flush=True)
    return np.array(result)


def prepare(workers):
    tasks = list(itertools.product(cells, sources, [1, 2, 3]))
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(calc, tasks, chunksize=1)
    for c, m in itertools.product(cells, sources):
        a = np.stack([v for v, k in zip(res, tasks) if k[:2] == (c, m)])
        assert a.shape == (3, 101, 62)
        save_npz(V / f"sig_specific_{c}_{m}.npz", rho=a)


def summary():
    info = pd.read_table(edges()).query("eligible").reset_index(drop=True)
    target = pd.read_table(W / "stats/signature_profiles.tsv").query(
        'scope=="triplicate" and reference=="Comp1" and footprint==500'
    )
    rows = []
    null = []
    for m in sources:
        x = {}
        for c in cells:
            with np.load(V / f"sig_specific_{c}_{m}.npz") as a:
                x[c] = a["rho"].mean(0)
        x["combined"] = np.mean(list(x.values()), axis=0)
        for c, a in x.items():
            v = (
                target[(target.cell == c) & (target.source == m)]
                .set_index("signature")
                .loc[info.signature]
            )
            assert np.allclose(v.rho, a[0], atol=1.0e-12, rtol=0)
            for lab, subset in [
                ("Hallmark", info.collection == "Hallmark"),
                ("PROGENy", info.collection == "PROGENy"),
                ("All", info.eligible),
            ]:
                q = a[:, subset.values].mean(1)
                ix = dict(cell=c, source=m, collection=lab)
                lo, med, hi = np.quantile(q[1:], [0.025, 0.5, 0.975])
                rows.append(
                    dict(
                        **ix,
                        observed=q[0],
                        median=med,
                        q025=lo,
                        q975=hi,
                        n_as_large=int(sum(q[1:] >= q[0])),
                        n_null=len(q) - 1,
                    )
                )
                null.extend([dict(**ix, assignment=k, rho=h) for k, h in enumerate(q)])
    d = pd.DataFrame(rows)
    d.to_csv(W / "stats/signature_cultures.tsv", sep="\t", index=False)
    pd.DataFrame(null).to_csv(W / "stats/signature_cultures_null.tsv", sep="\t", index=False)
    print(d.query("collection=='All' and cell=='combined'").round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("-j", type=int, default=6)
    a = parser.parse_args()
    if a.prepare:
        prepare(a.j)
    summary()
