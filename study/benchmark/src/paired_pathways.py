"""Shared stress in two assays on the same chemical parents.
Correlated signatures are fixed features. Reweight scaffolds and retain the full covariance of all contrasts.
"""

from signature_profiles import *
from scipy.stats import rankdata, spearmanr
from pair_rank import draws
import itertools

st = W / "stats"
scopes = ["shared", "single"]


def select(cell, scope):
    a = cohort_mask(cell, "MMP") & cohort_mask(cell, "ARE")
    b = cohort_mask("both")
    ix = np.flatnonzero(a & (b if scope == "shared" else ~b))
    calls = f.loc[ix, "ARE"].to_numpy(int) + 2 * f.loc[ix, "MMP"].to_numpy(int)
    return ix, calls


def masks(y, contrast):
    if contrast == "all":
        return (y % 2 == 1, y % 2 == 0, y >= 2, y < 2)
    if contrast == "exclusive":
        return (y == 1, y == 0, y == 2, y == 0)
    raise ValueError(contrast)


def mean(w, x, q):
    h = w[:, q]
    return (h @ x[q]) / h.sum(1, keepdims=True)


def standardized(w, x):
    n = w.sum(1, keepdims=True)
    return np.sqrt(np.maximum((w @ (x * x) - (w @ x) ** 2 / n) / (n - 1), 0.0))


def corr(x, y):
    a = rankdata(x, axis=1, method="average")
    b = rankdata(y, axis=1, method="average")
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def describe(x, y):
    x0 = x - x.mean(1, keepdims=True)
    slope = (x0 * y).sum(1) / (x0 * x0).sum(1)
    intercept = y.mean(1) - slope * x.mean(1)
    rho = corr(x, y)
    assert abs(spearmanr(x[0], y[0]).statistic - rho[0]) < 1.0e-12
    return slope, intercept, rho


def metrics(v, name):
    assert np.isfinite(v).all()
    q = np.quantile(v[1:], [0.025, 0.975], axis=0)
    return {name: v[0], name + "_lo": q[0], name + "_hi": q[1]}


def matched_control(x, y, seed):
    rng = np.random.default_rng(seed)
    # Compare reduced sample size with the removal of dual actives. Same doubly negative group in both arms.
    x = x / x.std(0, ddof=1)
    n = 2000

    def take(q, n0):
        u = x[q]
        picks = np.stack([rng.choice(len(u), n0, replace=False) for j in range(n)])
        return u[picks].mean(1)

    none = x[y == 0]
    ax = take(y % 2 == 1, int(sum(y == 1))) - none.mean(0)
    by = take(y >= 2, int(sum(y == 2))) - none.mean(0)
    rho = corr(ax, by)
    # Compare exclusive positives with disjoint randomly chosen controls.
    mu1 = x[y == 1].mean(0)
    mu2 = x[y == 2].mean(0)
    idx = np.stack([rng.permutation(len(none)) for _ in range(n)])
    a, b = np.array_split(idx, 2, axis=1)
    same = rho.copy()
    independent = corr(mu1 - none[a].mean(1), mu2 - none[b].mean(1))
    return dict(matched_n=same, disjoint_negatives=independent)


def one(job):
    cell, scope = job
    enum = cells.index(cell) * 10 + scopes.index(scope)
    ix, y = select(cell, scope)
    g = f.loc[ix, "split_group"].to_numpy()
    counts = np.bincount(y)
    if scope == "shared":
        assert np.array_equal(counts, [438, 38, 45, 61])
    w = draws(g, n=2000, seed=17022)
    w = w[np.logical_and.reduce([w[:, y == j].sum(1) > 0 for j in range(4)])]
    assert len(w) > 1900
    parts = []
    summary = []
    bands = []
    controls = []
    dists = []
    with np.load(path(cell)) as z:
        ii = z["index"]
        loc = np.searchsorted(ii, ix)
        assert np.array_equal(ii[loc], ix)
        names = z["names"]
        collection = z["collection"]
        for method in ["Whole", "M", "Comp", "PR", "LDM", "DIC", "ExPO", "TuneDIC", "sL"]:
            raw = z["D_" + method][loc]
            for k in range(3):
                d = raw[:, k]
                std = standardized(w, d)
                assert np.isfinite(std).all() and np.all(std > 0)
                key = dict(cell=cell, population=scope, source=method, level=[4, 6, 8][k])
                rhos = {}
                for part in ["all", "exclusive"]:
                    p, n, q, m = masks(y, part)
                    a = (mean(w, d, p) - mean(w, d, n)) / std
                    b = (mean(w, d, q) - mean(w, d, m)) / std
                    assert np.allclose(a[0], (d[p].mean(0) - d[n].mean(0)) / d.std(0, ddof=1))
                    slope, intercept, r = describe(a, b)
                    rhos[part] = r
                    sel = dict(**key, comparison=part)
                    cinfo = dict(
                        n=len(y),
                        both=int(sum(y == 3)),
                        are_yes=int(p.sum()),
                        are_no=int(n.sum()),
                        mmp_yes=int(q.sum()),
                        mmp_no=int(m.sum()),
                        n_groups=len(np.unique(g)),
                        draws=len(w) - 1,
                    )
                    stat = dict(
                        **sel,
                        **cinfo,
                        **metrics(r, "spearman"),
                        **metrics(slope, "slope"),
                        **metrics(intercept, "intercept"),
                    )
                    if part == "exclusive":
                        stat.update(metrics(r - rhos["all"], "change"))
                    summary.append(stat)
                    line = pd.DataFrame(
                        dict(
                            **sel,
                            signature=names,
                            collection=collection,
                            **metrics(a, "ARE"),
                            **metrics(b, "MMP"),
                            **metrics(b - a, "MMP_minus_ARE"),
                        )
                    )
                    parts.append(line)
                    if method == "Whole":
                        grid = np.linspace(a[0].min(), a[0].max(), 125)
                        band = grid[None, :] * slope[:, None] + intercept[:, None]
                        bands.append(pd.DataFrame(dict(**sel, x=grid, **metrics(band, "fit"))))
                if method == "Whole":
                    for tag, data in matched_control(d, y, 36182 + enum * 11 + k).items():
                        dists.append(
                            pd.DataFrame(
                                dict(**key, check=tag, draw=np.arange(len(data)) + 1, rho=data)
                            )
                        )
                        q = np.quantile(data, [0.025, 0.5, 0.975])
                        controls.append(
                            dict(
                                **key,
                                check=tag,
                                draws=len(data),
                                median=q[1],
                                q025=q[0],
                                q975=q[2],
                                all_pairs=rhos["all"][0],
                                exclusive=rhos["exclusive"][0],
                            )
                        )
    return (
        pd.concat(parts),
        pd.DataFrame(summary),
        pd.concat(bands),
        pd.DataFrame(controls),
        pd.concat(dists),
    )


if __name__ == "__main__":
    with mp.Pool(4) as pool:
        z = pool.map(one, itertools.product(cells, scopes))
    for pos0, tag in enumerate(["contrasts", "similarity", "lines", "controls", "distribution"]):
        d = pd.concat([t[pos0] for t in z], ignore_index=True)
        d.to_csv(st / ("paired_pathway_" + tag + ".tsv"), sep="\t", index=False)
        if tag in ("similarity", "controls"):
            print(
                d.query('source=="Whole" and level==8').round(3).to_string(index=False), flush=True
            )
