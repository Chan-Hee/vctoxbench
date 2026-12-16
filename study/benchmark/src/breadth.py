"""Nested disjoint gene sets for testing the contribution of measured panel size."""

from readout import *
from functools import lru_cache


def panels():
    for ratio in [2, 3, 6, 9, 18]:
        for block in range(18 // ratio):
            yield f"Size{ratio:02d}_{block + 1:02d}", ratio, block


def prep(cell):
    h = short[cell]
    g = pd.read_table(W / "validation/gene_panels.tsv")
    x = g[[f"Uniform{i + 1:02d}" for i in range(18)]].to_numpy()
    pool = x.sum(1)
    assert len(g) == 18917 and max(pool) == 1 and pool.sum() == 17442
    with np.load(root / "whole" / f"{cell}.npz") as z:
        assert np.array_equal(z["genes"], g.symbol)
        a = z["delta"]
        ix = pos(z["ids"])
    for name, ratio, start in panels():
        use = x[:, start * ratio : (start + 1) * ratio].sum(1) == 1
        assert use.sum() == 969 * ratio and not g.loc[use, "landmark"].any()
        out = matpath(h + name)
        if out.exists():
            continue
        y = np.empty((len(ix), use.sum()), "f4")
        for part in np.array_split(np.arange(len(ix)), 1 + len(ix) // 72):
            d = a[part][:, :, use]
            y[part] = ranked_delta(d).mean(1)
        store(out, ix, y)
        print(cell, name, y.shape, flush=True)


def prediction(a, y, b, c):
    model = LogisticRegression(C=float(c), solver="lbfgs", max_iter=3000)
    result = model.fit(a, y).predict_proba(b)[:, 1]
    assert np.all(model.n_iter_ < 3000)
    return result


def worker(job):
    c, e, i = job
    h = short[c]
    s = Split(c, e, i)
    part = "breadth"
    if outpath(s, part).exists():
        return s.key + " cached"
    t0 = time.time()
    tags = [n for n, _, _ in panels()]
    cols = [h + nm for nm in tags] + [h + "Scale" + nm for nm in tags + ["Whole"]]
    p = np.full((N, len(cols)), np.nan)
    utility = np.full((5, len(cols)), -1.0)
    for k, nm in enumerate(tags + ["Whole"]):
        ii, x = read_x(h + nm)
        d = x.shape[1]
        assert d == (18917 if nm == "Whole" else 969 * int(nm[4:6]))
        for ex in exclusions[:5]:
            a, b = s.parts(ex)
            norm = StandardScaler()
            train = norm.fit_transform(x[local_index(ii, a)])
            test = norm.transform(x[local_index(ii, b)])
            if nm != "Whole":
                p[b, k] = prediction(train, s.y[a], test, 1.0)
            p[b, k + len(tags)] = prediction(train, s.y[a], test, 969.0 / d)
            if (e, i, k, ex) == ("LDH", 1, 0, ()):
                # Directly compare unchanged and doubled features. A duplicated feature set should be equivalent.
                a2 = np.tile(train, (1, 2))
                b2 = np.tile(test, (1, 2))
                sol = lambda u, v, c0: (
                    LogisticRegression(C=c0, solver="lbfgs", max_iter=3000, tol=1.0e-10)
                    .fit(u, s.y[a])
                    .predict_proba(v)[:, 1]
                )
                delta = np.max(abs(sol(a2, b2, 0.25) - sol(train, test, 0.50)))
                print("Duplication control", c, delta, flush=True)
                assert delta < 2.0e-5
    assert np.isfinite(p[np.r_[s.tr, s.test]]).all()
    commit(s, part, cols, p, utility)
    return (s.key, round(time.time() - t0, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("-j", type=int, default=7)
    a = cli.parse_args()
    with mp.get_context("fork").Pool(2) as pool:
        pool.map(prep, cells)
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=6) as pool:
        for r in pool.imap_unordered(worker, tasklist(cells)):
            print(r, flush=True)
