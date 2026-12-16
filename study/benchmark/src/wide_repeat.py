"""Re-estimate the measurement versus imputation contrast for the alternative scaffold partitions.
No outer or calibration query contributes a target to the ridge operator.
"""

from wide_controls import *
from dose_controls import fixed_score

populations = [p + c for p in ["r1", "r2", "r3", "fp", "omit"] for c in cells]
OUT = W / "validation/wide_repeat"


def work(unit):
    c, o = unit
    tic = time.time()
    h = contexts(c)
    assert len(h) == 1
    s = Split(c, None, o)
    im, small = getmat(h + "M", False)
    iw, wide = getmat(h + "Whole", False)
    assert np.array_equal(iw, im) and wide.shape == (len(im), 18917)
    if c.startswith("omit"):
        assert np.array_equal(s.sel, im[groups[im] != big])
    else:
        assert np.array_equal(s.sel, im)
    g = altpanel("fp").split_group.to_numpy() if c.startswith("fp") else groups
    look = {}
    trace = []
    for ex in exclusions:
        train, query = s.parts(ex)
        assert not np.intersect1d(g[train], g[query]).size
        a, b = local_index(im, train), local_index(im, query)
        pred = apply(operator(small, a, b), wide, a)
        fit = Ridge(alpha=1.0, solver="cholesky").fit(
            small[a].astype("f8"), wide[a, :7].astype("f8")
        )
        dev = np.max(np.abs(fit.predict(small[b].astype("f8")) - pred[:, :7]))
        assert dev < 2e-6 and np.isfinite(pred).all()
        look[key(ex)] = (query, pred)
        trace.append(
            dict(cohort=c, outer=o, exclusion=key(ex), n_fit=len(a), n_pred=len(b), check=dev)
        )

    def query_matrix(spl, col, ex):
        assert spl.cohort == c and spl.i == o and col == h + "Imputed"
        return look[key(ex)]

    for e in eps:
        sp = Split(c, e, o)
        fixed_score(sp, "whole_repeat", [h + "Whole"])
        fit_fold_feature(sp, query_matrix, [h + "Imputed"], "impute_repeat")
        if c in cells:
            for old, review, col in [
                ("whole", "whole_repeat", "Whole"),
                ("wide", "impute_repeat", "Imputed"),
            ]:
                with np.load(outpath(sp, old)) as a, np.load(outpath(sp, review)) as b:
                    assert np.array_equal(a["index"], b["index"])
                    j = a["columns"].tolist().index(h + col)
                    assert np.max(abs(a["raw"][:, j] - b["raw"][:, 0])) < 1e-10
        print(c, o, e, round(time.time() - tic, 1), flush=True)
    pd.DataFrame(trace).to_csv(OUT / f"{c}_{o}.tsv", sep="\t", index=False)
    return c, o


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", type=int, default=8)
    opt = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    # Verify on the original first outer partition in each setting as well.
    jobs = [(c, 1) for c in cells] + [(c, i) for i in range(1, 6) for c in populations]
    with mp.get_context("fork").Pool(opt.j, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(work, jobs):
            print("Done", row, flush=True)
    out = pd.concat([pd.read_table(OUT / f"{c}_{o}.tsv") for c, o in jobs])
    assert len(out) == 52 * 11
    out.to_csv(OUT / "audit.tsv", sep="\t", index=False)
