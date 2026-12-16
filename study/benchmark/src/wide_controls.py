"""Is the wider output space itself useful? Matched prediction and imputation controls.
Only locally measured 969-gene inputs are allowed in the imputation arm. The other two arms
operate solely on unlabelled training responses and an assessment query's chemical features.
"""

from controls import *
from pathlib import Path
from scipy.stats import spearmanr
from scipy.linalg import solve

BASE = W / "validation/wide"


def operator(x, tr, te):
    a = x[tr].astype("f8")
    shift = a.mean(0)
    a -= shift
    b = x[te].astype("f8") - shift
    return solve(a @ a.T + np.eye(len(tr)), a @ b.T, assume_a="pos").T


def apply(op, y, tr):
    a = y[tr].astype("f8")
    base = a.mean(0)
    return (op @ (a - base) + base).astype("f4")


def worker(pair):
    start = time.time()
    cell, o = pair
    h = short[cell]
    s = Split(cell, None, o)
    ix, small = getmat(h + "M", False)
    idx, whole = getmat(h + "Whole", False)
    assert np.array_equal(ix, idx) and np.array_equal(ix, s.sel)
    assert small.shape[1] == 969 and whole.shape[1] == 18917
    x = fp[ix]
    cache = {}
    logs = []
    for ex in exclusions:
        tr, te = s.parts(ex)
        a, b = local_index(ix, tr), local_index(ix, te)
        k = key(ex)
        with np.load(control_file(cell, o, ex)) as z:
            assert np.array_equal(tr, z["train"]) and np.array_equal(te, z["mol"])
            nn = local_index(ix, z["neighbor"])
            assert np.isin(nn, a).all()
            expected = z["sridge"]
            direct = z["snn"]
        if expected.ndim == 3:
            expected = expected.mean(1)
            direct = direct.mean(1)
        assert np.array_equal(small[nn], direct)
        chem = operator(x, a, b)
        err = float(np.max(np.abs(apply(chem, small, a) - expected)))
        assert err < 3.0e-6, err
        alt = operator(small, a, b)
        z = {"WideNN": whole[nn], "WideRR": apply(chem, whole, a), "Imputed": apply(alt, whole, a)}
        for label, vec in z.items():
            assert vec.shape == (len(te), 18917) and np.isfinite(vec).all()
            if not ex and label != "WideNN":
                assay = x if label == "WideRR" else small
                check = (
                    Ridge(alpha=1.0, solver="cholesky")
                    .fit(assay[a].astype("f8"), whole[a, :17].astype("f8"))
                    .predict(assay[b].astype("f8"))
                )
                assert np.max(np.abs(check - vec[:, :17])) < 2.0e-6
        cache[k] = te, z
        logs.append(
            dict(setting=cell, outer=o, excluded=k, n_train=len(a), n_query=len(b), max_error=err)
        )

    def feature(spl, col, ex):
        assert spl.cohort == cell and spl.i == o
        mol, out = cache[key(ex)]
        return mol, out[col[1:]]

    cols = [h + m for m in ["WideNN", "WideRR", "Imputed"]]
    for e in eps:
        fit_fold_feature(Split(cell, e, o), feature, cols, "wide")
        print(cell, o, e, round(time.time() - start, 1), flush=True)
    pd.DataFrame(logs).to_csv(BASE / f"{cell}_{o}.tsv", sep="\t", index=False)
    return cell, o, max(i["max_error"] for i in logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", type=int, default=5)
    a = parser.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    jobs = [(c, i) for i in range(1, 6) for c in cells]
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=1) as pool:
        for val in pool.imap_unordered(worker, jobs):
            print(val, flush=True)
    audit = pd.concat([pd.read_table(BASE / f"{c}_{o}.tsv") for c, o in jobs])
    assert len(audit) == 110
    audit.to_csv(BASE / "summary.tsv", sep="\t", index=False)
