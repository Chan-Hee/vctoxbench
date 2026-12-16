"""Secondary early fusion and matched native-scale readouts.
Every alpha and penalty is selected in the training partition that generated its respective score.
"""

from dose_controls import fixed_score
from readout import *
from qclassical import kernel
from sklearn.svm import SVC
from scipy.special import expit

weights = [0.0, 0.1, 0.25, 0.5, 0.75]
costs = [0.1, 1.0, 10.0]
gens = ["PR", "LDM", "DIC", "M"]


def raw_matrices(cell):
    h = short[cell]
    for tag in gens:
        if tag == "M":
            with np.load(C / (cell + ".npz")) as z:
                v = z["delta"]
                ii = pos(z["ids"])
        else:
            ii, v = gen("matched", cell, tag)
        assert np.array_equal(ii, np.flatnonzero(cohort_mask(cell)))
        store(matpath(h + "Raw" + tag), ii, v.mean(1))
        store(matpath(h + "RawConcat" + tag), ii, v.reshape(len(ii), -1))


def native(job):
    c, e, i = job
    h = short[c]
    s = Split(c, e, i)
    t0 = time.time()
    ds = [h + prefix + m for m in gens for prefix in ["Raw", "RawConcat"]]
    fixed_score(s, "units", ds)
    return (s.key, round(time.time() - t0, 2))


def score(job):
    c, e, i = job
    h = short[c]
    s = Split(c, e, i)
    part = "kernels"
    t0 = time.time()
    if outpath(s, part).exists():
        return s.key + " cached"
    x = fp[s.sel].astype("f4")
    k = kernel(x, x)
    keys = [(None, 0.0, cost) for cost in costs]
    kk = [k]
    for m in gens:
        a, b = read_x(h + m)
        sig = b[local_index(a, s.sel)].astype("f8")
        norm = np.linalg.norm(sig, axis=1, keepdims=True)
        assert norm.min() > 0
        sig = sig / norm
        u = sig @ sig.T
        for w in weights[1:]:
            kk.append((1.0 - w) * k + w * u)
            keys.extend((m, w, cost) for cost in costs)
    basefile = W / "qfit" / (s.key + "_classic.npz")
    direct = {}
    pure = outpath(s, "chemical")
    with np.load(pure) as orig:
        col = orig["columns"]
        assert list(col[6:9]) == ["SVM0.1", "SVM1", "SVM10"]
        standard_utility = orig["utility"][:, 6:9]
    with np.load(basefile) as ref:
        for ex in exclusions:
            tr, te = s.parts(ex)
            a = local_index(s.sel, tr)
            b = local_index(s.sel, te)
            y = s.y[tr]
            assert np.array_equal(ref[key(ex) + "_ix"], te)
            base = ref[key(ex)][:, 6:9]
            cols = [base]
            for matrix in kk[1:]:
                km = matrix[np.ix_(a, a)]
                ke = matrix[np.ix_(b, a)]
                pred = [
                    expit(
                        SVC(C=v, kernel="precomputed", cache_size=500)
                        .fit(km, y)
                        .decision_function(ke)
                    )
                    for v in costs
                ]
                cols.append(np.stack(pred, axis=1))
            direct[key(ex)] = (te, np.column_stack(cols))
    specs = {}
    for m in gens + ["V", "V3"]:
        group = [m] if m in gens else gens[:2] if m == "V" else gens[:3]
        for tag, alpha in [("Mix", weights), ("Half", [0.5])]:
            specs[h + tag + m] = [
                j
                for j, (model, w, _) in enumerate(keys)
                if (model in group or model is None) and w in alpha
            ]
    names = list(specs)
    z = np.full((N, len(names)), np.nan)
    utility = np.zeros((5, len(names)))
    best = np.zeros((5, len(names)), int)
    for r, ex in enumerate(exclusions[:5]):
        acc = []
        for j, b in s.blocks.items():
            if j in ex:
                continue
            pos, pred = direct[key(ex + (j,))]
            m = pred[local_index(pos, b)]
            acc.append([roc_auc_score(s.y[b], p) for p in m.T])
        avg = np.mean(acc, axis=0)
        assert np.allclose(avg[:3], standard_utility[r], rtol=0, atol=1.0e-14)
        ii, v = direct[key(ex)]
        for col, field in enumerate(names):
            idx = specs[field]
            win = idx[np.argmax(avg[idx])]
            z[ii, col] = v[:, win]
            best[r, col] = win
            utility[r, col] = avg[win]
    commit(
        s,
        part,
        names,
        z,
        utility,
        details={
            "idx": best,
            "method": [m or "SVM" for m, w, cost in keys],
            "weight": [w for m, w, cost in keys],
            "cost": [cost for m, w, cost in keys],
        },
    )
    return (s.key, round(time.time() - t0, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["kernel", "raw"])
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    if a.task == "raw":
        for cell in cells:
            raw_matrices(cell)
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=8) as pool:
        for r in pool.imap_unordered(score if a.task == "kernel" else native, tasklist(cells)):
            print(r, flush=True)
