"""RNA-only statistical controls. Separate native log fold change and signed-rank scores.
Train and evaluate on the same scaffold partitions as the supervised response models.
"""

from readout import *
from qclassical import kernel
from sklearn.linear_model import Ridge
from scipy.linalg import solve
import argparse

reg = {"kNN": "nn", "Ridge": "ridge", "Mean": "mean"}


def control_file(cell, o, ex):
    return W / "rna/controls" / cell / str(o) / (key(ex) + ".npz")


def fitctrl(arg):
    cell, o = arg
    h = short[cell]
    s = Split(cell, None, o)
    with np.load(C / f"{cell}.npz") as z:
        ii = pos(z["ids"])
        assert np.array_equal(ii, s.sel)
        r = z["delta"]
        signed = z["signed_rank"]
    xx = fp[ii].astype("f8")
    kk = kernel(xx.astype("f4"), xx.astype("f4"))
    tic = time.time()
    for ex in exclusions:
        path = control_file(cell, o, ex)
        if path.exists():
            continue
        tr, te = s.parts(ex)
        a = local_index(ii, tr)
        b = local_index(ii, te)
        sim = kk[np.ix_(b, a)]
        nn = a[sim.argmax(1)]
        out = dict(train=tr, mol=te, sim=sim.max(1), neighbor=ii[nn])
        assert not np.intersect1d(groups[te], groups[ii[nn]]).size
        # Equivalent to an intercept plus a Morgan ridge with alpha one. Solve once for all genes and doses.
        m = xx[a].mean(0)
        u = xx[a] - m
        w = xx[b] - m
        weights = solve(u @ u.T + np.eye(len(a)), u @ w.T, assume_a="pos").T
        for tag, yy in [("s", signed), ("r", r)]:
            if ex and tag == "r":
                continue
            y = yy.reshape(len(ii), -1).astype("f8") if not ex else yy.mean(1).astype("f8")
            base = y[a].mean(0)
            pred = weights @ (y[a] - base) + base
            if not ex:
                direct = Ridge(alpha=1.0, solver="cholesky").fit(xx[a], y[a, :20]).predict(xx[b])
                assert np.max(abs(direct - pred[:, :20])) < 1e-8
            out.update(
                {
                    tag + "ridge": pred.reshape(
                        (len(te), *yy.shape[1:]) if not ex else (len(te), 969)
                    ).astype("f4"),
                    tag + "nn": (yy[nn] if not ex else yy[nn].mean(1)),
                    tag + "mean": base.astype("f4").reshape(yy.shape[1:] if not ex else (969,)),
                }
            )
        save_npz(path, **out)
    return cell, o, round(time.time() - tic, 1)


@lru_cache(maxsize=22)
def loadctrl(c, o, k):
    path = W / "rna/controls" / c / str(o) / (k + ".npz")
    vals = {}
    with np.load(path) as z:
        for tag, key0 in reg.items():
            x = z["s" + key0]
            if tag == "Mean":
                x = np.broadcast_to(x, (len(z["mol"]), *x.shape))
            vals[tag] = x.mean(1) if x.ndim == 3 else x
        return z["mol"], vals


def provide(spl, col, ex):
    ii, z = loadctrl(name(col[0]), spl.i, key(ex))
    return ii, z[col[1:]]


def score(t):
    s = Split(*t)
    tic = time.time()
    cols = [c + tag for c in contexts(s.cohort) for tag in reg]
    fit_fold_feature(s, provide, cols, "controls")
    return s.key, round(time.time() - tic, 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-j", type=int, default=3)
    a = p.parse_args()
    with mp.get_context("fork").Pool(a.j) as pool:
        for v in pool.imap_unordered(fitctrl, [(c, i) for i in range(1, 6) for c in cells]):
            print(v, flush=True)
        for v in pool.imap_unordered(
            score, [(c, e, i) for c in cells for i in range(1, 6) for e in eps]
        ):
            print(v, flush=True)
