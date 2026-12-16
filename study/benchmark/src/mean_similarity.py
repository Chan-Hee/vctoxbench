"""A prespecified nuisance control: proximity to the mean training response.
One scalar per exposure and an integrated mean; no validation profiles enter the reference."""

from readout import *
from controls import control_file
from fidelity import norm
from scipy.stats import spearmanr


@lru_cache(maxsize=4)
def library(c):
    with np.load(C / (c + ".npz")) as z:
        return pos(z["ids"]), z["signed_rank"]


@lru_cache(maxsize=35)
def branch(c, o, ex):
    with np.load(control_file(c, o, ex)) as z:
        tr = z["train"]
        te = z["mol"]
    ii, y = library(c)
    a = y[local_index(ii, tr)]
    b = y[local_index(ii, te)]
    assert not np.intersect1d(groups[tr], groups[te]).size
    values = []
    for k in [0, 1, 2, -1]:
        u = a[:, k] if k >= 0 else a.mean(1)
        v = b[:, k] if k >= 0 else b.mean(1)
        center = u.astype("f8").mean(0)
        rho = norm(v) @ norm(center[None, :])[0]
        assert abs(spearmanr(center, v[0]).statistic - rho[0]) < 1e-9
        values.append(rho)
    return te, np.stack(values, axis=1)


def fetch(s, col, ex):
    ii, scores = branch(s.cohort, s.i, tuple(sorted(ex)))
    if col.endswith("1"):
        scores = scores[:, [-1]]
    return ii, scores


if __name__ == "__main__":
    for c in cells:
        for o in range(1, 6):
            start = time.time()
            for e in eps:
                s = Split(c, e, o)
                fit_fold_feature(s, fetch, [short[c] + "Sim", short[c] + "Sim1"], "sim")
            print(c, o, round(time.time() - start, 1), flush=True)
