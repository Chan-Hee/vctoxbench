"""Remove the training-only mean response before computing signed ranks.
Each model and the measured profile have separate gene-, setting- and level-specific means.
"""

from fidelity import *
import argparse

baseout = root / "center"


def inputs(cell, model):
    if model == "M":
        with np.load(C / f"{cell}.npz") as z:
            ii, x = pos(z["ids"]), z["delta"]
    else:
        ii, x = gen("matched", cell, model)
    assert np.array_equal(ii, np.flatnonzero(cohort_mask(cell)))
    assert x.shape == (len(ii), 3, 969) and np.isfinite(x).all()
    return ii, x


def path(c, m, i, ex):
    return baseout / f"{c}_{m}_{i}_{key(ex)}.npz"


def prepare(job):
    c, m = job
    ii, v = inputs(c, m)
    for i in range(1, 6):
        split = folds[ii, i]
        for ex in exclusions[:5]:
            use = (split > 0) & ~np.isin(split, ex)
            assert not np.intersect1d(groups[ii[use]], groups[ii[~use]]).size
            cloud = path(c, m, i, ex)
            if cloud.exists():
                continue
            mean = np.mean(v[use], axis=0, dtype=float)
            x = np.concatenate([ranked_delta(a - mean) for a in np.array_split(v, 20)])
            save_npz(cloud, ix=ii, training=ii[use], x=x, mean=mean)
    return c, m


def fidelity(job):
    c, m = job
    name = "Center" + m
    if filetag(c, name).exists() and pairfile(c, name).exists():
        return
    bags.clear()
    out = []
    for i in range(1, 6):
        with np.load(path(c, "M", i, ())) as obs, np.load(path(c, m, i, ())) as pred:
            ii = obs["ix"]
            use = folds[ii, 0] == i
            assert (
                np.array_equal(pred["ix"], ii)
                and np.array_equal(obs["training"], ii[~use])
                and np.array_equal(obs["training"], pred["training"])
            )
            out.append(assess(ii[use], i, name, c, pred["x"][use], obs["x"][use]))
    write(out, c, name)
    return c, name


@lru_cache(maxsize=24)
def getx(c, m, i, ex):
    with np.load(path(c, m, i, ex)) as z:
        return z["ix"], z["training"], z["x"].mean(1)


def classify(job):
    c, e, i = job
    h = short[c]
    s = Split(*job)
    names = [h + "Center" + m for m in ["PR", "LDM", "DIC", "M"]]
    if outpath(s, "recenter").exists():
        return
    raw = np.full((N, len(names)), np.nan)
    u = np.full((5, len(names)), -1.0)
    for j, tag in enumerate(names):
        m = tag[7:]
        for ex in exclusions[:5]:
            ii, tr, mat = getx(c, m, i, ex)
            a, b = s.parts(ex)
            assert np.isin(a, tr).all() and not np.isin(groups[b], groups[tr]).any()
            raw[b, j] = logit(mat[local_index(ii, a)], s.y[a], mat[local_index(ii, b)])
    commit(s, "recenter", names, raw, u)
    return s.key


if __name__ == "__main__":
    with mp.get_context("fork").Pool(5) as pool:
        for r in pool.imap_unordered(
            prepare, [(c, m) for c in cells for m in ["PR", "LDM", "DIC", "M"]]
        ):
            print("Prep", r, flush=True)
        for r in pool.imap_unordered(
            fidelity, [(c, m) for c in cells for m in ["PR", "LDM", "DIC"]]
        ):
            print("RNA", r, flush=True)
    with mp.get_context("fork").Pool(6) as pool:
        for r in pool.imap_unordered(classify, tasklist(cells)):
            print("Assay", r, flush=True)
