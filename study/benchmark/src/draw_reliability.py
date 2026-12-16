"""Independent repeated batches of generated responses. All analysis here is outcome-blind."""

from matrices import *
from pack_profiles import reduce_rows
import multiprocessing as mp
from scipy.stats import rankdata

vehicle = pd.read_table(A / "models_audit/vehicle_primary.tsv")
keep = vehicle.both_observed.to_numpy()


def read(cell, model, j, meta):
    prefix = f"matched_{cell}_{model}"
    folder = "main" if not j else "repeat"
    p = (
        (root / folder / "rows" / f"{prefix}.npz")
        if j < 2
        else (root / "montecarlo/independent" / prefix / f"{j}.npz")
    )
    with np.load(p) as z:
        a = z["delta"]
        seeds = z["seed" if j < 2 else "seeds"]
        assert np.array_equal(seeds, meta.seed.to_numpy() + 10**7 * j)
        assert a.shape == (len(meta), 978) and np.isfinite(a).all()
        if j < 2:
            assert np.array_equal(z["genes"], vehicle.gene_symbol)
    return a[:, keep]


def cosine(x, y):
    m = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    assert m.min() > 0
    return np.sum(x * y, axis=1) / m


def compare(job):
    cell, m = job
    model = fixed[m]
    h = short[cell]
    meta = pd.read_table(C / f"matched_{cell}.tsv")
    assert (
        len(
            np.unique(
                np.concatenate(
                    [(meta.seed.to_numpy() + 10**7 * j)[:, None] + np.arange(8) for j in range(16)]
                )
            )
        )
        == len(meta) * 128
    )
    accum = np.zeros((len(meta), 969), "f8")
    prefix = {0: 0}
    for j in range(16):
        accum += read(cell, model, j, meta)
        if (j + 1) in [1, 2, 4, 8, 16]:
            prefix[j + 1] = accum.copy()
    rec = []
    for k in [1, 2, 4, 8]:
        z = []
        for start in [0, k]:
            raw = (prefix[start + k] - prefix[start]) / k
            names, value = reduce_rows(meta, raw, [4, 6, 8])
            arr = ranked_delta(value).mean(1)
            if not start and k != 4:
                t, b = getmat(h + m + ("" if k == 1 else str(k * 8)), False)
                assert np.array_equal(names, ids[t]) and np.array_equal(arr, b), (
                    cell,
                    m,
                    k,
                    np.max(abs(arr - b)),
                )
            if start and k == 1:
                t, b = getmat(h + m + "r", False)
                assert np.array_equal(names, ids[t]) and np.array_equal(arr, b)
            z.append(arr.astype("f8"))
        raw = cosine(*z)
        relative = cosine(*(v - v.mean(axis=0, keepdims=True) for v in z))
        clean = lambda v: (v**2).sum()
        share = np.mean([clean(v - v.mean(axis=0, keepdims=True)) / clean(v) for v in z])
        a = pd.DataFrame(
            dict(cell=cell, model=m, draws=k * 8, parent_key=names, raw=raw, centered=relative)
        )
        a.to_csv(
            W / "validation/draws" / f"{cell}_{m}_{k * 8}.tsv.gz",
            sep="\t",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        info = dict(cell=cell, model=m, n=len(a), draws=k * 8, between_fraction=share)
        for key in ["raw", "centered"]:
            x = a[key].to_numpy()
            info[key] = x.mean()
            for j, l in zip(
                [0.025, 0.25, 0.5, 0.75, 0.975], ["p025", "q1", "median", "q3", "p975"]
            ):
                info[key + "_" + l] = np.quantile(x, j)
        rec.append(info)
    return rec


if __name__ == "__main__":
    (W / "validation/draws").mkdir(exist_ok=True, parents=True)
    with mp.get_context("fork").Pool(4) as pool:
        rows = pool.map(compare, [(c, m) for c in cells for m in ["PR", "LDM"]])
    t = pd.DataFrame(sum(rows, []))
    t.to_csv(W / "stats/draw_stability.tsv", sep="\t", index=False)
    print(
        t[["cell", "model", "n", "draws", "raw", "centered", "between_fraction"]]
        .round(5)
        .to_string(index=False)
    )
