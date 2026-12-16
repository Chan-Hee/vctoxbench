"""How much discrimination remains among chemicals assigned similar structural scores?
Only original held-out assay scores are used here. The structural ordering is fixed in resampling.
"""

from estimate import *
from scipy.stats import rankdata

refs = ("Q", "QS")
splits = (1, 2, 5, 10)
names = ("reference", "V", "M", "Whole", "ref_V", "ref_M", "ref_Whole")


def design(c, ref):
    h = "H" if c == cells[0] else "F"
    v = [h + k for k in ["V", "M", "Whole"]]
    return dict(zip(names, [ref] + v + [ref + "+" + k for k in v]))


def quantiles(data, ref, k):
    key = 10 * data.outer_fold.to_numpy()
    u = data.groupby("outer_fold")[ref].rank("average") - 0.5
    v = data.groupby("outer_fold")[ref].transform("size")
    return key + np.floor(k * u / v).to_numpy(int)


def auc_bands(df, sections, arms, w):
    y = df.y.to_numpy(dtype="i2")
    numerator = np.zeros((len(w), len(arms)))
    total = np.zeros(len(w), dtype="i8")
    a = 0
    b = 0
    nsub = 0
    for code in np.unique(sections):
        ix = np.flatnonzero(sections == code)
        yy = y[ix]
        yes, no = ix[yy == 1], ix[yy == 0]
        if not len(yes) * len(no):
            continue
        a += len(yes)
        b += len(no)
        nsub += 1
        total += w[:, yes].sum(1) * w[:, no].sum(1)
        for m, arm in enumerate(arms):
            p = df[arm].to_numpy()[ix]
            order = np.argsort(p)
            starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
            weights = w[:, ix[order]]
            hit = np.add.reduceat(weights * yy[order], starts, axis=1, dtype="i4")
            miss = np.add.reduceat(weights, starts, axis=1, dtype="i4") - hit
            numerator[:, m] += (hit * (2 * miss.cumsum(1) - miss)).sum(1)
    assert (total > 0).all()
    est = numerator / (2 * total[:, None])
    # Direct enumeration is independent of the sorted implementation.
    i, j = np.where(
        (y[:, None] == 1) & (y[None, :] == 0) & (sections[:, None] == sections[None, :])
    )
    assert len(i) == total[0] and len(set(i)) == a and len(set(j)) == b
    for m, arm in enumerate(arms):
        value = df[arm].to_numpy()
        v = value[i] - value[j]
        for r in [0, 1, len(w) - 1]:
            z = w[r, i] * w[r, j]
            e = np.average((v > 0) + 0.5 * (v == 0), weights=z)
            assert abs(est[r, m] - e) < 1e-13
    return est, dict(
        positive_paired=a, negative_paired=b, pairs=int(total[0]), nonempty_pairs_of_classes=nsub
    )


def run(key):
    c, e, ref = key
    df = cache[c, e]
    index = labels.get_indexer(df.split_group)
    assert min(index) >= 0
    w = weights[:, index]
    output = []
    for k in splits:
        sets = quantiles(df, ref, k)
        z, count = auc_bands(df, sets, design(c, ref).values(), w)
        output.append((k, z, count))
    print(c, e, ref, "bands and direct checks verified", flush=True)
    return key, output


def append_stats(out, v, info):
    for m, arm in enumerate(names):
        x = v[:, m]
        lo, hi = interval(x[1:])
        dif = x - v[:, 0]
        dl, dh = interval(dif[1:])
        d = x - v[:, 1]
        a, b = interval(d[1:])
        out.append(
            dict(
                **info,
                arm=arm,
                auroc=x[0],
                lo=lo,
                hi=hi,
                gain=dif[0],
                gain_lo=dl,
                gain_hi=dh,
                vs_predicted=d[0],
                vs_predicted_lo=a,
                vs_predicted_hi=b,
                draws=len(x) - 1,
            )
        )


def main(stage, j, n=5000):
    global cache, labels, weights
    cache = {(c, e): read(c, e, stage)[0] for c in cells for e in eps}
    universe = np.unique(np.concatenate([d.index for d in cache.values()]))
    assert len(universe) == 1839
    labels = pd.Index(np.sort(f.loc[universe, "split_group"].unique()))
    weights = np.ones((n + 1, len(labels)), dtype="i2")
    rng = np.random.default_rng(20261218)
    for i in range(1, n + 1):
        weights[i] = np.bincount(rng.integers(len(labels), size=len(labels)), minlength=len(labels))
    keys = [(c, e, r) for c, e in cache for r in refs]
    with mp.get_context("fork").Pool(j) as pool:
        result = pool.map(run, keys, chunksize=1)
    score = []
    per = []
    macro = []
    for (cell, e, ref), values in result:
        df = cache[cell, e]
        for k, z, info in values:
            item = dict(
                context=cell,
                endpoint=e,
                reference=ref,
                bands=k,
                n=len(df),
                positive=df.y.sum(),
                groups=df.split_group.nunique(),
                **info,
            )
            append_stats(per, z, item)
            score.append((ref, k, z, info["pairs"]))
    for r in refs:
        for k in splits:
            subset = [z for a, b, z, p in score if (a, b) == (r, k)]
            pair_sum = sum(p for a, b, z, p in score if (a, b) == (r, k))
            assert len(subset) == 12
            append_stats(
                macro,
                np.mean(subset, axis=0),
                dict(
                    reference=r,
                    bands=k,
                    tasks=12,
                    union_n=len(universe),
                    union_groups=len(labels),
                    pairs=pair_sum,
                ),
            )
    pd.DataFrame(per).to_csv(ST / "within_structure.tsv", sep="\t", index=False)
    d = pd.DataFrame(macro)
    d.to_csv(ST / "within_structure_macro.tsv", sep="\t", index=False)
    print(d.pivot(index=["reference", "bands"], columns="arm", values="auroc").round(3))


if __name__ == "__main__":
    ps = argparse.ArgumentParser()
    ps.add_argument("--stage", default="all")
    ps.add_argument("-j", type=int, default=4)
    a = ps.parse_args()
    main(a.stage, a.j)
