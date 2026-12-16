"""Descriptive response contrasts between chemicals with opposite assay outcomes.
All comparisons on the common chemical set use the same scaffold weights.
"""

from signature_profiles import *
from pair_rank import draws
from markers import panel as marker_panel, names as marker_names
from paired_pathways import standardized, mean, metrics
import itertools

markers = marker_names
recs = ["M", "Whole", "Comp", "PR", "LDM", "DIC", "ExPO", "TuneDIC", "sL", "DCE"]
label4 = ["ARE", "MMP", "AhR", "ERa"]


def axis(cell):
    with np.load(path(cell)) as z:
        ix = z["index"]
        n = z["names"]
        col = z["collection"]
        p = marker_panel(cell)
        data = {"Named": np.stack([p[k][ix] for k in markers], axis=-1)}
        for m in recs:
            data[m] = z["D_" + m]
    return ix, data, n, col


def both_weights():
    joint = np.flatnonzero(cohort_mask("both"))
    assert len(joint) == 816
    return joint, draws(f.loc[joint, "split_group"].values, n=2000, seed=7354)


def bounds(v, name):
    b = np.quantile(np.abs(v[1:] - v[0]).max(1), 0.95)
    return {name + "_sim_lo": v[0] - b, name + "_sim_hi": v[0] + b}


def aggregate(k):
    cell, e = k
    ix, data, names, src = axis(cell)
    j, w = both_weights()
    mask = cohort_mask("both", e)[j]
    at = j[mask]
    loc = np.searchsorted(ix, at)
    assert np.array_equal(ix[loc], at)
    y = f.loc[at, e].to_numpy(int)
    w = w[:, mask]
    valid = (w[:, y == 1].sum(1) > 0) & (w[:, y == 0].sum(1) > 0)
    w = w[valid]
    key = dict(
        cell=cell,
        endpoint=e,
        n=len(at),
        positive=int(sum(y)),
        groups=len(np.unique(groups[at])),
        draws=len(w) - 1,
    )
    out = []
    for tag, x0 in data.items():
        x = x0[loc]
        ds = []
        rs = []
        lab = dict(
            **key,
            source=tag,
            collection=src if tag != "Named" else "Named",
            signature=names if tag != "Named" else markers,
        )
        for i in range(3):
            q = x[:, i]
            h = mean(w, q, y == 1)
            l = mean(w, q, y == 0)
            sd = standardized(w, q)
            assert (sd > 0).all() and np.allclose(sd[0], q.std(0, ddof=1))
            d = (h - l) / sd
            ds.append(d)
            rs.append(h - l)
            out.append(
                pd.DataFrame(
                    dict(
                        **lab,
                        level=[4, 6, 8][i],
                        active=h[0],
                        inactive=l[0],
                        sd=sd[0],
                        **metrics(h - l, "difference"),
                        **metrics(d, "standard"),
                        **bounds(d, "standard"),
                    )
                )
            )
        out.append(
            pd.DataFrame(
                dict(
                    **lab,
                    level="8_minus_4",
                    **metrics(rs[2] - rs[0], "difference"),
                    **metrics(ds[2] - ds[0], "standard"),
                    **bounds(ds[2] - ds[0], "standard"),
                )
            )
        )
    return pd.concat(out, ignore_index=True)


def adjust_one(k):
    cell, scope = k
    ix, data, names, src = axis(cell)
    ok = f[label4].notna().all(1).values
    domain = (
        cohort_mask("both") if scope == "shared" else (cohort_mask(cell) & ~cohort_mask("both"))
    )
    at = np.flatnonzero(ok & domain)
    assert len(at) == (482 if scope == "shared" else 203 if cell == cells[0] else 432)
    loc = np.searchsorted(ix, at)
    assert np.array_equal(ix[loc], at)
    y = f.loc[at, label4].astype(int).to_numpy()
    w = draws(f.loc[at, "split_group"].values, n=2000, seed=18786)
    one = np.ones(len(at))
    series = []
    for i in range(3):
        mag = data["Named"][loc, i, markers.index("Magnitude")]
        mag = (mag - mag.mean()) / mag.std()
        cov = np.column_stack([one, y, mag])
        for j, e in enumerate(label4):
            for adj in ["raw", "joint", "magnitude"]:
                keep = [[0, j + 1], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]][
                    ["raw", "joint", "magnitude"].index(adj)
                ]
                if adj != "raw" and j:
                    continue
                X = cov[:, keep]
                xtw = w[:, None, :] * X.T[None]
                gram = xtw @ X
                use = np.linalg.cond(gram) < 1e10
                assert sum(use) > 1900 and use[0]
                coef = np.linalg.solve(gram[use], xtw[use])[:, 1:5]
                for t in ["Whole", "M", "Named"]:
                    vals = data[t][loc, i]
                    nm = names if t != "Named" else np.array(markers)
                    tags = src if t != "Named" else np.array(["Named"] * len(markers))
                    if t == "Named" and adj == "magnitude":
                        subset = nm != "Magnitude"
                        nm = nm[subset]
                        tags = tags[subset]
                        vals = vals[:, subset]
                    sd = standardized(w[use], vals)
                    beta = coef @ vals
                    for r, ed in enumerate([e] if adj == "raw" else label4):
                        if adj == "raw":
                            z = y[:, j] == 1
                            assert np.allclose(beta[0, 0], vals[z].mean(0) - vals[~z].mean(0))
                        sc = beta[:, r] / sd
                        series.append(
                            pd.DataFrame(
                                dict(
                                    cell=cell,
                                    population=scope,
                                    adjustment=adj,
                                    source=t,
                                    signature=nm,
                                    collection=tags,
                                    n=len(at),
                                    positive=y[:, label4.index(ed)].sum(),
                                    n_groups=len(np.unique(groups[at])),
                                    draws=int(sum(use) - 1),
                                    endpoint=ed,
                                    level=[4, 6, 8][i],
                                    **metrics(beta[:, r], "coefficient"),
                                    **metrics(sc, "standard"),
                                    **bounds(sc, "standard"),
                                )
                            )
                        )
    return pd.concat(series, ignore_index=True)


def main():
    with mp.Pool(7) as p:
        for script, k, fn in [
            (aggregate, itertools.product(cells, eps), "pathway_effects"),
            (adjust_one, itertools.product(cells, ["shared", "single"]), "pathway_adjusted"),
        ]:
            d = pd.concat(p.map(script, k), ignore_index=True)
            print(fn, len(d), flush=True)
            d.to_csv(W / "stats" / (fn + ".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
