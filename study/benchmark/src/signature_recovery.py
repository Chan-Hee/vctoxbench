"""Recover between-compound signature ranks within each outer fold.
Run on the precomputed scores without access to a checkpoint or an assay outcome.
"""

from base import *
from signature_profiles import path, split_path, V
from scipy.stats import rankdata
from numba import njit, prange, set_num_threads
from pair_rank import draws
import argparse

st = W / "stats"
models = [
    "M",
    "Mean",
    "kNN",
    "Ridge",
    "PR",
    "LDM",
    "DIC",
    "CPA",
    "ExPO",
    "LPM",
    "sLPM",
    "CG",
    "LoRA",
    "DCE",
    "sL",
    "RPR",
    "RLDM",
    "RDIC",
    "TunePR",
    "TuneLDM",
    "TuneDIC",
]


@njit(parallel=True)
def rankboot(sortorder, ends, weights, nref):
    # Arrays ordered by signature, source, compound. Reference columns are first.
    # Each centroid below is twice the weighted midrank minus n + 1.
    ns, na, n = sortorder.shape
    nb = weights.shape[0]
    result = np.zeros((ns, na - nref, nref, nb))
    for p in prange(ns):
        r = np.empty((na, n), dtype=np.float64)
        norms = np.empty(na, dtype=np.float64)
        for draw in range(nb):
            w = weights[draw]
            total = w.sum()
            if total < 2:
                continue
            for a in range(na):
                idx = sortorder[p, a]
                tie = ends[p, a]
                shift = -total
                k = 0
                sq = 0.0
                while k < n:
                    b = tie[k]
                    weight = w[idx[k]]
                    if b == k + 1:
                        v = weight + shift
                        r[a, idx[k]] = v
                    else:
                        for l in range(k + 1, b):
                            weight += w[idx[l]]
                        v = weight + shift
                        for l in range(k, b):
                            r[a, idx[l]] = v
                    shift += 2 * weight
                    sq += v * v * weight
                    k = b
                norms[a] = np.sqrt(sq)
            for j in range(nref):
                if norms[j] == 0:
                    continue
                for l in range(n):
                    r[j, l] *= w[l]
                for a in range(nref, na):
                    if norms[a] == 0:
                        continue
                    prod = 0.0
                    for l in range(n):
                        prod += r[j, l] * r[a, l]
                    result[p, a - nref, j, draw] = prod / (norms[a] * norms[j])
    return result


def refcheck(x, nr):
    r = rankdata(x, axis=-1, method="average") - (x.shape[-1] + 1.0) / 2
    norm = np.linalg.norm(r, axis=-1, keepdims=True)
    z = np.divide(r, norm, out=np.zeros_like(r), where=norm > 0)
    return z[:, nr:] @ z[:, :nr].transpose(0, 2, 1)


def recovery(ix, refs, tests, w, strata=None):
    nr = len(refs)
    t = np.stack(list(refs.values()) + list(tests.values()), axis=0).transpose(2, 0, 1)
    assert np.isfinite(t).all() and len(ix) == w.shape[1] == t.shape[-1]
    out = 0.0
    total = np.zeros(len(w), dtype="f8")
    if strata is None:
        strata = folds[ix, 0]
    for o in np.unique(strata):
        part = strata == o
        a = np.ascontiguousarray(t[:, :, part])
        sel = np.ascontiguousarray(w[:, part])
        order = np.argsort(a, axis=-1, kind="stable").astype("i4")
        v = np.take_along_axis(a, order, axis=-1)
        n = v.shape[2]
        end = np.broadcast_to(np.arange(1, n + 1, dtype="i4"), order.shape).copy()
        end[:, :, :-1][v[:, :, :-1] == v[:, :, 1:]] = n
        end = np.minimum.accumulate(end[:, :, ::-1], axis=-1)[:, :, ::-1].copy()
        raw = rankboot(order, end, sel, nr)
        for j in range(min(3, len(w))):
            if np.count_nonzero(sel[j]) < 2:
                continue
            calc = refcheck(np.repeat(a, sel[j].astype(int), axis=-1), nr)
            assert np.allclose(calc, raw[:, :, :, j], atol=2e-12, rtol=1e-12)
        # No rank ordering exists if a resample contains fewer than two different compounds.
        nm = sel.sum(axis=1) * (np.count_nonzero(sel, axis=1) >= 2)
        out = out + raw * nm
        total += nm
    assert np.all(total > 0)
    out /= total
    assert np.abs(out).max() <= 1 + 1e-12
    return {(name, ref): out[:, i, j] for i, name in enumerate(tests) for j, ref in enumerate(refs)}


def read_panel_scores(cell, limit=500):
    info = (
        pd.read_table(V / f"signature_coverage_{limit}.tsv")
        .query("eligible")
        .reset_index(drop=True)
    )
    with np.load(path(cell, limit)) as z:
        assert np.array_equal(info.signature, z["names"])
        ii = z["index"]
        assert np.array_equal(ii, np.flatnonzero(cohort_mask(cell)))
        xp = z["xp_index"]
        assert np.array_equal(xp, np.flatnonzero(cohort_mask("xp" + cell)))
        xps = z["xp_score"]
        d = {tag: z["X_" + tag] for tag in models + ["Comp"]}
    return info, ii, d, xp, xps


def regular(cell, limit, g):
    info, ix, d, xp, xps = read_panel_scores(cell, limit)
    w = g[:, ix]
    out = recovery(ix, {"Comp": d["Comp"], "M": d["M"]}, {k: d[k] for k in models}, w)
    assert np.allclose(out["M", "M"][:, 0], 1.0) and out["M", "M"].min() > 0.98
    print(cell, limit, "minimum resampled self-recovery", out["M", "M"].min(), flush=True)
    del out["M", "M"]
    assert (out["Mean", "M"] == 0).all() and (out["Mean", "Comp"] == 0).all()
    yield info, ix, "matched", out
    if limit == 500:
        u = np.searchsorted(ix, xp)
        assert np.array_equal(ix[u], xp)
        cand = {"XP": xps}
        cand.update({k: d[k][u] for k in ["M", "PR", "LDM", "DIC", "Ridge"]})
        sub = recovery(xp, {"Comp": d["Comp"][u], "M": d["M"][u]}, cand, g[:, xp])
        del sub["M", "M"]
        yield info, xp, "xp", sub
        with np.load(split_path(cell)) as b:
            jj = b["index"]
            assert np.array_equal(info.signature, b["names"])
            jloc = np.searchsorted(ix, jj)
            assert np.array_equal(ix[jloc], jj) and len(jj) in (1105, 1468)
            per = {}
            batch = {}
            plates = pd.read_table(V / f"sig_blocks_{cell}.tsv")
            assert np.array_equal(pos(plates.parent_key), jj)
            a = plates["block"].values
            assert len(np.unique(a)) == 5 * (29 if cell == cells[0] else 41)
            plate_w = draws(
                plates.plates.values, n=len(g) - 1, seed=11220 + cells.index(cell)
            ).astype("i4")
            same = recovery(
                jj,
                {"Comp": d["Comp"][jloc], "M": d["M"][jloc]},
                {k: d[k][jloc] for k in models},
                g[:, jj],
            )
            del same["M", "M"]
            for j, c in enumerate(("23", "13", "12"), 1):
                cand = {"M2": b["X_" + c]}
                cand.update({m: d[m][jloc] for m in models if m != "M"})
                cand.update(
                    {
                        "M1shared": b["X_" + str(j)],
                        "M1other_a": b["X_" + c[0]],
                        "M1other_b": b["X_" + c[1]],
                        "M2shared_a": b["X_" + "".join(sorted([str(j), c[0]]))],
                        "M2shared_b": b["X_" + "".join(sorted([str(j), c[1]]))],
                    }
                )
                for strata, tally in [(None, per), (a, batch)]:
                    refs = {"Comp1": b["Ref_" + str(j)]}
                    if strata is None:
                        refs.update(M1=b["X_" + str(j)])
                    use = (
                        cand
                        if strata is None
                        else {
                            k: v
                            for k, v in cand.items()
                            if k.startswith("M")
                            or k in ["PR", "LDM", "DIC", "Ridge", "ExPO", "TuneDIC"]
                        }
                    )
                    r = recovery(jj, refs, use, g[:, jj] if strata is None else plate_w, strata)
                    for (tag, ref), t in r.items():
                        if ref == "M1" and tag.startswith(("M1", "M2shared")):
                            continue
                        joint = "_" in tag
                        k = (tag.split("_")[0], ref)
                        tally[k] = tally.get(k, 0.0) + t / (6 if joint else 3)
            yield info, jj, "triplicate", {**per, **same}
            yield info, jj, "within_plate", batch


def summarize(y):
    a, b = np.quantile(y[1:], [0.025, 0.975])
    return dict(rho=y[0], lo=a, hi=b)


def collect(n):
    joint = np.flatnonzero(cohort_mask(cells[0]) | cohort_mask(cells[1]))
    kg = np.unique(groups[joint])
    g = np.zeros((n + 1, len(f)), dtype="i4")
    g[:, joint] = draws(f.iloc[joint].split_group.values, n=n, seed=729082)
    print("joint universe", len(joint), len(kg), flush=True)
    data = []
    summary = []
    for limit in [500, 1000]:
        cache = {}
        desc = {}
        for cell in cells:
            for info, ix, scope, out in regular(cell, limit, g):
                print(
                    cell,
                    limit,
                    scope,
                    "n",
                    len(ix),
                    "signatures",
                    len(info),
                    "tests",
                    len(out),
                    flush=True,
                )
                cache[cell, scope] = out
                desc[cell, scope] = [len(ix), len(np.unique(groups[ix]))]
        for scope in sorted({s for c, s in cache}):
            h = cache[cells[0], scope]
            assert h.keys() == cache[cells[1], scope].keys()
            for cell in cells if scope == "within_plate" else [*cells, "combined"]:
                nc, ng = desc.get((cell, scope), [np.nan, np.nan])
                unit = "scaffold"
                if scope == "within_plate":
                    unit = "plate_triplet"
                    ng = 29 if cell == cells[0] else 41
                by = (
                    cache[cell, scope]
                    if cell in cells
                    else {k: (h[k] + cache[cells[1], scope][k]) / 2 for k in h}
                )
                for (source, ref), values in by.items():
                    key = dict(
                        cell=cell,
                        scope=scope,
                        source=source,
                        reference=ref,
                        n=nc,
                        n_groups=ng,
                        unit=unit,
                        footprint=limit,
                        draws=n,
                    )
                    for q, v in enumerate(values):
                        d = info.iloc[q]
                        data.append(
                            dict(
                                **key,
                                collection=d.collection,
                                signature=d.signature,
                                landmarks=d.landmarks,
                                complement=d.complement,
                                **summarize(v),
                            )
                        )
                    refsource = "M2" if ref in ("M1", "Comp1") else "M"
                    for name, subset in [
                        ("Hallmark", info.collection == "Hallmark"),
                        ("PROGENy", info.collection == "PROGENy"),
                        ("All", info.eligible),
                    ]:
                        for m in (5, 10):
                            choose = (
                                subset & (info.landmarks >= m) & (info.complement >= m)
                            ).values
                            y = values[choose].mean(0)
                            row = dict(
                                **key,
                                collection=name,
                                minimum=m,
                                k=int(choose.sum()),
                                **summarize(y),
                            )
                            if (refsource, ref) in by:
                                delta = by[refsource, ref][choose].mean(0) - y
                                row.update(
                                    gap=delta[0],
                                    gap_lo=np.quantile(delta[1:], 0.025),
                                    gap_hi=np.quantile(delta[1:], 0.975),
                                )
                            for other, nm in [
                                ("M1other", "vs_single"),
                                ("M2", "vs_double"),
                                ("ExPO", "vs_expo"),
                            ]:
                                if (other, ref) in by:
                                    dlt = y - by[other, ref][choose].mean(0)
                                    row[nm] = dlt[0]
                                    row[nm + "_lo"], row[nm + "_hi"] = np.quantile(
                                        dlt[1:], [0.025, 0.975]
                                    )
                            summary.append(row)
    t = pd.DataFrame(data)
    x = pd.DataFrame(summary)
    assert not t.duplicated(
        ["cell", "scope", "source", "reference", "footprint", "collection", "signature"]
    ).any()
    assert np.isfinite(t.rho.values).all()
    t.to_csv(st / "signature_profiles.tsv", sep="\t", index=False)
    x.to_csv(st / "signature_recovery.tsv", sep="\t", index=False)
    print(
        x.query(
            'cell=="combined" and footprint==500 and scope=="matched" and collection=="All" and minimum==5'
        )
        .pivot(index="source", columns="reference", values="rho")
        .round(4)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-j", type=int, default=7)
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    set_num_threads(args.j)
    collect(args.draws)
