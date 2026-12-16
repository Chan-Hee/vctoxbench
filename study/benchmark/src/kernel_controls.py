"""Matched structural-input kernels and trace-scaled kernel fusion under identical nesting."""

from kernel_mix import *

controls = ["FFP", "MoL", "Gcn"]
both = gens + controls


def centered(aa, ba, target):
    v = aa.mean(0)
    dc = v.mean()
    u = aa - v[:, None] - v[None, :] + dc
    t = ba - v[None, :] - ba.mean(1)[:, None] + dc
    scale = target / np.diag(u).mean()
    assert scale > 0 and np.isfinite(scale)
    assert abs(np.diag(scale * u).mean() - target) < 1e-11
    assert np.max(abs(u.mean(0))) < 1e-10 and np.max(abs(t.mean(1))) < 1e-10
    return u * scale, t * scale, scale


def score_matched(job, replicate=False):
    c, e, i = job
    h = contexts(c)
    s = Split(c, e, i)
    part = "km_repeat" if replicate else "cmix"
    assert h in ("H", "F") and ((c not in cells) == replicate)
    if outpath(s, part).exists():
        return s.key + " cached"
    t0 = time.time()
    x = fp[s.sel].astype("f4")
    k = kernel(x, x)
    keys = [("SVM", None, 0.0, cost) for cost in costs]
    normed = {}
    grams = {}
    for m in both:
        a, b = read_x((h if m not in ["FFP", "MoL"] else "") + m)
        v = b[local_index(a, s.sel)].astype("f8")
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        assert norm.min() > 0
        sig = v / norm
        normed[m] = sig
        grams[m] = sig @ sig.T
    # Include raw predictions as an internal check against the earlier pilot.
    assignments = [(typ, m, w) for typ in ["Mix", "Bal"] for m in both for w in weights[1:]]
    keys.extend((typ, m, w, cost) for typ, m, w in assignments for cost in costs)
    direct = {}
    scales = []
    if not replicate:
        with np.load(outpath(s, "chemical")) as u:
            standard_utility = u["utility"][:, 6:9]
    with np.load(W / "qfit" / (s.key + "_classic.npz")) as ref:
        for ex in exclusions:
            tr, te = s.parts(ex)
            a = local_index(s.sel, tr)
            b = local_index(s.sel, te)
            y = s.y[tr]
            assert np.array_equal(ref[key(ex) + "_ix"], te)
            cols = [ref[key(ex)][:, 6:9]]
            kab = k[np.ix_(a, a)]
            keb = k[np.ix_(b, a)]
            target = 1.0 - kab.mean(dtype=float)
            assert 0 < target <= 1
            for typ in ["Mix", "Bal"]:
                fs = []
                for m in both:
                    mat = grams[m]
                    u = mat[np.ix_(a, a)]
                    t = mat[np.ix_(b, a)]
                    if typ == "Bal":
                        u, t, fac = centered(u, t, target)
                        fs.append(fac)
                        if not ex:
                            sig = normed[m]
                            cen = sig - sig[a].mean(0, keepdims=True)
                            assert np.allclose(t, fac * (cen[b] @ cen[a].T), rtol=1e-7, atol=1e-9)
                    for w in weights[1:]:
                        km = (1.0 - w) * kab + w * u
                        ke = (1.0 - w) * keb + w * t
                        pred = [
                            expit(
                                SVC(C=v, kernel="precomputed", cache_size=500)
                                .fit(km, y)
                                .decision_function(ke)
                            )
                            for v in costs
                        ]
                        cols.append(np.stack(pred, axis=1))
                if fs:
                    scales.append(fs)
            direct[key(ex)] = (te, np.column_stack(cols))
    groups0 = {m: [m] for m in both}
    groups0.update({"V": gens[:2], "V3": gens[:3], "Ctrl": controls[:2], "Ctrl3": controls})
    specs = {}
    for tag in ["Mix", "Bal"]:
        for m, pool in groups0.items():
            specs[h + tag + m] = [
                j
                for j, (typ, model, w, cost) in enumerate(keys)
                if typ == "SVM" or (typ == tag and model in pool)
            ]
            assert len(specs[h + tag + m]) == 3 + len(pool) * 12
    names = list(specs)
    z = np.full((N, len(names)), np.nan)
    utility = np.zeros((5, len(names)))
    best = np.zeros((5, len(names)), int)
    for r, ex in enumerate(exclusions[:5]):
        acc = []
        for j, b in s.blocks.items():
            if j in ex:
                continue
            a, pred = direct[key(ex + (j,))]
            mat = pred[local_index(a, b)]
            acc.append([roc_auc_score(s.y[b], p) for p in mat.T])
        avg = np.mean(acc, axis=0)
        if not replicate:
            assert np.allclose(avg[:3], standard_utility[r], rtol=0, atol=1.0e-14)
        ii, v = direct[key(ex)]
        for col, field in enumerate(names):
            idx = specs[field]
            win = idx[np.argmax(avg[idx])]
            z[ii, col] = v[:, win]
            best[r, col] = win
            utility[r, col] = avg[win]
    # Confirm exact recovery of the three response kernels and both selectors, inspect raw prediction equality.
    if replicate:
        keep = list(range(len(names)))
    else:
        with np.load(outpath(s, "kernels")) as orig:
            at = orig["index"]
            assert np.array_equal(at, np.r_[s.tr, s.test])
            keep = []
            for j, nm in enumerate(names):
                if nm not in orig["columns"]:
                    keep.append(j)
                    continue
                r = list(orig["columns"]).index(nm)
                assert np.allclose(z[at, j], orig["raw"][:, r], rtol=0, atol=1.0e-12), s.key
                assert np.allclose(utility[:, j], orig["utility"][:, r], rtol=0, atol=1.0e-14)
        assert len(keep) == len(names) - 6
    commit(
        s,
        part,
        [names[j] for j in keep],
        z[:, keep],
        utility[:, keep],
        dict(
            idx=best[:, keep],
            type=[k[0] for k in keys],
            method=[k[1] or "SVM" for k in keys],
            weight=[k[2] for k in keys],
            cost=[k[3] for k in keys],
            variables=both,
            scales=np.asarray(scales),
            excluded=[key(ex) for ex in exclusions],
        ),
    )
    return (s.key, round(time.time() - t0, 1))


def repeat_job(job):
    read_features(Split(*job), "repDIC")
    return score_matched(job, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-j", type=int, default=6)
    p.add_argument("--resplits", action="store_true")
    a = p.parse_args()
    cs = (
        cells
        if not a.resplits
        else ["omitHepaRG", "omitMCF7"] + [c for c in repeatsets if not c.endswith("both")]
    )
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=5) as pool:
        for r in pool.imap_unordered((repeat_job if a.resplits else score_matched), tasklist(cs)):
            print(r, flush=True)
