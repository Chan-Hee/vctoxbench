"""Check compression without changing the held-out compounds or the classifier.
Separate gene abundance matching, unsupervised principal components and nested model selection.
"""

from signature_assay import *
from readout import trained, exclusions, response, key
from scipy.linalg import eigh
from estimate import read, bootstrap_scores, interval, ST
from pair_rank import draws
from scipy.stats import rankdata


def matched(cell, m):
    return cache / f"{cell}_matched_{m}.npy"


def kpath(cell, m):
    return cache / f"{cell}_rankgram_{m}.npy"


def sensitivity_path(c, e):
    return V / f"path_sens_{c}_{e}.npz"


def matched_auc(c, e):
    return V / f"path_matched_{c}_{e}.tsv"


def pca_input(task):
    cell, model = task
    ix, x = getmat(short[cell] + model, False)
    shape = "Whole" if model == "Whole" else "M"
    r = centered(x) / x.shape[1]
    # Any centering across compounds and all eigensolutions are training-fold only.
    # This matrix stores inner products of ranks computed within each compound.
    np.save(kpath(cell, model), r @ r.T)
    if model not in ("M", "Whole"):
        return cell, model, len(ix)
    genes, lm, pick = axes()
    g = pd.read_table(V / "gene_panels.tsv")
    assert np.array_equal(genes.hgnc_id, g.hgnc_id)
    labels = (g.HepaRG_decile * 100 + g.MCF7_decile).values[pick[shape]]
    subsets = [np.flatnonzero(labels == j) for j in np.unique(labels)]
    rng = np.random.default_rng(551107)
    mat, scale = design(shape)
    order = np.arange(len(labels))
    out = np.empty((101, len(ix), len(scale)))
    q = mat.tocoo()
    for j in range(len(out)):
        if j:
            for sub in subsets:
                order[sub] = rng.permutation(sub)
        assert np.array_equal(labels, labels[order]) and len(np.unique(order)) == len(order)
        projection = csr_matrix((q.data, (q.row, order[q.col])), shape=q.shape)
        out[j] = (projection @ r.T).T * scale * len(labels)
    with np.load(path(cell)) as z:
        assert np.array_equal(ix, z["index"])
        d = z["X_" + model]
        assert np.allclose(out[0], d, atol=2e-12, rtol=0)
        out[0] = d
    np.save(matched(cell, model), out)
    return cell, model, len(ix)


def components(a, b, k):
    # Dual PCA on training rows. The cross product never uses a held-out mean or response scale.
    h = k[np.ix_(a, a)]
    g = k[np.ix_(b, a)]
    mu = h.mean(0)
    h = h - mu[None] - mu[:, None] + mu.mean()
    g = g - mu[None] - g.mean(1)[:, None] + mu.mean()
    v, e = eigh(h, subset_by_index=[len(a) - 62, len(a) - 1], check_finite=True, driver="evr")
    assert v.min() > 0 and np.mean(abs((h @ e) - e * v[None])) < 1e-8
    return e * np.sqrt(v)[None], g @ (e / np.sqrt(v)[None])


def learnt_path(cell, outer, method):
    return cache / f"{cell}_nested_{outer}_{method}.npz"


def prepare_learned(job):
    cell, outer, method = job
    dest = learnt_path(*job)
    if dest.exists():
        return job
    s = Split(cell, None, outer)
    a = {}
    with np.load(path(cell)) as z:
        for ex in exclusions:
            ix, r = response(s, short[cell] + method, ex)
            _, te = s.parts(ex)
            assert np.array_equal(ix, te)
            a[key(ex) + "_ix"] = ix
            a[key(ex)] = score(r)
            if not ex:
                expected = z["X_" + method][local_index(z["index"], ix)]
                assert np.max(np.abs(a[key(ex)] - expected)) < 1e-13
    save_npz(dest, **a)
    return job


def learned(s, method):
    p = np.full(N, np.nan)
    with np.load(learnt_path(s.cohort, s.i, method)) as z:

        def values(ex, q):
            h = key(ex)
            return z[h][local_index(z[h + "_ix"], q)]

        for ex in exclusions[:5]:
            tr, te = s.parts(ex)
            avail = [k for k in s.blocks if k not in ex]
            ts = np.concatenate([s.blocks[j] for j in avail])
            assert np.array_equal(np.sort(ts), tr)
            m = np.concatenate([values(ex + (j,), s.blocks[j]) for j in avail])[np.argsort(ts)]
            p[te] = logit(m, s.y[tr], values(ex, te))
    return p[np.r_[s.tr, s.test]]


def features(st, methods):
    s = st.s
    c = s.cohort
    h = short[c]
    ix = np.flatnonzero(cohort_mask(c))
    pred = {}
    bproj = {}
    with np.load(path(c)) as z:
        for m in work:
            gram = np.load(kpath(c, m), mmap_mode="r")
            p = np.full(N, np.nan)
            preds = {}
            if m in ["PR", "LDM"]:
                x = z["X_" + m]
            for ex in exclusions:
                tr, te = s.parts(ex)
                a, b = local_index(ix, tr), local_index(ix, te)
                if len(ex) < 2:
                    v, q = components(a, b, gram)
                    p[te] = logit(v, s.y[tr], q)
                if m in ["PR", "LDM"]:
                    scores = logit(x[a], s.y[tr], x[b])
                    preds[key(ex)] = (te, scores)
            pred["PCA_" + m] = p[st.order]
            if m in ["PR", "LDM"]:
                mat = np.full(N, np.nan)
                values = []
                for ex in exclusions[:5]:
                    ix0, val = preds[key(ex)]
                    mat[ix0] = val
                    res = []
                    for j, uu in s.blocks.items():
                        if j in ex:
                            continue
                        ind, ss = preds[key(ex + (j,))]
                        res.append(roc_auc_score(s.y[uu], ss[local_index(ind, uu)]))
                    values.append(np.mean(res))
                bproj[m] = (mat[st.order], np.array(values))
    v = st.choices[h + "V"]["idx"][st.source]
    pred["PCA_V"] = np.choose(v, [pred["PCA_PR"], pred["PCA_LDM"]])
    selection = (bproj["PR"][1] < bproj["LDM"][1]).astype(int)
    for tag, sel in [("Check", v), ("Nested", selection[st.source])]:
        pred[tag + "_V"] = np.choose(sel, [bproj[m][0] for m in ["PR", "LDM"]])
    for method in methods:
        pred["Sig_" + method] = learned(s, method)
    return pred, selection


def calibrate(st, p):
    y = st.s.y[st.s.tr]
    r = st.training_n
    vals = {}
    for mode in ["RNA", "Q", "QS"]:
        use = st.ensemble.get(mode, [mode]) if mode != "RNA" else []
        v = np.column_stack([st.pred[t] for t in use] + [p])
        vals[mode] = logit(v[:r], y, v[r:])
    return vals


def run(job):
    c, e, o, stage, methods = job
    st = stacker(c, e, o, stage)
    pred, sel = features(st, methods)
    u = local_index(np.flatnonzero(cohort_mask(c)), st.order)
    src = st.source
    spl = st.s
    y = spl.y[st.order]
    output = {m + "_" + k: v for k, t in pred.items() for m, v in calibrate(st, t).items()}
    a = {}
    for m in ["M", "Whole"]:
        q = np.load(matched(c, m), mmap_mode="r")
        for b in range(len(q)):
            x = q[b, u]
            p = np.full(len(src), np.nan)
            for j in range(5):
                train = (src != 0) & (src != j)
                held = src == j
                p[held] = logit(x[train], y[train], x[held])
            for mode, v in calibrate(st, p).items():
                a.setdefault(mode + "_" + m, []).append(v)
    with np.load(assay_path(c, e)) as z:
        check = dict(zip(z["columns"], z["pred"][local_index(z["index"], spl.test)].T))
        for k, v in a.items():
            assert np.allclose(check[k], v[0], atol=1.0e-12, rtol=1.0e-12)
        for name in ["RNA", "Q", "QS"]:
            assert np.allclose(
                check[name + "_V"], output.pop(name + "_Check_V"), atol=1.0e-12, rtol=1.0e-12
            )
    return c, e, o, spl.test, output, a, sel


def fit(stage, methods, workers):
    tic = time.time()
    pool = {}
    with mp.Pool(workers, maxtasksperchild=8) as w:
        jobs = itertools.product(cells, eps, range(1, 6), [stage], [methods])
        for j, (c, e, o, u, p, a, s) in enumerate(w.imap_unordered(run, jobs)):
            pool.setdefault((c, e), []).append((u, p, a, o, s))
            print(j + 1, c, e, o, len(u), round(time.time() - tic, 1), flush=True)
            if len(pool[c, e]) == 5:
                done = pool.pop((c, e))
                order = np.argsort(np.concatenate([r[0] for r in done]))
                ix = np.concatenate([r[0] for r in done])[order]
                assert np.array_equal(ix, np.flatnonzero(cohort_mask(c, e)))
                matrix = np.concatenate([np.column_stack([r[1][q] for q in p]) for r in done])[
                    order
                ]
                choices = np.stack([r[4] for r in sorted(done, key=lambda a: a[3])])
                save_npz(
                    sensitivity_path(c, e), index=ix, columns=list(p), pred=matrix, choices=choices
                )
                y = f.loc[ix, e].values.astype(int)
                auc = {}
                for k in a:
                    v = np.concatenate([np.stack(r[2][k]).T for r in done])[order]
                    auc[k] = [roc_auc_score(y, arm) for arm in v.T]
                out = pd.DataFrame(auc)
                out.insert(0, "assignment", np.arange(len(out)))
                out.to_csv(matched_auc(c, e), sep="\t", index=False)
    assert not pool


def summarize(stage, methods):
    stack = {}
    null = {}
    rows = []
    perms = []
    ix = np.flatnonzero(
        (cohort_mask(cells[0]) | cohort_mask(cells[1])) & f[eps].notna().any(axis=1).values
    )
    assert len(ix) == 1839
    w = draws(f.iloc[ix].split_group.values, n=5000, seed=20261218)
    for c, e in itertools.product(cells, eps):
        b, _ = read(c, e, stage)
        h = short[c]
        with np.load(sensitivity_path(c, e)) as z:
            assert np.array_equal(z["index"], b.index)
            v = dict(zip(z["columns"], z["pred"].T))
            assert all("Q_Sig_" + m in v for m in methods)
        with np.load(assay_path(c, e)) as z:
            assert np.array_equal(z["index"], b.index)
            y0 = dict(zip(z["columns"], z["pred"].T))
        ww = w[:, local_index(ix, b.index.to_numpy())]
        y = b.y.to_numpy(int)

        def calc(v):
            return bootstrap_scores(y, v, ww)

        bas = {k: calc(b[k].values) for k in ["Q", "QS"]}
        # Each sensitivity is compared with its own parent, and the unchanged structure score.
        for k, t in v.items():
            mode, ty, m = k.split("_")
            q = bas["QS" if mode == "QS" else "Q"]
            u = calc(t)
            aux = mode + "_" + m
            if ty == "Sig":
                ref = h + m if mode == "RNA" else mode + "+" + h + m
                if ref not in b:
                    assert mode == "QS" or stage != "all"
                    alt = None
                else:
                    alt = calc(b[ref].values)
            else:
                alt = calc(y0[aux])
            met = dict(
                cell=c,
                endpoint=e,
                mode=mode,
                kind=ty,
                source=m,
                n=len(y),
                positive=y.sum(),
                auc=u[0],
                baseline=q[0],
            )
            for key0, score0 in [
                ("gain", u - q),
                ("difference", u - alt if alt is not None else None),
            ]:
                if score0 is None:
                    continue
                met[key0] = score0[0]
                met[key0 + "_lo"], met[key0 + "_hi"] = interval(score0[1:])
                stack.setdefault((k, key0), []).append(score0)
            rows.append(met)
        d = pd.read_table(matched_auc(c, e), float_precision="round_trip").set_index("assignment")
        for k in d:
            mode, model = k.split("_")
            assert abs(d.at[0, k] - roc_auc_score(y, y0[k])) < 1e-12
            r = d[k].values - bas["QS" if mode == "QS" else "Q"][0]
            null.setdefault(k, []).append(r)
        print(c, e, len(v), flush=True)
    out = []
    perm0 = []
    from signature_stats import randomized

    for cell, sel in [("combined", slice(None)), ("HepaRG", slice(0, 6)), ("MCF7", slice(6, 12))]:
        for (k, key0), parts in stack.items():
            assert len(parts) == 12
            mode, ty, model = k.split("_")
            v = np.stack(parts[sel])
            a = v.mean(0)
            lo, hi = interval(a[1:])
            out.append(
                dict(
                    cell=cell,
                    mode=mode,
                    kind=ty,
                    source=model,
                    metric=key0,
                    n_tasks=len(v),
                    higher=int(sum(v[:, 0] > 0)),
                    mean=a[0],
                    lo=lo,
                    hi=hi,
                )
            )
        for k, parts in null.items():
            mode, model = k.split("_")
            z = np.stack(parts[sel]).mean(0)
            perms.append(dict(cell=cell, mode=mode, source=model, **randomized(z)))
            perm0.extend(
                [
                    dict(cell=cell, mode=mode, source=model, assignment=i, gain=v)
                    for i, v in enumerate(z)
                ]
            )
    pd.DataFrame(rows).to_csv(ST / "signature_sensitivities.tsv", sep="\t", index=False)
    pd.DataFrame(out).to_csv(ST / "signature_sensitivity_macro.tsv", sep="\t", index=False)
    pd.DataFrame(perms).to_csv(ST / "signature_matched.tsv", sep="\t", index=False)
    pd.DataFrame(perm0).to_csv(ST / "signature_matched_null.tsv", sep="\t", index=False)
    print(pd.DataFrame(out).query('cell=="combined" and metric=="gain" and mode=="Q"').round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--controls", action="store_true")
    p.add_argument("--responses", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--available", action="store_true")
    p.add_argument("--stage", default="all")
    p.add_argument("-j", type=int, default=8)
    a = p.parse_args()
    cache.mkdir(exist_ok=True, parents=True)
    methods = [
        tag
        for tag, v in trained.items()
        if (not a.available or len(list((W / "rna/main" / v).glob("*/*/response.npz"))) == 55)
    ]
    print("Using", methods, flush=True)
    if a.controls or a.responses:
        with mp.Pool(a.j, maxtasksperchild=18) as pool:
            if a.controls:
                for x in pool.imap_unordered(pca_input, itertools.product(cells, work)):
                    print(x, flush=True)
            if a.responses:
                for x in pool.imap_unordered(
                    prepare_learned, itertools.product(cells, range(1, 6), methods)
                ):
                    print(x, flush=True)
    if a.fit:
        fit(a.stage, methods, a.j)
    if a.estimate:
        summarize(a.stage, methods)
