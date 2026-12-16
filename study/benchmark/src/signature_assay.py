"""Does compressing the response to gene sets change what it contributes?
Every new classifier sees only eligible training labels. The baseline remains fixed.
"""

from signature_profiles import *
from combine import Split, Stacker, logit, local_index
from sklearn.metrics import roc_auc_score
import itertools, time

cache = root / "signatures"
work = ["M", "PR", "LDM", "DIC", "Whole"]
track = ["V", *work]


def perm_path(cell, model):
    return cache / f"{cell}_{model}.npy"


def assay_path(cell, e):
    return V / f"sig_assay_{cell}_{e}.npz"


def assay_null(cell, e):
    return V / f"sig_null_{cell}_{e}.tsv"


def specificity_path(cell, m):
    return V / f"sig_permuted_{cell}_{m}.npz"


def permute(item):
    cell, model = item
    if model == "ExPO":
        ix = np.flatnonzero(cohort_mask(cell))
        x = predicted(cell, model, ix).mean(1)
    else:
        ix, x = getmat(short[cell] + model, False)
    with np.load(path(cell)) as z:
        assert np.array_equal(ix, z["index"])
        obs = z["X_" + model]
        ref = z["X_Comp"]
    shape = "Whole" if model == "Whole" else "M"
    assignments = permutations()
    if shape == "Whole":
        rng = np.random.default_rng(171163)
        assignments = np.stack(
            [np.arange(x.shape[1])]
            + [rng.permutation(x.shape[1]) for j in range(len(assignments) - 1)]
        )
    r = centered(x)
    t = np.empty((len(assignments), *obs.shape))
    # Permute columns of the sparse gene-set operator, never scores across compounds.
    mat, scale = design(shape)
    for a, p in enumerate(assignments):
        y = mat.tocoo()
        q = csr_matrix((y.data, (y.row, p[y.col])), shape=mat.shape)
        t[a] = (q @ r.T).T * scale
        if a < 2:
            assert np.allclose(t[a], project(r[:, p], shape), atol=1.0e-13, rtol=0)
    assert np.array_equal(obs, t[0])
    np.save(perm_path(cell, model), t)
    if shape == "M":
        # Hold the independent, non-landmark reference fixed across all random mappings.
        rho = np.zeros((len(t), obs.shape[1]))

        def scaled(a):
            z = rankdata(a, axis=-1) - (a.shape[-1] + 1) / 2
            norm = np.linalg.norm(z, axis=-1, keepdims=True)
            return np.divide(z, norm, out=np.zeros_like(z), where=norm > 0)

        for k in range(1, 6):
            j = np.flatnonzero(folds[ix, 0] == k)
            y = scaled(ref[j].T)
            for u, q in enumerate(t):
                rho[u] += np.sum(scaled(q[j].T) * y, axis=-1) * (len(j) / len(ix))
        save_npz(specificity_path(cell, model), rho=rho)
    return cell, model, t.shape


def inputs(cell):
    return {m: np.load(perm_path(cell, m), mmap_mode="r") for m in work}


def stacker(cell, e, o, stage):
    s = Split(cell, e, o)
    st = Stacker(s, ["chemical", "core", "whole"])
    st.choose()
    h = short[cell]
    st.add("Q")
    st.add("QS")
    for k in track:
        st.add("Q", h + k)
        st.add("QS", h + k)
        st.add(h + k)
    with np.load(W / "scores" / stage / (s.key + ".npz")) as z:
        assert np.array_equal(z["index"], s.test)
        ref = dict(zip(z["columns"].astype(str), z["pred"].T))
    for k, p in st.scores.items():
        if k not in ref:
            assert stage != "all" and k.startswith("QS+")
        else:
            assert np.allclose(p, ref[k], atol=1e-12, rtol=0), k
    return st


def crossfit(st, h, panels):
    sl = st.s
    v = st.choices[h + "V"]
    assert list(v["columns"]) == [h + "PR", h + "LDM"]
    stack = {}
    out = {}
    src = st.source
    y = sl.y[st.order]
    assert np.all(y[src != 0] >= 0) and np.all(y[src == 0] == -1)
    blocks = [(np.flatnonzero((src > 0) & (src != k)), np.flatnonzero(src == k)) for k in range(5)]
    for key, x in panels.items():
        pred = np.zeros(len(src))
        for tr, te in blocks:
            pred[te] = logit(x[tr], y[tr], x[te])
        stack[key] = pred
    stack["V"] = np.choose(v["idx"][src], [stack["PR"], stack["LDM"]])
    tr, te = blocks[0]
    for k in track:
        x = stack[k]
        for mode in ["RNA", "Q", "QS"]:
            cols = st.ensemble.get(mode, [mode]) if mode != "RNA" else []
            feats = np.column_stack([st.pred[j] for j in cols] + [x])
            out[mode + "_" + k] = logit(feats[tr], y[tr], feats[te])
    return out


def part(task):
    cell, e, o, stage, indices = task
    st = stacker(cell, e, o, stage)
    x = inputs(cell)
    h = short[cell]
    block = local_index(np.flatnonzero(cohort_mask(cell)), st.order)
    out = []
    for k in indices:
        panels = {m: p[k, block] for m, p in x.items()}
        z = crossfit(st, h, panels)
        out.append(np.stack(list(z.values()), axis=1))
    return cell, e, o, indices, st.s.test, np.stack(out), list(z)


def predict(stage, j):
    todo = []
    # Each worker maintains the same train, calibration and test partitions for a whole batch of permutations.
    for cell, e, o in itertools.product(cells, eps, range(1, 6)):
        todo.append((cell, e, o, stage, np.arange(101)))
    tic = time.time()
    bins = {}
    with mp.Pool(j, maxtasksperchild=10) as workers:
        for a, (cell, e, o, u, ix, arr, keys) in enumerate(
            workers.imap_unordered(part, todo, chunksize=1)
        ):
            print(a + 1, len(todo), cell, e, o, arr.shape, round(time.time() - tic, 1), flush=True)
            tag = cell, e
            if tag not in bins:
                bins[tag] = []
            bins[tag].append((ix, arr))
            if len(bins[tag]) == 5:
                data = bins.pop(tag)
                ii = np.concatenate([d[0] for d in data])
                order = np.argsort(ii)
                iy = ii[order]
                assert np.array_equal(iy, np.flatnonzero(cohort_mask(cell, e)))
                pp = np.concatenate([d[1] for d in data], axis=1)[:, order]
                assert np.isfinite(pp).all() and pp.min() >= 0 and pp.max() <= 1
                # Retain per-compound scores under the correct assignment and the 100 control AUROCs.
                save_npz(assay_path(cell, e), index=iy, pred=pp[0], columns=keys)
                ys = f.loc[iy, e].values.astype(int)
                auc = np.array([[roc_auc_score(ys, col) for col in part.T] for part in pp])
                temp = pd.DataFrame(auc, columns=keys)
                temp.insert(0, "assignment", u)
                temp.to_csv(assay_null(cell, e), sep="\t", index=False)
    assert not bins


def check(stage):
    for c, e, o in itertools.product(cells, eps, range(1, 6)):
        st = stacker(c, e, o, stage)
        using = local_index(np.flatnonzero(cohort_mask(c)), st.order)
        with np.load(path(c)) as s:
            q = crossfit(st, short[c], {m: s["X_" + m][using] for m in work})
        with np.load(assay_path(c, e)) as z:
            assert list(z["columns"]) == list(q)
            p = z["pred"][local_index(z["index"], st.s.test)]
            assert np.allclose(p, np.stack(list(q.values()), axis=1), atol=1.0e-11, rtol=0)
    print("Independent replay of all 60 score sets and matched structural comparators passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stage", default="all")
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args()
    if a.build:
        cache.mkdir(exist_ok=True, parents=True)
        with mp.Pool(a.j) as pool:
            for item in pool.imap_unordered(permute, itertools.product(cells, work + ["ExPO"])):
                print(item, flush=True)
    if a.fit:
        predict(a.stage, a.j)
    if a.check:
        check(a.stage)
