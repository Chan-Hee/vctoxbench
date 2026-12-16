"""Identify generators by training-only profile agreement, identification, or assay discrimination.
The prepare step uses trained inner profiles. Its fold summaries are the compact inputs to the replay.
"""

from fidelity import *

families = {
    "PR": ["PR", "RPR", "TunePR"],
    "LDM": ["LDM", "RLDM", "TuneLDM"],
    "DIC": ["DIC", "RDIC", "TuneDIC"],
    "CPA": ["CPA"],
    "ExPO": ["ExPO"],
    "LPM": ["LPM", "sLPM"],
    "CG": ["CG", "LoRA"],
    "DCE": ["DCE", "sL"],
}
order = sum(families.values(), [])
assert len(order) == 17 and set(order) == set(trained) | set(fixed)


def one(task):
    c, o, inner = task
    h = short[c]
    s = Split(c, None, o)
    ii = s.blocks[inner]
    assert not np.intersect1d(groups[ii], groups[s.test]).size
    ids0, y = getmat(h + "M", False)
    y = norm(y[local_index(ids0, ii)])
    rows = []
    for m in order:
        if m in fixed:
            jj, v = getmat(h + m, False)
            v = v[local_index(jj, ii)]
        else:
            jj, v = response(s, h + m, (inner,))
            assert np.array_equal(jj, ii)
            path = W / "rna/main" / trained[m] / str(o) / key((inner,)) / "response.npz"
            with np.load(path) as z:
                assert not np.intersect1d(z["tr"], z["te"]).size
                use = folds[z["mol"], o]
                assert np.all(use == inner)
        sim = norm(v) @ y.T
        assert np.isfinite(sim).all()
        rid, _ = retrieve(sim)
        assert 0.49 <= rid.mean() <= 0.51 or m not in ("LPM", "sLPM")
        rows.append(
            dict(
                cell=c,
                outer=o,
                inner=inner,
                model=m,
                n=len(ii),
                rho=np.diag(sim).mean(),
                id=rid.mean(),
            )
        )
    return rows


def accuracy(task):
    c, e, o = task
    h = short[c]
    s = Split(c, e, o)
    assert (s.y[s.test] == -1).all()
    rows = []
    for family in ["core"] + list(trained):
        with np.load(outpath(s, family)) as z:
            ii = z["index"]
            assert np.array_equal(ii, np.r_[s.tr, s.test])
            for col, scores, stored in zip(z["columns"], z["raw"].T, z["utility"][0]):
                if col[1:] not in order:
                    continue
                vals = []
                for j, b in s.blocks.items():
                    ix = local_index(s.tr, b)
                    auc = roc_auc_score(s.y[b], scores[ix])
                    rows.append(
                        dict(
                            cell=c, endpoint=e, outer=o, inner=j, model=col[1:], n=len(ix), auc=auc
                        )
                    )
                    vals.append(auc)
                assert abs(np.mean(vals) - stored) < 1e-13, (s.key, col, vals, stored)
    assert len(rows) == 4 * len(order)
    return rows


def prepare(n):
    with mp.get_context("fork").Pool(n, maxtasksperchild=8) as pool:
        for nm, fun, tasks in [
            ("expression", one, itertools.product(cells, range(1, 6), range(1, 5))),
            ("assay", accuracy, itertools.product(cells, eps, range(1, 6))),
        ]:
            vals = pool.map(fun, list(tasks), chunksize=1)
            t = pd.DataFrame(sum(vals, []))
            t.to_csv(W / "validation" / ("selector_" + nm + ".tsv"), sep="\t", index=False)
            print(nm, len(t), flush=True)


if __name__ == "__main__":
    prepare(int(sys.argv[1]))
