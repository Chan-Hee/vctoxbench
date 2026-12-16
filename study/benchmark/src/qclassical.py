"""Conventional QSAR grid. Cache distinct training partitions, with omitted blocks used only for inference."""

from base import *
from itertools import combinations
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from scipy.special import expit
import time, multiprocessing as mp, argparse, warnings
from sklearn.exceptions import ConvergenceWarning

warnings.simplefilter("error", ConvergenceWarning)
cfgq = cfg["qsar_grid"]
exclusions = [x for j in range(3) for x in combinations(range(1, 5), j)]
qnames = [
    k + str(v)
    for k, g in [
        ("LR", "logistic_C"),
        ("kNN", "knn_neighbors"),
        ("SVM", "svm_C"),
        ("RF", "rf_min_leaf"),
    ]
    for v in cfgq[g]
]


def kernel(a, b):
    t = a @ b.T
    return np.clip(t / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - t, 1), 0, 1)


def job(arg):
    cohort, ep, i = arg
    start = time.time()
    spl = Split(*arg)
    target = W / "qfit" / (spl.key + "_classic.npz")
    if target.exists():
        return spl.key + " cached"
    cached = target.with_suffix("")
    cached.mkdir(exist_ok=True, parents=True)
    matrices = {}
    trall = spl.sel
    tfp = fp[trall].astype("f4")
    kk = kernel(tfp, tfp)
    loc = np.full(N, -1)
    loc[trall] = np.arange(len(trall))
    assert np.allclose(np.diag(kk), 1)
    for exc in exclusions:
        idx = "x" + "".join(map(str, exc))
        tmp = cached / (idx + ".npz")
        tr, te = spl.parts(exc)
        if tmp.exists():
            with np.load(tmp) as r:
                assert np.array_equal(te, r["rows"]) and np.array_equal(tr, r["train"])
                results = r["pred"]
        else:
            x = desc[tr]
            y = spl.y[tr]
            assert y.min() >= 0 and (spl.fold[tr] > 0).all()
            qs = []
            for val in cfgq["logistic_C"]:
                mod = make_pipeline(StandardScaler(), LogisticRegression(C=val, max_iter=3000))
                qs.append(mod.fit(x, y).predict_proba(desc[te])[:, 1])
            km, kt = kk[np.ix_(loc[tr], loc[tr])], kk[np.ix_(loc[te], loc[tr])]
            for val in cfgq["knn_neighbors"]:
                qs.append(
                    KNeighborsClassifier(n_neighbors=val, metric="precomputed")
                    .fit(1 - km, y)
                    .predict_proba(1 - kt)[:, 1]
                )
            for val in cfgq["svm_C"]:
                qs.append(
                    expit(
                        SVC(C=val, kernel="precomputed", cache_size=500)
                        .fit(km, y)
                        .decision_function(kt)
                    )
                )
            fx, fz = fp[tr].astype("f4"), fp[te].astype("f4")
            for val in cfgq["rf_min_leaf"]:
                rf = []
                for seed in seeds:
                    model = RandomForestClassifier(
                        n_estimators=cfgq["rf_trees"],
                        min_samples_leaf=val,
                        n_jobs=1,
                        random_state=seed,
                    )
                    rf.append(model.fit(fx, y).predict_proba(fz)[:, 1])
                qs.append(np.mean(rf, axis=0))
            results = np.stack(qs, axis=-1)
            assert np.isfinite(results).all() and 0 <= results.min() and results.max() <= 1
            save_npz(tmp, rows=te, train=tr, pred=results)
        matrices[idx] = results
        matrices[idx + "_ix"] = te
    save_npz(target, **matrices, columns=np.array(qnames), key=spl.key)
    return f"{spl.key} {time.time() - start:.2f}s"


def tasklist(sets):
    return [
        (c, e, i)
        for c in sets
        for e in (eps[2:] if c.startswith("ncats") else ["Ames"] if c == "graphscreening" else eps)
        for i in range(1, 6)
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("-j", type=int, default=16)
    cli.add_argument("cohorts", nargs="+")
    opt = cli.parse_args()
    tasks = tasklist(opt.cohorts)
    start = time.time()
    print("starting", len(tasks), opt, flush=True)
    with mp.get_context("fork").Pool(opt.j, maxtasksperchild=10) as pool:
        for k, s in enumerate(pool.imap_unordered(job, tasks, chunksize=1)):
            print(k + 1, round(time.time() - start, 1), s, flush=True)
