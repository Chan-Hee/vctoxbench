"""Alternative response readouts on both measured and fixed profiles, fully nested."""

from readout import *
from itertools import combinations
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from scipy.special import expit
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler


def solvers(x, y, test):
    scaler = StandardScaler()
    a = scaler.fit_transform(x)
    b = scaler.transform(test)
    z = []
    for penalty in [1.0, 0.001, 0.01, 0.1, 10.0]:
        clf = LogisticRegression(C=penalty, solver="lbfgs", max_iter=3000)
        z.append(clf.fit(a, y).predict_proba(b)[:, 1])
    trk = rbf_kernel(a.astype("f8"), gamma=1.0 / a.shape[1])
    tek = rbf_kernel(b.astype("f8"), a.astype("f8"), gamma=1.0 / a.shape[1])
    for c in [1.0, 10.0]:
        clf = SVC(kernel="precomputed", C=c)
        z.append(expit(clf.fit(trk, y).decision_function(tek)))
    rf = []
    for seed in seeds:
        mod = RandomForestClassifier(
            n_estimators=500, min_samples_leaf=1, random_state=seed, n_jobs=1, max_features="sqrt"
        )
        rf.append(mod.fit(x, y).predict_proba(test)[:, 1])
    z.append(np.mean(rf, axis=0))
    result = np.column_stack(z)
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
    return result


tags = ["LR1", "LR0.001", "LR0.01", "LR0.1", "LR10", "SVM1", "SVM10", "RF"]


def worker(job):
    s = Split(*job)
    out = outpath(s, "flex")
    if out.exists():
        return (s.key, "cached")
    h = short[s.cohort]
    cols = [h + "Flex" + v for v in ["PR", "LDM", "DIC", "M"]]
    p = np.full((N, len(cols)), np.nan)
    util = np.zeros((5, len(cols)))
    choice = np.zeros((5, len(cols)), int)
    quality = np.zeros((5, len(cols), len(tags)))
    snap = W / "flex" / s.key
    start = time.time()
    with np.load(outpath(s, "core")) as ref:
        refcols = list(ref["columns"])
        refx = ref["raw"]
    for k, input0 in enumerate([h + m for m in ["PR", "LDM", "DIC", "M"]]):
        ii, x = read_x(input0)
        z = {}
        for ex in exclusions:
            a, b = s.parts(ex)
            path = snap / (input0 + "_" + key(ex) + ".npz")
            if path.exists():
                with np.load(path) as ar:
                    assert np.array_equal(ar["train"], a) and np.array_equal(ar["test"], b)
                    value = ar["raw"]
            else:
                u, v = local_index(ii, a), local_index(ii, b)
                value = solvers(x[u], s.y[a], x[v])
                save_npz(path, train=a, test=b, raw=value)
            z[key(ex)] = (b, value)
            if len(ex) <= 1:
                idx = pd.Index(np.r_[s.tr, s.test]).get_indexer(b)
                assert idx.min() >= 0 and np.allclose(
                    value[:, 0], refx[idx, refcols.index(input0)], atol=1e-8
                )
        for ex in exclusions[:5]:
            results = []
            for j in s.blocks:
                if j in ex:
                    continue
                val = s.blocks[j]
                query, pred = z[key(ex + (j,))]
                zz = pred[local_index(query, val)]
                results.append([roc_auc_score(s.y[val], score) for score in zz.T])
            perf = np.mean(results, 0)
            m = int(np.argmax(perf))
            b, v = z[key(ex)]
            p[b, k] = v[:, m]
            quality[sum(ex), k] = perf
            choice[sum(ex), k] = m
            util[sum(ex), k] = perf[m]
    commit(s, "flex", cols, p, util, dict(winner=choice, aucs=quality, rules=tags))
    return s.key, np.array(tags)[choice[0]].tolist(), round(time.time() - start, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", type=int, default=6)
    a = parser.parse_args()
    jobs = tasklist(cells)
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=6) as pool:
        for row in pool.imap_unordered(worker, jobs):
            print(row, flush=True)
