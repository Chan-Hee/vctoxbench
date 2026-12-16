"""Locked outer-test and nested calibration probabilities for chemical and RNA branches.
No fitted matrix returned by this module contains a target label. Letters H and F distinguish exposure contexts.
"""

from matrices import *
from qclassical import qnames, tasklist, exclusions
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from functools import lru_cache
import warnings, multiprocessing as mp, itertools

warnings.simplefilter("error", ConvergenceWarning)


def key(ex):
    assert len(set(ex)) == len(ex) and set(ex) <= set(range(1, 5))
    return "x" + "".join(map(str, sorted(ex)))


def logit(a, y, b, coefs=False):
    assert np.isfinite(a).all() and np.isfinite(b).all() and set(np.unique(y)) == {0, 1}
    clf = make_pipeline(StandardScaler(), LogisticRegression(**cfg["fixed_readout"]))
    model = clf.fit(a, y)
    z = model.predict_proba(b)[:, 1]
    assert np.isfinite(z).all()
    return (z, model.steps[-1][1].coef_[0]) if coefs else z


def outpath(spl, branch):
    return W / "outofsample" / branch / (spl.key + ".npz")


def commit(spl, branch, cols, p, utility, details=None):
    ii = np.r_[spl.tr, spl.test]
    zz = p[ii]
    assert (
        zz.shape == (len(ii), len(cols))
        and np.isfinite(zz).all()
        and 0 <= zz.min()
        and zz.max() <= 1
    )
    assert np.isfinite(utility).all() and utility.shape == (5, len(cols))
    save_npz(
        outpath(spl, branch), index=ii, columns=cols, raw=zz, utility=utility, **(details or {})
    )


def local_index(ii, b):
    jj = np.searchsorted(ii, b)
    assert np.array_equal(ii[jj], b)
    return jj


def read_chemical(spl):
    dest = outpath(spl, "chemical")
    if dest.exists():
        return
    base = W / "qfit" / spl.key
    with np.load(str(base) + "_classic.npz") as cl, np.load(str(base) + "_graph.npz") as gr:
        assert cl["key"] == spl.key and gr["key"] == spl.key
        assert np.array_equal(cl["columns"], qnames)
        columns = qnames + ["DMP"]
        p = np.full((N, len(columns)), np.nan)
        util = np.zeros((5, len(columns)))
        for ex in exclusions[:5]:
            k = key(ex)
            row = sum(ex)
            a, b = spl.parts(ex)
            assert np.array_equal(b, cl[k + "_ix"]) and np.array_equal(b, gr[k + "_ix"])
            p[b] = np.column_stack([cl[k], gr[k].mean(0)])
            auc = []
            for j in spl.blocks:
                if j in ex:
                    continue
                val = spl.blocks[j]
                jkey = key(ex + (j,))
                inds = local_index(cl[jkey + "_ix"], val)
                assert np.isin(val, a).all() and set(spl.y[val]) == {0, 1}
                z = np.column_stack([cl[jkey][inds], gr[k + "v" + str(j)].mean(0)])
                auc.append([roc_auc_score(spl.y[val], s) for s in z.T])
            util[row] = np.mean(auc, axis=0)
    commit(spl, "chemical", columns, p, util)


def contexts(cohort):
    return (
        "HF"
        if cohort.endswith("screening") or cohort.endswith("both")
        else (
            "H" if cohort.endswith("HepaRG") or fixed_support(cohort) in ["exact", "tsg"] else "F"
        )
    )


def raw_keys(cohort, part):
    cohort = fixed_support(cohort)
    if part == "xp_input":
        assert cohort.startswith("xp")
        return {
            h + m: h + m for h in contexts(cohort) for m in ["Unimol", "HG", "BothXP", "DrugXP"]
        }
    if part == "nested_shared":
        assert cohort == "both"
        return {
            h + m: h + m for h in "HF" for m in ["Whole", "HighM", "Magnitude", "Log", "ConcatM"]
        }
    opts = {}
    for h in contexts(cohort):
        if part == "core":
            if cohort == "exact":
                opts.update(
                    {"H" + model: "EH" + model for model in ["PR", "LDM", "M", "DIC", "WAVE", "PN"]}
                )
            elif cohort == "tsg":
                opts.update(
                    {"H" + model: "EH" + model for model in ["PR", "LDM", "M", "DIC", "WAVE", "PN"]}
                )
                opts.update({"HTSG": "THTSG", "KPGT": "THKPGT"})
            elif cohort.startswith("xp"):
                opts.update({h + m: h + m for m in ["PR", "LDM", "M", "DIC", "XP"]})
            elif cohort.endswith("screening"):
                opts.update({h + model: "S" + h + model for model in ["PR", "LDM"]})
            elif cohort == "lowMCF7":
                opts.update({h + model: "2" + h + model for model in ["PR", "LDM", "M"]})
            else:
                opts.update({h + m: h + m for m in ["PR", "LDM", "M"]})
                if cohort in ["HepaRG", "MCF7", "both"]:
                    opts[h + "DIC"] = h + "DIC"
        if part == "diagnostic" and cohort in cells:
            for m in ["PR", "LDM"]:
                for l in ("4", "b", "r"):
                    opts[h + m + l] = h + m + l
            opts[h + "Dose"] = h + "Dose"
            opts[h + "Magnitude"] = h + "Magnitude"
            if h == "F":
                opts["FDICn"] = "FDICn"
                opts.update({"2F" + m: "2F" + m for m in ["PR", "LDM", "M"]})
        if part == "encoders" and cohort in cells + ["screening", "both"]:
            opts.update({m: m for m in structs})
        if part == "screenDIC":
            opts[h + "DIC"] = "S" + h + "DIC"
        if part == "repDIC":
            opts.update({h + m: h + m for m in ["DIC", "Gcn"]})
        if part == "screenGcn":
            opts[h + "Gcn"] = "S" + h + "Gcn"
        if part == "mdcp":
            assert cohort in ["exact", "tsg"]
            opts.update({"H" + m: "EH" + m for m in ["MDCP", "MDCPdemo"]})
        if part == "more_levels":
            opts.update({h + "Eight" + m: h + "Eight" + m for m in ["PR", "LDM", "M"]})
            opts.update({h + "Grid" + m: "S" + h + m for m in ["PR", "LDM", "DIC"]})
        if part == "gcn":
            opts.update({h + v: h + v for v in ["Gcn", "ICLatent"]})
        if part == "extra":
            opts[h + "CGMol"] = h + "CGMol"
        if part == "mc":
            opts.update(
                {
                    h + m + v: h + m + v
                    for m in ["PR", "LDM"]
                    for v in ["16", "64", "128", "c8", "c64"]
                }
            )
    if not opts:
        raise ValueError((cohort, part))
    return opts


@lru_cache(maxsize=15)
def read_x(mat):
    ii, x = getmat(mat, expand=False)
    assert np.array_equal(ii, np.unique(ii))
    return ii, x


def read_features(spl, part):
    if outpath(spl, part).exists():
        return
    mats = raw_keys(spl.cohort, part)
    cols = list(mats)
    p = np.full((N, len(cols)), np.nan)
    util = np.zeros((5, len(cols)))
    for ci, mat in enumerate(mats.values()):
        ii, x = read_x(mat)
        cache = {}
        for ex in exclusions:
            a, b = spl.parts(ex)
            tr, te = local_index(ii, a), local_index(ii, b)
            scores = logit(x[tr], spl.y[a], x[te])
            cache[key(ex)] = (b, scores)
            if len(ex) < 2:
                p[b, ci] = scores
        for ex in exclusions[:5]:
            val = []
            for j, ix in spl.blocks.items():
                if j in ex:
                    continue
                bi, sc = cache[key(ex + (j,))]
                val.append(roc_auc_score(spl.y[ix], sc[local_index(bi, ix)]))
            util[sum(ex), ci] = np.mean(val)
    if part == "nested_shared" and outpath(spl, "shared").exists():
        with np.load(outpath(spl, "shared")) as z:
            assert cols == z["columns"].tolist()
            assert np.max(abs(z["raw"] - p[z["index"]])) < 1.0e-12
            assert np.max(abs(z["utility"][0] - util[0])) < 1.0e-12
    commit(spl, part, cols, p, util)


def fit_fold_feature(spl, reader, columns, output):
    """Cross-fit learned expression features for training AND assessment, excluding every query block.
    'reader' returns a (master index,features) tuple at a given (outer,exclusion) combination.
    """
    if outpath(spl, output).exists():
        return
    p = np.full((N, len(columns)), np.nan)
    util = np.zeros((5, len(columns)))
    for cj, col in enumerate(columns):

        def fetch(ex, ix):
            ii, mat = reader(spl, col, ex)
            return mat[local_index(ii, ix)]

        for ex in exclusions[:5]:
            a, b = spl.parts(ex)
            tr = [j for j in spl.blocks if j not in ex]
            train = np.concatenate([spl.blocks[j] for j in tr])
            xx = np.concatenate([fetch(ex + (j,), spl.blocks[j]) for j in tr])
            assert np.array_equal(np.sort(train), a)
            ix = np.argsort(train)
            p[b, cj] = logit(xx[ix], spl.y[a], fetch(ex, b))
    # No subsequent candidate selection uses the fitted response models.
    for i in range(5):
        for cj in range(len(columns)):
            if i == 0:
                util[i, cj] = np.mean(
                    [roc_auc_score(spl.y[b], p[b, cj]) for b in spl.blocks.values()]
                )
            else:
                util[i, cj] = -1.0
    commit(spl, output, columns, p, util)


trained = {
    "RPR": "PRnet",
    "RLDM": "Perturbed-GE-LDM",
    "RDIC": "DeepICER",
    "LPM": "LPM",
    "sLPM": "LPMscaled",
    "CPA": "chemCPA",
    "ExPO": "ExPO",
    "CG": "CellGemma",
    "LoRA": "LoRA",
    "TunePR": "TunePR",
    "TuneLDM": "TuneLDM",
    "TuneDIC": "TuneDIC",
    "DCE": "DeepCE",
    "sL": "scLong",
}


@lru_cache(maxsize=25)
def response_matrix(path, ci):
    with np.load(path) as z:
        m = z["mean"]
        x = m.mean(1) if m.ndim == 3 else m
        sub = z["ctx"] == ci
        ii = z["mol"][sub]
        assert np.array_equal(np.unique(ii), ii)
        assert not np.intersect1d(z["tr"], z["te"]).size
        return ii, x[sub]


def response(spl, col, ex):
    perm = col.endswith("Perm")
    model = trained[col[1:-4] if perm else col[1:]]
    ci = int(col[0] == "F")
    path = W / "rna" / ("perm" if perm else "main") / model / str(spl.i) / key(ex) / "response.npz"
    ii, x = response_matrix(path, ci)
    assert set(spl.fold[ii]) == (set(ex) or {0})
    return ii, x


def run(arg):
    cohort, assay, i, part = arg
    spl = Split(cohort, assay, i)
    tic = time.time()
    if part == "chemical":
        read_chemical(spl)
    elif part.removesuffix("Perm") in trained:
        assert cohort in cells + ["both"]
        fit_fold_feature(spl, response, [c + part for c in contexts(cohort)], part)
    else:
        read_features(spl, part)
    return f"{part} {spl.key} {round(time.time() - tic, 2)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--cohorts", nargs="+", required=True)
    parser.add_argument("--available", action="store_true")
    parser.add_argument("-j", type=int, default=8)
    a = parser.parse_args()
    todo = [t + (s,) for s in a.parts for t in tasklist(a.cohorts)]
    todo = [
        t
        for t in todo
        if not (t[0] == "screening" and t[1] == "Ames" and t[-1] in ["screenDIC", "screenGcn"])
    ]
    if a.available:
        todo = [
            t
            for t in todo
            if (
                not outpath(Split(*t[:3]), t[-1]).exists()
                and (
                    t[-1] != "chemical"
                    or all(
                        (W / "qfit" / ("_".join(map(str, t[:3])) + "_" + k + ".npz")).exists()
                        for k in ["classic", "graph"]
                    )
                )
            )
        ]
    print(a, len(todo), flush=True)
    tic = time.time()
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=35) as pool:
        for k, v in enumerate(pool.imap_unordered(run, todo, chunksize=1)):
            print(k + 1, len(todo), round(time.time() - tic, 2), v, flush=True)
