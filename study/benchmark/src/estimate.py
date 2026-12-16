"""Assess the locked outer-test probabilities. All results use the exact parent cohort, assay and structural group."""

from base import *
import paired
from sklearn.metrics import roc_auc_score, average_precision_score
import argparse, hashlib, time, multiprocessing as mp
from itertools import combinations

ST = W / "stats"


def read(c, e, stage="core"):
    allz = []
    seen = []
    series = None
    for i in range(1, 6):
        key = f"{c}_{e}_{i}"
        with np.load(W / "scores" / stage / (key + ".npz")) as z:
            ix = z["index"]
            cols = list(z["columns"])
            if series is None:
                series = cols
            else:
                assert set(cols) == set(series), (key, set(cols) ^ set(series))
            assert np.all(foldtable(c)[ix, 0] == i)
            tab = pd.DataFrame(z["pred"], index=ix, columns=cols)
            tab = tab[series].copy()
            tab["outer_fold"] = i
            assert np.isfinite(tab.to_numpy()).all()
            allz.append(tab)
    z = pd.concat(allz, axis=0).sort_index()
    valid = cohort_mask(c, e)
    if c.endswith("screening"):
        valid &= f.screening.eq(1).to_numpy()
    assert np.array_equal(z.index, np.flatnonzero(valid))
    z["y"] = f.loc[z.index, e].astype(int)
    z["parent_key"] = f.loc[z.index, "parent_key"]
    z["split_group"] = f.loc[z.index, "split_group"]
    if c in repeatsets:
        z["split_group"] = altpanel(c[:2]).iloc[z.index].split_group.values
    assert (
        z["parent_key"].is_monotonic_increasing and z.parent_key.is_unique and z.columns.is_unique
    )
    assert z.groupby("split_group").outer_fold.nunique().max() == 1
    return z, series


def primary(stage="core", overwrite=True):
    frames = []
    for c in cells:
        h = "H" if c == "HepaRG" else "F"
        for e in eps:
            x, _ = read(c, e, stage)
            z = x[["parent_key", "outer_fold", "split_group", "y"]].copy()
            for col, feature in [
                ("q", "Q"),
                ("qv", "Q+" + h + "V"),
                ("v", h + "V"),
                ("qm", "Q+" + h + "M"),
                ("m", h + "M"),
            ]:
                z[col] = x[feature]
            z["endpoint"] = e
            z["context"] = c
            frames.append(z)
    frame = pd.concat(frames, ignore_index=True)
    if (ST / "primary_probs.tsv").exists():
        other = pd.read_table(ST / "primary_probs.tsv")
        pd.testing.assert_frame_equal(other, frame, check_exact=False, rtol=0, atol=1e-14)
    result = paired.evaluate(frame, f[["parent_key", "split_group", "outer_fold"]])
    assert (
        len(result) == 12 and result.tested.eq(12).all() and result.valid_bootstraps.ge(1900).all()
    )
    frame.to_csv(ST / "primary_probs.tsv", sep="\t", index=False)
    result.to_csv(ST / "primary.tsv", sep="\t", index=False)
    print(
        result[
            [
                "context",
                "endpoint",
                "n",
                "positive",
                "q_auroc",
                "qv_auroc",
                "delta_auroc_qv_minus_q",
                "delta_auroc_qv_minus_q_lo",
                "delta_auroc_qv_minus_q_hi",
                "p_holm",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


def within(y, p, fold):
    ratio = []
    weights = []
    for j in np.unique(fold):
        ix = fold == j
        n = int(sum(y[ix]))
        w = n * (ix.sum() - n)
        if w:
            ratio.append(roc_auc_score(y[ix], p[ix]))
            weights.append(w)
    return (
        np.average(ratio, weights=weights) if weights else np.nan,
        np.mean(ratio) if weights else np.nan,
        len(ratio),
    )


def metric(y, p, fold):
    wa, ma, nf = within(y, p, fold)
    valid = len(np.unique(y)) == 2
    return dict(
        auc=roc_auc_score(y, p) if valid else np.nan,
        ap=average_precision_score(y, p) if valid else np.nan,
        brier=np.square(y - p).mean(),
        pair_auc=wa,
        macro_auc=ma,
        folds=nf,
        sens=(p[y == 1] >= 0.5).mean() if valid else np.nan,
        spec=(p[y == 0] < 0.5).mean() if valid else np.nan,
        logloss=-np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-15, 1)).mean(),
    )


def resample(g, n=2000, seed=8128):
    rng = np.random.default_rng(seed)
    n_group = g.max() + 1
    u = rng.integers(n_group, size=(n, n_group))
    return np.vstack([np.bincount(v, minlength=n_group) for v in u])[:, g]


def interval(a):
    if not len(a):
        return np.nan, np.nan
    return np.quantile(a, [0.025, 0.975])


def bootstrap_scores(y, p, weights):
    fun = paired._weighted_auc(y, p)
    return np.concatenate([fun(part) for part in np.array_split(weights, 1 + len(weights) // 128)])


def run_est(data, cols, save, subgroup="all"):
    n = len(data)
    y = data.y.to_numpy(int)
    k = int(sum(y))
    fold = data.outer_fold.to_numpy()
    g = pd.factorize(data.split_group, sort=True)[0]
    info = dict(
        group=subgroup, n=n, positive=k, negative=n - k, prevalence=k / n, n_groups=g.max() + 1
    )
    weights = np.empty((0, len(y)))
    if min(k, n - k) >= 10 and len(np.unique(g)) >= 2:
        w = resample(g)
        keep = (w[:, y == 1].sum(1) > 0) & (w[:, y == 0].sum(1) > 0)
        weights = w[keep]
    boot = {}
    records = []
    for c in cols:
        p = data[c].to_numpy()
        m = metric(y, p, fold)
        boot[c] = bootstrap_scores(y, p, weights) if len(weights) else np.array([])
        records.append(dict(**info, arm=c, **m, valid=len(weights)))
    rr = pd.DataFrame(records).set_index("arm")
    for c in cols:
        for lhs, suffix in [(None, "auc"), ("Q", "gain")]:
            assert "Q" in boot
            lo, hi = interval(boot[c] if lhs is None else boot[c] - boot[lhs])
            rr.loc[c, suffix + "_lo"] = lo
            rr.loc[c, suffix + "_hi"] = hi
        for h, v in [
            ("auc", "gain"),
            ("pair_auc", "pair_gain"),
            ("macro_auc", "macro_gain"),
            ("ap", "ap_gain"),
            ("brier", "brier_change"),
        ]:
            rr.loc[c, v] = rr.at[c, h] - rr.at["Q", h]
    save_npz(save, arm=cols, boot=np.column_stack([boot[c] for c in cols]))
    rr.index.name = "arm"
    return rr.reset_index()


def run(arg):
    c, e, stage = arg
    start = time.time()
    tab, cols = read(c, e, stage)
    base = ST / stage / "bootstrap"
    rr = run_est(tab, cols, base / f"{c}_{e}.npz")
    rr.insert(0, "cohort", c)
    rr.insert(1, "endpoint", e)
    path = ST / stage / "perf"
    path.mkdir(exist_ok=True, parents=True)
    rr.to_csv(path / f"{c}_{e}.tsv", sep="\t", index=False)
    return c, e, len(cols), round(time.time() - start, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["primary", "all"])
    p.add_argument("--stage", default="core")
    p.add_argument("--cohorts", nargs="+", default=cells)
    p.add_argument("-j", type=int, default=3)
    a = p.parse_args()
    if a.task == "primary":
        primary(a.stage)
    else:
        jobs = [
            (c, e, a.stage)
            for c in a.cohorts
            for e in (
                eps[2:] if c.startswith("ncats") else ["Ames"] if c == "graphscreening" else eps
            )
        ]
        with mp.get_context("fork").Pool(a.j) as pool:
            for v in pool.imap_unordered(run, jobs):
                print(v, flush=True)
