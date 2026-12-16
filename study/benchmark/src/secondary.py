"""Exact tie-aware paired bootstrap of secondary metrics. Assessment labels occur here only after prediction."""

from estimate import *
from scipy.stats import rankdata


def summarize_block(y, p, w):
    order = np.argsort(-p, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    y0 = y[order]
    wt = w[:, order].astype(np.int32)
    n = np.add.reduceat(wt, starts, axis=1)
    k = np.add.reduceat(wt * y0[None, :], starts, axis=1)
    nw = np.cumsum(n, axis=1)
    kw = np.cumsum(k, axis=1)
    assert np.all(kw[:, -1] > 0)
    ap = (k * kw / np.maximum(nw, 1)).sum(1) / kw[:, -1]
    bs = (w @ np.square(p - y)) / nw[:, -1]
    budget = (nw[:, -1] + 9) // 10
    mass = np.clip(budget[:, None] - (nw - n), 0, n)
    assert np.array_equal(mass.sum(1), budget)
    found = (mass * k / np.maximum(n, 1)).sum(1)
    return np.column_stack([ap, bs, found / kw[:, -1], found / budget])


def metrics(y, p, w):
    z = np.vstack([summarize_block(y, p, b) for b in np.array_split(w, 1 + len(w) // 160)])
    # Check three weighted evaluations by an independent implementation.
    for i in [0, len(w) // 2, len(w) - 1]:
        a = np.repeat(y, w[i])
        q = np.repeat(p, w[i])
        assert abs(z[i, 0] - average_precision_score(a, q)) < 1e-12
        assert abs(z[i, 1] - np.mean((a - q) ** 2)) < 1e-12
        h = (len(q) + 9) // 10
        l = np.sort(q)[-h]
        co = q > l
        tie = q == l
        g = a[co].sum() + (h - co.sum()) * a[tie].mean()
        assert abs(z[i, 2] - g / a.sum()) < 1.0e-12
        assert abs(z[i, 3] - g / h) < 1.0e-12
    return z


def arms(c):
    if c in cells:
        h = "H" if c == cells[0] else "F"
        return [
            "Q",
            "QS",
            "QB",
            h + "V",
            h + "M",
            "Q+" + h + "V",
            "Q+" + h + "M",
            "Q+" + h + "DIC",
            "Q+" + h + "Whole",
            "Q+" + h + "Gcn",
            "QS+" + h + "M",
            "QS+" + h + "V",
        ]
    if c == "both":
        return ["Q", "QS", "Q+OneV", "Q+OneM", "Q+HV+FV", "Q+HM+FM"]
    return ["Q", "QS", "QB", "OneV", "Q+OneV", "Q+HDIC", "Q+FDIC", "Q+HGcn", "Q+FGcn"]


def evaluate(job):
    c, e, stage = job
    obs, available = read(c, e, stage)
    y = obs.y.to_numpy(int)
    g = pd.factorize(obs.split_group, sort=True)[0]
    k = y.sum()
    info = dict(
        cohort=c,
        endpoint=e,
        n=len(y),
        positive=k,
        prevalence=y.mean(),
        scaffolds=g.max() + 1,
        top_decile_n=(len(y) + 9) // 10,
    )
    base = pd.read_table(ST / stage / "perf" / f"{c}_{e}.tsv").set_index("arm")
    w = np.ones((1, len(g)), int)
    if min(k, len(y) - k) >= 10:
        weights = resample(g)
        keep = (weights[:, y == 1].sum(1) > 0) & (weights[:, y == 0].sum(1) > 0)
        w = np.concatenate([w, weights[keep]])
    rows = []
    bins = []
    assert len(w) - 1 == base.at["Q", "valid"]
    for arm in arms(c):
        if arm not in available:
            assert c in ["screening", "graphscreening"]
            continue
        p = obs[arm].to_numpy(float)
        z = metrics(y, p, w)
        if arm == "Q":
            q = z
        a = base.loc[arm]
        assert abs(a.ap - z[0, 0]) < 1e-12 and abs(a.brier - z[0, 1]) < 1e-12
        data = dict(**info, arm=arm, valid_bootstraps=len(w) - 1)
        for j, term in enumerate(["ap", "brier", "capture", "precision"]):
            for name, u in [(term, z[:, j]), (term + "_diff", z[:, j] - q[:, j])]:
                data[name] = u[0]
                data[name + "_lo"], data[name + "_hi"] = interval(u[1:])
        rows.append(data)
        # Assign whole ties using their empirical mid-rank. Never bin outcomes.
        b = ((rankdata(p, method="average") - 0.5) / len(p) * 5).astype(int)
        for i in np.unique(b):
            ix = b == i
            bins.append(
                dict(
                    **info,
                    arm=arm,
                    bin=i + 1,
                    count=int(ix.sum()),
                    cases=int(y[ix].sum()),
                    observed=y[ix].mean(),
                    predicted=p[ix].mean(),
                    lower_score=p[ix].min(),
                    upper_score=p[ix].max(),
                )
            )
        assert sum(z["count"] for z in bins if z["arm"] == arm) == len(p)
    print(c, e, len(rows), flush=True)
    return rows, bins


def check():
    y = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    p = np.array([0.25, 0.9, 0.25, 0.25, 0.9, 0.55, 0.2, 0.2])
    w = np.array([[1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 2, 1, 0, 2, 3, 1], [5, 3, 1, 7, 1, 1, 0, 0]])
    a = metrics(y, p, w)
    assert a[0, 2] == 0.125 and a[0, 3] == 0.5


if __name__ == "__main__":
    check()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all")
    parser.add_argument(
        "--cohorts", nargs="+", default=cells + ["both", "screening", "graphscreening"]
    )
    parser.add_argument("-j", type=int, default=4)
    a = parser.parse_args()
    jobs = [
        (c, e, a.stage) for c in a.cohorts for e in (["Ames"] if c == "graphscreening" else eps)
    ]
    with mp.get_context("fork").Pool(a.j) as pool:
        total = pool.map(evaluate, jobs)
    for i, key in enumerate(["secondary", "quintiles"]):
        z = pd.DataFrame(sum((x[i] for x in total), []))
        assert not z.duplicated(["cohort", "endpoint", "arm"] + (["bin"] if i else [])).any()
        z.to_csv(ST / a.stage / (key + ".tsv"), sep="\t", index=False)
