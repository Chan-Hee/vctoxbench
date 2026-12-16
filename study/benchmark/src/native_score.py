"""Check apparent in-domain agreement when the baseline signal is shared or separated.
Always report reference-dependence and molecular retrieval next to raw agreement."""

from fidelity import *
from scipy.stats import pearsonr
from estimate import resample

D = root / "lincs"


def perf(ii, fold, p, y):
    return pd.concat(
        [
            stats(p[q], y[q]).set_index(ii[q])
            for q in (np.flatnonzero(fold == k) for k in range(1, 6))
        ]
    ).sort_index()


def combine(u, model, condition, p, y):
    rows = perf(u.index.to_numpy(), u.fold.to_numpy(), p, y)
    assert len(rows) == len(u)
    rows["model"] = model
    rows["condition"] = condition
    return rows


def study():
    u = pd.read_table(D / "parents.tsv")
    n = len(u)
    with np.load(D / "series.npz") as z:
        assert np.array_equal(z["parent_key"], u.parent_key)
        m = z["mapping"]
        keep = z["keep"]
        assert keep.sum() == 969
        post = z["post"][:, keep]
        raw = z["fixed"][keep]
        src = z["A"][:, keep]
        alt = z["B"][:, keep]
        matched = z["matched"][:, keep]
    with np.load(D / "token_check.npz") as z:
        assert np.array_equal(z["ids"], u.parent_key)
        u["valid"] = z["valid"]

    # Average replicate changes before the gene rank. Same M for both model families.
    def avg(v):
        out = np.zeros((n, v.shape[1]), dtype="f8")
        np.add.at(out, m, v)
        return out / np.bincount(m)[:, None]

    target = {"all": avg(post - matched), "A": avg(post - src), "B": avg(post - alt)}
    y = {k: ranked_delta(v) for k, v in target.items()}
    rows = []
    for name in ["PR", "LDM"]:
        outputs = {}
        for mode in ["fixed", "plate", "swap"]:
            with np.load(D / (name + "_" + mode + ".npz")) as z:
                ix = z["ix"]
                v = z["delta"][:, keep]
                assert np.array_equal(
                    ix,
                    np.arange(n)
                    if mode == "fixed"
                    else m
                    if mode == "plate"
                    else u.permutation.to_numpy()[m],
                )
                outputs[mode] = ranked_delta(v if mode == "fixed" else avg(v))
        rows.append(combine(u, name, "fixed", outputs["fixed"], y["all"]))
        for kind, mode in [("plate", "matched"), ("swap", "shuffle")]:
            for measure, shared in [("A", "shared"), ("B", "disjoint")]:
                rows.append(combine(u, name, mode + "_" + shared, outputs[kind], y[measure]))
    base = ranked_delta(avg(raw[None] - src))
    rows.append(combine(u, "Mean", "matched_shared", base, y["A"]))
    rows.append(combine(u, "Mean", "matched_disjoint", base, y["B"]))
    out = pd.concat(rows).join(
        u[["parent_key", "records", "scaffold", "PRnet_listed", "LDM_listed", "valid"]]
    )
    out.to_csv(D / "per_parent.tsv", sep="\t", index=False)
    report = []
    for scope in ["all", "not_listed_LDM", "valid"]:
        d = {"all": out, "not_listed_LDM": out[~out.LDM_listed], "valid": out[out.valid]}[scope]
        for (model, mode), sub in d.groupby(["model", "condition"]):
            report.append(
                dict(
                    cohort=scope,
                    model=model,
                    mode=mode,
                    n=len(sub),
                    **sub[["rho", "id", "foil", "specific", "top50"]].mean().to_dict(),
                )
            )
    table = pd.DataFrame(report)
    table.to_csv(W / "stats/lincs_summary.tsv", sep="\t", index=False)
    print(table.query("cohort=='all'").round(4).to_string(index=False), flush=True)
    diffs = []
    for scope, sub in [("all", out), ("not_listed_LDM", out[~out.LDM_listed])]:
        use = sub[["parent_key", "scaffold"]].drop_duplicates().sort_values("parent_key")
        tags = pd.factorize(use.scaffold, sort=True)[0]
        weights = resample(tags).astype("f8")
        weights /= weights.sum(1, keepdims=True)
        for model in ["PR", "LDM", "Mean"]:
            for metric in ["rho", "id", "specific"]:
                t = (
                    sub[sub.model == model]
                    .pivot(index="parent_key", columns="condition", values=metric)
                    .loc[use.parent_key]
                )
                for a, b in [
                    ("matched_shared", "matched_disjoint"),
                    ("matched_shared", "shuffle_shared"),
                    ("matched_disjoint", "shuffle_disjoint"),
                ]:
                    if b not in t:
                        continue
                    z = (t[a] - t[b]).to_numpy()
                    assert np.isfinite(z).all()
                    lo, hi = np.quantile(weights @ z, [0.025, 0.975])
                    diffs.append(
                        dict(
                            scope=scope,
                            model=model,
                            metric=metric,
                            first=a,
                            second=b,
                            n=len(z),
                            difference=z.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    pd.DataFrame(diffs).to_csv(STATS / "lincs_contrasts.tsv", sep="\t", index=False)


STATS = W / "stats"
if __name__ == "__main__":
    study()
