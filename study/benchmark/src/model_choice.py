"""Replay selection of entire assay pipelines using one outer-training criterion at a time.
No inner profiles or validation criteria are estimated from outer-test outcomes.
"""

from estimate import *
from selector_validation import families, order
from matrices import short
from functools import lru_cache
import itertools


@lru_cache(maxsize=1)
def rules():
    path = W / "validation"
    a = pd.read_table(path / "selector_assay.tsv", float_precision="round_trip")
    b = pd.read_table(path / "selector_expression.tsv", float_precision="round_trip")
    df = a.merge(b.drop(columns="n"), on=["cell", "outer", "inner", "model"], validate="m:1")
    assert len(a) == len(df) == 4080 and len(b) == 680
    return df


def choices(c, e):
    df = rules()
    rows = []
    for o in range(1, 6):
        t = df[(df.cell == c) & (df.endpoint == e) & (df.outer == o)].sort_values("inner")
        assert len(t) == 68
        for name, score, pool in [
            ("Assay2", "auc", ["PR", "LDM"]),
            ("Assay3", "auc", ["PR", "LDM", "DIC"]),
            ("Assay17", "auc", order),
            ("Agreement", "rho", order),
            ("Identification", "id", order),
        ]:
            m = (
                t.pivot(index="inner", columns="model", values=score)
                .loc[[1, 2, 3, 4], pool]
                .to_numpy()
            )
            assert np.isfinite(m).all()
            x = m.mean(axis=0)
            k = x.argmax()
            rows.append(
                dict(
                    cell=c,
                    endpoint=e,
                    outer=o,
                    rule=name,
                    selected=pool[k],
                    criterion=score,
                    score=x[k],
                    ties=sum(x == x[k]),
                )
            )
    return pd.DataFrame(rows)


def one(args):
    c, e = args
    h = short[c]
    q = choices(c, e)
    tab, _ = read(c, e, "all")
    y = tab.y.to_numpy()
    fold = tab.outer_fold.to_numpy()
    out = []
    save = []
    g = levels.get_indexer(tab.split_group)
    assert g.min() >= 0
    w = weights[:, g]
    assert (w[:, y == 1].sum(1) > 0).all() and (w[:, y == 0].sum(1) > 0).all()
    mask = q[q.rule.eq("Assay2")].sort_values("outer").selected
    for i, tag in enumerate(mask, 1):
        original = json.loads((W / "scores/all" / f"{c}_{e}_{i}.json").read_text())["selection"][
            h + "V"
        ]["selected"][0]
        assert h + tag == original
    for base in ["Q", "QS"]:
        cols = {k: tab[base + "+" + h + k].to_numpy() for k in order}
        for rule, d in q.groupby("rule"):
            selected = d.set_index("outer").selected
            cols[rule] = np.full(len(fold), np.nan, dtype=float)
            for j in range(1, 6):
                use = fold == j
                cols[rule][use] = cols[selected[j]][use]
        cols["FamilyAverage"] = np.mean(
            [np.mean([cols[k] for k in group], axis=0) for group in families.values()], axis=0
        )
        for k in ["V", "V3", "M", "Whole", "AllRNA"]:
            cols[k] = tab[base + "+" + h + k].to_numpy()
        save.append(
            pd.DataFrame(
                dict(
                    cell=c,
                    endpoint=e,
                    parent_key=tab.parent_key,
                    outer=fold,
                    reference=base,
                    **{m: v for m, v in cols.items() if m in set(q.rule) | {"FamilyAverage"}},
                )
            )
        )
        boot = {}
        common = {"reference": tab[base].to_numpy(), **cols}
        wa = {}
        ma = {}
        for method, value in common.items():
            assert np.isfinite(value).all() and value.min() >= 0 and value.max() <= 1
            boot[method] = bootstrap_scores(y, value, w)
            wa[method], ma[method], nfold = within(y, value, fold)
            assert nfold == 5
            assert abs(boot[method][0] - roc_auc_score(y, value)) < 1e-13
        for method in cols:
            for ref in (
                ["reference", "V", "M"]
                if method in set(q.rule) | {"FamilyAverage"}
                else ["reference"]
            ):
                v = boot[method] - boot[ref]
                lo, hi = np.quantile(v[1:], [0.025, 0.975])
                out.append(
                    (
                        dict(
                            cell=c,
                            endpoint=e,
                            base=base,
                            method=method,
                            relative_to=ref,
                            n=len(y),
                            positive=int(y.sum()),
                            auc=boot[method][0],
                            gain=v[0],
                            gain_lo=lo,
                            gain_hi=hi,
                            within_gain=wa[method] - wa[ref],
                            macro_gain=ma[method] - ma[ref],
                        ),
                        v,
                    )
                )
    print(c, e, len(out), flush=True)
    return q, out, save


def main(j):
    global levels, weights
    cases = list(itertools.product(cells, eps))
    union = np.unique(np.concatenate([np.flatnonzero(cohort_mask(c, e)) for c, e in cases]))
    levels = pd.Index(np.sort(f.loc[union, "split_group"].unique()))
    assert len(levels) == 1068 and len(union) == 1839
    n = 5000
    rng = np.random.default_rng(20261218)
    weights = np.ones((n + 1, len(levels)), np.int16)
    for i in range(1, n + 1):
        weights[i] = np.bincount(rng.integers(len(levels), size=len(levels)), minlength=len(levels))
    rules()
    with mp.get_context("fork").Pool(j) as pool:
        bundle = pool.map(one, cases, chunksize=1)
    q = pd.concat([x[0] for x in bundle], ignore_index=True)
    scores = pd.concat(sum([x[2] for x in bundle], []), ignore_index=True)
    entries = sum([x[1] for x in bundle], [])
    table = pd.DataFrame([r for r, _ in entries])
    dist = np.stack([x for _, x in entries])
    out = []
    for labels, sub in table.groupby(["base", "method", "relative_to"], sort=False):
        assert len(sub) == 12
        m = dist[sub.index].mean(axis=0)
        assert abs(m[0] - sub.gain.mean()) < 1.0e-12
        lo, hi = np.quantile(m[1:], [0.025, 0.975])
        out.append(
            dict(
                base=labels[0],
                method=labels[1],
                relative_to=labels[2],
                tasks=len(sub),
                draws=n,
                mean=m[0],
                lo=lo,
                hi=hi,
                higher=(sub.gain > 0).sum(),
                within_gain=sub.within_gain.mean(),
                macro_gain=sub.macro_gain.mean(),
            )
        )
    a = pd.DataFrame(out)
    # Check the reference panels against the independent macro-summaries.
    ref = (
        pd.read_table(ST / "all/pooled.tsv").query("subset=='all'").set_index(["arm", "reference"])
    )
    for r in a[a.relative_to == "reference"].itertuples():
        kk = (r.base + "+*" + r.method, r.base)
        if kk in ref.index:
            assert np.allclose(
                ref.loc[kk, ["mean", "mean_lo", "mean_hi"]].astype(float).to_numpy(),
                [r.mean, r.lo, r.hi],
                rtol=0,
                atol=1e-12,
            )
    for k, v in [("decisions", q), ("cases", table), ("macro", a)]:
        v.to_csv(ST / f"choice_{k}.tsv", sep="\t", index=False)
    scores.to_csv(
        W / "validation/choice_predictions.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        a[
            a.relative_to.eq("reference")
            & a.method.isin(set(q.rule) | {"FamilyAverage", "AllRNA", "M", "V"})
        ]
        .round(4)
        .to_string(index=False)
    )
    print(pd.crosstab(q.rule, q.selected).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", type=int, default=6)
    main(parser.parse_args().j)
