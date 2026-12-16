"""Summaries of the signature analysis from saved predictions, including paired resampling."""

from estimate import *
from signature_assay import assay_path, assay_null, specificity_path, work, track, short
from signature_profiles import V
from pair_rank import draws


def summary(a):
    assert a.ndim == 1 and np.isfinite(a).all()
    return (a[0], *interval(a[1:]))


def randomized(a):
    q = np.quantile(a[1:], [0.025, 0.50, 0.975])
    return dict(
        observed=a[0],
        median=q[1],
        q025=q[0],
        q975=q[2],
        n_as_large=int(np.sum(a[1:] >= a[0])),
        n_null=len(a) - 1,
    )


def specificity():
    info = pd.read_table(V / "signature_coverage_500.tsv").query("eligible").reset_index(drop=True)
    obs = pd.read_table(ST / "signature_profiles.tsv").query(
        'scope=="matched" and reference=="Comp" and footprint==500'
    )
    rows = []
    dist = []
    for model in ["PR", "LDM", "DIC", "M", "ExPO"]:
        x = {}
        for cell in cells:
            with np.load(specificity_path(cell, model)) as z:
                x[cell] = z["rho"]
        x["combined"] = np.mean(list(x.values()), axis=0)
        for cell, a in x.items():
            r = (
                obs[(obs.cell == cell) & (obs.source == model)]
                .set_index("signature")
                .loc[info.signature]
            )
            assert np.allclose(a[0], r.rho, atol=1.0e-12, rtol=1.0e-13)
            for name, q in [
                ("Hallmark", info.collection == "Hallmark"),
                ("PROGENy", info.collection == "PROGENy"),
                ("All", info.eligible),
            ]:
                y = a[:, q.values].mean(1)
                key = dict(cell=cell, source=model, collection=name)
                rows.append(dict(**key, **randomized(y)))
                dist.extend([dict(**key, assignment=j, rho=z) for j, z in enumerate(y)])
    df = pd.DataFrame(rows)
    df.to_csv(ST / "signature_specificity.tsv", sep="\t", index=False)
    pd.DataFrame(dist).to_csv(ST / "signature_specificity_null.tsv", sep="\t", index=False)
    print(df.query('cell=="combined" and collection=="All"').round(4).to_string(index=False))


def tabulate(stage, boots):
    pairs = [(c, e) for c in cells for e in eps]
    mats = {}
    idx = []
    for c, e in pairs:
        with np.load(assay_path(c, e)) as z:
            u = z["index"]
            rr = pd.DataFrame(z["pred"], columns=z["columns"], index=u)
        assert np.array_equal(u, np.flatnonzero(cohort_mask(c, e)))
        tab, _ = read(c, e, stage)
        assert tab.index.equals(rr.index)
        h = short[c]
        ref = pd.read_table(assay_null(c, e), float_precision="round_trip")
        assert np.array_equal(ref.assignment, np.arange(101))
        ref = ref.set_index("assignment")
        assert ref.columns.equals(rr.columns)
        mats[c, e] = (rr, tab, ref, h)
        idx.append(u)
    universe = np.unique(np.concatenate(idx))
    assert len(universe) == 1839
    ww = draws(f.iloc[universe].split_group.values, n=boots, seed=20261218)
    stack = {}
    rows = []
    perms = {}
    perm_rows = []
    # Results are equally weighted across these 12 fixed tasks.
    for (c, e), (r, tab, ref, h) in mats.items():
        w = ww[:, np.searchsorted(universe, r.index)]
        y = tab.y.to_numpy(int)
        assert (w[:, y == 1].sum(1) > 0).all() and (w[:, y == 0].sum(1) > 0).all()
        base = {col: bootstrap_scores(y, tab[col].values, w) for col in ["Q", "QS"]}
        p = dict(
            cell=c, endpoint=e, n=len(tab), positive=y.sum(), n_groups=tab.split_group.nunique()
        )
        for tag in r.columns:
            mode, name = tag.split("_")
            full_name = h + name if mode == "RNA" else mode + "+" + h + name
            raw = bootstrap_scores(y, r[tag].to_numpy(), w)
            assert abs(raw[0] - ref[tag].iloc[0]) < 1.0e-12
            if full_name in tab:
                full = bootstrap_scores(y, tab[full_name].to_numpy(), w)
            else:
                assert stage != "all" and mode == "QS"
                full = np.full_like(raw, np.nan)
            orig = base.get(mode, np.zeros(len(raw)))
            if mode == "RNA":
                orig = base["Q"]
            row = dict(
                **p,
                source=name,
                mode=mode,
                reference="Q" if mode == "RNA" else mode,
                draws=boots,
                base=orig[0],
                gene_auc=full[0],
            )
            for k, a in [
                ("score", raw),
                ("gain", raw - orig),
                ("gene_gain", full - orig),
                ("vs_genes", raw - full),
            ]:
                if np.isfinite(a).all():
                    row[k], row[k + "_lo"], row[k + "_hi"] = summary(a)
                    stack.setdefault((mode, name, k), []).append(a)
            rows.append(row)
            null = ref[tag].values - orig[0]
            perms.setdefault((mode, name), []).append(null)
            perm_rows.append(dict(**p, mode=mode, source=name, **randomized(null)))
        print(c, e, len(r), flush=True)
    out = []
    dist = []
    for cell, pick in [
        ("combined", slice(None)),
        (cells[0], slice(0, 6)),
        (cells[1], slice(6, 12)),
    ]:
        for (m, k, d), v in stack.items():
            assert len(v) == 12
            a = np.stack(v[pick])
            mean, lo, hi = summary(a.mean(0))
            out.append(
                dict(
                    cell=cell,
                    mode=m,
                    source=k,
                    metric=d,
                    draws=boots,
                    n_tasks=len(a),
                    higher=int((a[:, 0] > 0).sum()),
                    mean=mean,
                    lo=lo,
                    hi=hi,
                )
            )
        for (m, k), v in perms.items():
            assert len(v) == 12
            a = np.stack(v[pick])
            points = a.mean(0)
            perm_rows.append(
                dict(cell=cell, endpoint="all", mode=m, source=k, **randomized(points))
            )
            dist.extend(
                [
                    dict(cell=cell, mode=m, source=k, assignment=j, mean_gain=b)
                    for j, b in enumerate(points)
                ]
            )
    df = pd.DataFrame(out)
    pd.DataFrame(rows).to_csv(ST / "signature_assay.tsv", sep="\t", index=False)
    df.to_csv(ST / "signature_assay_macro.tsv", sep="\t", index=False)
    pd.DataFrame(perm_rows).to_csv(ST / "signature_assay_permutations.tsv", sep="\t", index=False)
    pd.DataFrame(dist).to_csv(ST / "signature_assay_null.tsv", sep="\t", index=False)
    print(df.query('cell=="combined" and metric=="gain"').round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--correlation", action="store_true")
    ap.add_argument("--assay", action="store_true")
    a = ap.parse_args()
    if a.correlation:
        specificity()
    if a.assay:
        tabulate(a.stage, a.draws)
