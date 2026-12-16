"""Condition on empirical repeatability on both sides of the profile identification task."""

from summary_rna import *
from pair_rank import evaluate

tags = [
    "Mean",
    "sMean",
    "kNN",
    "Ridge",
    "sRidge",
    "PR",
    "LDM",
    "DIC",
    "RPR",
    "RLDM",
    "RDIC",
    "CPA",
    "ExPO",
    "LPM",
    "sLPM",
    "CG",
    "DCE",
    "sL",
    "TunePR",
    "TuneLDM",
    "TuneDIC",
    "LoRA",
]
log = []


def check(cell, model, out, bag):
    base = pd.read_table(filetag(cell, model))
    t = pd.concat(out, ignore_index=True)
    pd.testing.assert_frame_equal(
        t, base, check_dtype=False, check_exact=False, rtol=1e-7, atol=1.0e-12
    )
    rep = pd.read_table(filetag(cell, "Plate"))
    for level, a in t.groupby("level"):
        sel = rep.loc[rep.level.eq(level) & rep.rho.ge(0.2)]
        ii = np.sort(pos(sel.parent_key))
        keep = a.loc[a.parent_key.isin(sel.parent_key)].copy()
        keep["ix"] = pos(keep.parent_key)
        keep = keep.sort_values("ix")
        assert np.array_equal(keep.ix, ii)
        r = agg(keep, ["rho", "top50"])
        runs = []
        idscores = []
        for jj, mat in bag[level]:
            choose = np.isin(jj, ii)
            g = jj[choose]
            m = mat[choose][:, choose]
            assert len(g) > 1
            idscores.append(retrieve(m)[0])
            runs.append((local_index(ii, g), m))
        assert len(runs) == 5
        q = evaluate(runs, pd.factorize(f.split_group.values[ii], sort=True)[0])
        assert abs(q[0, 0] - np.concatenate(idscores).mean()) < 1.0e-12
        assert np.isfinite(q).all()
        if model in ["Mean", "sMean"]:
            assert np.max(abs(q[:, :2] - 0.5)) < 1.0e-12
        for k, s in enumerate(["id", "foil", "specific"]):
            r[s] = q[0, k]
            r[s + "_lo"], r[s + "_hi"] = np.quantile(q[1:, k], [0.025, 0.975])
        log.append(
            dict(cell=cell, level=level, model=model, n_assessed=len(a), threshold=0.20, **r)
        )


def work(args):
    cell, model = args
    log.clear()
    pass_one(cell, model, inspect=check)
    return list(log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--available", action="store_true")
    p.add_argument("-j", type=int, default=4)
    cli = p.parse_args()
    tasks = [(c, m) for c in cells for m in tags if (not cli.available or filetag(c, m).exists())]
    rows = []
    with mp.get_context("fork").Pool(cli.j) as pr:
        for r in pr.imap_unordered(work, tasks):
            print(r[0]["cell"], r[0]["model"], len(r), flush=True)
            rows += r
    df = pd.DataFrame(rows).sort_values(["cell", "level", "model"])
    assert not df.duplicated(["cell", "level", "model"]).any()
    df.to_csv(S / "fidelity_matched_repeats.tsv", sep="\t", index=False)
    print("rows", len(df), flush=True)
