"""Cross-setting agreement among the common 816. All alternatives use the same parent keys."""

from fidelity import norm, retrieve
from matrices import *
from pair_rank import draws, sub


def pair_stats(x, y, g):
    sim = norm(x) @ norm(y).T
    assert np.isfinite(sim).all()
    w = draws(g)
    est, n = sub(sim, w, g)
    same = w @ np.diag(sim) / w.sum(1)
    mismatch = same - est[:, 2]
    gap = est[:, 2]
    rec = 0.5 * (est[:, 0] + est[:, 1])
    assert np.isclose(mismatch[0], (sim.sum() - np.trace(sim)) / (sim.size - len(sim)))
    assert abs(rec[0] - 0.5 * (retrieve(sim)[0].mean() + retrieve(sim.T)[0].mean())) < 1.0e-10
    ans = {}
    for m, v in [
        ("rho", same),
        ("unmatched", mismatch),
        ("specific", gap),
        ("id", rec),
        ("id_HF", est[:, 0]),
        ("id_FH", est[:, 1]),
    ]:
        ans[m] = v[0]
        ans[m + "_lo"], ans[m + "_hi"] = np.quantile(v[1:], [0.025, 0.975])
    return ans


def match_table(u):
    a, b = [pd.read_table(C / f"matched_{c}.tsv") for c in cells]
    t = a.merge(b, on=["parent_key", "dose_level"], suffixes=("_h", "_f"))
    t["single"] = t.groupby("parent_key").dose_level.transform("count").eq(3)
    t["stock"] = t.epa_sample_id_h.eq(t.epa_sample_id_f)
    t["smiles_agree"] = t.smiles_h.eq(t.smiles_f)
    t["near"] = np.abs(np.log(t.dose_uM_f / t.dose_uM_h)) <= np.log(1.1)
    t["same"] = t.dose_uM_h.eq(t.dose_uM_f)
    pieces = t.groupby("parent_key")[["single", "smiles_agree", "near"]].all().loc[ids[u]].copy()
    pieces["stock_id_match"] = t.groupby("parent_key").stock.any().loc[ids[u]]
    pieces["exact_records"] = (t.stock & t.same).groupby(t.parent_key).sum().loc[ids[u]]
    assert pieces.stock_id_match.sum() == 20 and pieces.exact_records.sum() == 15
    pieces["aligned"] = pieces.single & pieces.smiles_agree & pieces.near
    pieces.to_csv(W / "validation/context_support.tsv", sep="\t")
    print(pieces.sum().to_dict(), flush=True)
    return pieces.aligned.to_numpy()


def main():
    u = np.flatnonzero(cohort_mask("both"))
    assert len(u) == 816
    keep = match_table(u)
    data = []
    cols = None
    for key in ["M", "PR", "LDM", "DIC", "Whole"]:
        mod = []
        for cell in cells:
            with np.load(C / (cell + ".npz")) as z:
                if cols is None:
                    cols = z["genes"]
                assert np.array_equal(cols, z["genes"])
                if key == "Whole":
                    ix, x = getmat(short[cell] + "Whole", expand=False)
                    mod.append(x[pd.Index(ix).get_indexer(u)])
                    assert set(u).issubset(set(ix))
                    continue
                if key == "M":
                    ix = pos(z["ids"])
                    x = z["signed_rank"]
                else:
                    ix, delta = gen("matched", cell, key)
                    x = ranked_delta(delta)
                assert set(u).issubset(set(ix))
                x0 = x[pd.Index(ix).get_indexer(u)]
                ii, v = getmat(short[cell] + key, expand=False)
                assert np.allclose(x0.mean(1), v[pd.Index(ii).get_indexer(u)], rtol=1e-6, atol=1e-6)
                mod.append(x0)
        levels = ["integrated"] if key == "Whole" else ["low", "middle", "high", "integrated"]
        for k, l in enumerate(levels):
            a, b = [x if key == "Whole" else (x[:, k] if k < 3 else x.mean(1)) for x in mod]
            for name, m in [("All", np.ones(len(u), bool)), ("Aligned", keep)]:
                g = pd.factorize(f.split_group.values[u[m]], sort=True)[0]
                row = dict(
                    model=key,
                    level=l,
                    subset=name,
                    n=m.sum(),
                    genes=a.shape[1],
                    groups=np.unique(g).size,
                )
                row.update(pair_stats(a[m], b[m], g))
                data.append(row)
                if l == "integrated":
                    print(
                        key,
                        name,
                        np.round([row[x] for x in ["rho", "unmatched", "id"]], 4),
                        flush=True,
                    )
    pd.DataFrame(data).to_csv(W / "stats/context.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
