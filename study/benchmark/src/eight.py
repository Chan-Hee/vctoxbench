"""Construct five intervening exposure requests, retain the original three draws in the eight-level comparison."""

from matrices import *
from pack_profiles import reduce_rows


def prep(cell):
    d = MS / "cache_rna" / cell
    m = pd.read_table(d / "profiles.tsv")
    req = pd.read_table(C / f"matched_{cell}.tsv")
    ref = req[["parent_key", "epa_sample_id"]].drop_duplicates()
    rows = (
        m.merge(ref, on=list(ref.columns), validate="many_to_one")
        .sort_values(list(ref.columns) + ["dose_level"])
        .reset_index(drop=True)
    )
    assert np.array_equal(rows.dose_level.values, np.tile(np.arange(1, 9), len(ref)))
    pp = rows[rows.dose_level.isin([4, 6, 8])].reset_index(drop=True)
    assert np.array_equal(pp.parent_key, req.parent_key) and np.array_equal(pp.dose_uM, req.dose_uM)
    lm = pd.read_table(A / "rna/landmark_map.tsv")
    with np.load(d / "landmarks.npz") as z:
        assert np.array_equal(m.row_id, z["row_id"])
        delta = z["delta"][:, lm.both_observed.to_numpy()][rows.row_id.values]
    k, x = reduce_rows(rows, delta, np.arange(1, 9))
    assert np.array_equal(k, ids[cohort_mask(cell)])
    with np.load(C / (cell + ".npz")) as z:
        diff = abs(x[:, [3, 5, 7]] - z["delta"])
        print(cell, diff.max(), (diff != 0).sum(), flush=True)
        assert diff.max() <= 1.0e-6 and np.array_equal(k, z["ids"])
        x[:, [3, 5, 7]] = z["delta"]
    aux = rows[~rows.dose_level.isin([4, 6, 8])].merge(
        f[["parent_key", "smiles"]], on="parent_key", validate="many_to_one"
    )
    aux = aux.sort_values(["parent_key", "epa_sample_id", "dose_level"]).reset_index(drop=True)
    aux["seed"] = 20261214 + 5 * 10**6 + 8 * np.arange(len(aux)) + cells.index(cell) * 10**6
    aux[list(req.columns)].to_csv(W / "raw" / f"additional_{cell}.tsv", sep="\t", index=False)
    save_npz(W / "profiles" / ("eight_" + cell + ".npz"), ids=k, delta=x)
    good = pp.groupby(["parent_key", "epa_sample_id"]).n_replicates.min().ge(2)
    keep = good[good].index.get_level_values(0).unique()
    assert set(keep) <= set(k) and len(k) - len(keep) == 4 and (~good).sum() == 4
    pd.DataFrame({"parent_key": k, "replicated": np.isin(k, keep)}).to_csv(
        W / "validation" / ("rep_" + cell + ".tsv"), sep="\t", index=False
    )
    print(cell, len(k), len(keep), len(aux), flush=True)


def calc(cell):
    x = np.load(W / "profiles" / ("eight_" + cell + ".npz"))
    ix = pos(x["ids"])
    h = short[cell]
    store(matpath(h + "EightM"), ix, ranked_delta(x["delta"]).mean(1))
    for tag in ["PR", "LDM"]:
        model = fixed[tag]
        with (
            np.load(root / "main" / f"matched_{cell}_{model}.npz") as a,
            np.load(root / "extra" / f"additional_{cell}_{model}.npz") as b,
        ):
            assert np.array_equal(a["ids"], b["ids"]) and np.array_equal(a["ids"], x["ids"])
            assert (
                np.array_equal(b["genes"], a["genes"])
                and sha(W / "raw" / f"additional_{cell}.tsv") == b["request_sha256"]
            )
            assert np.array_equal(np.sort(np.r_[a["levels"], b["levels"]]), np.arange(1, 9))
            d = np.full_like(x["delta"], np.nan)
            d[:, a["levels"] - 1] = a["delta"]
            d[:, b["levels"] - 1] = b["delta"]
            store(matpath(h + "Eight" + tag), ix, ranked_delta(d).mean(1))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        for c in cells:
            prep(c)
    if sys.argv[1] == "extra":
        import frozen

        ix, ffp, enc = frozen.embeddings()
        for c in cells:
            for model, emb in zip(["PRnet", "Perturbed-GE-LDM"], [ffp, enc]):
                frozen.predict(
                    c,
                    "additional",
                    model,
                    ix,
                    emb,
                    "extra",
                    W / "raw" / f"additional_{c}.tsv",
                    levels=[1, 2, 3, 5, 7],
                )
    if sys.argv[1] == "finalize":
        for c in cells:
            calc(c)
