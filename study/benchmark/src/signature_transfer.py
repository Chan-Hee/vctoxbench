"""Can response ranks distinguish two experimental settings for the same chemicals?
The same training-fold predictions are compared across both reference settings.
"""

from signature_recovery import *


def evaluate(n, j):
    set_num_threads(j)
    for_both = {}
    for c in cells:
        with np.load(split_path(c)) as z:
            for_both[c] = z["index"]
    ix = np.intersect1d(*for_both.values())
    tags = f.iloc[ix].split_group.values
    w = draws(tags, n, 731113).astype("i4")
    assert np.array_equal(ix, np.flatnonzero(np.isin(np.arange(len(f)), ix)))
    assert np.isin(ix, np.flatnonzero(cohort_mask("both"))).all()
    print("two screens with triplicates", len(ix), len(np.unique(tags)), flush=True)
    refs = {}
    tests = {}
    for c in cells:
        info, ii, scores, _, _ = read_panel_scores(c, 500)
        u = np.searchsorted(ii, ix)
        assert np.array_equal(ii[u], ix)
        for m in models[1:]:
            tests[(c, m, 0)] = scores[m][u]
        with np.load(split_path(c)) as z:
            u = np.searchsorted(z["index"], ix)
            assert np.array_equal(z["index"][u], ix)
            for k, duo in enumerate(["23", "13", "12"], 1):
                refs[(c, k)] = z["Ref_" + str(k)][u]
                tests[(c, "M2", k)] = z["X_" + duo][u]
    stats = recovery(ix, refs, tests, w)
    rows = []
    individual = []
    for m in ["M2"] + models[1:]:
        blocks = {}
        for src in cells:
            for dest in cells:
                chosen = [
                    q
                    for ((a, h, k), (b, l)), q in stats.items()
                    if h == m and a == src and b == dest and (not k or a != b or k == l)
                ]
                assert len(chosen) == (9 if m == "M2" and src != dest else 3)
                blocks[src, dest] = np.mean(chosen, axis=0)
        h, b = cells
        d = (blocks[h, h] + blocks[b, b]) / 2
        r = (blocks[h, b] + blocks[b, h]) / 2
        for k, arr in [*blocks.items(), ("matched", d), ("exchanged", r), ("difference", d - r)]:
            item = dict(
                source=m,
                n=len(ix),
                groups=len(np.unique(tags)),
                draws=n,
                comparison=k if isinstance(k, str) else "direct",
                prediction=k[0] if isinstance(k, tuple) else "both",
                reference=k[1] if isinstance(k, tuple) else "both",
            )
            for a, t in enumerate(info.itertuples()):
                individual.append(
                    dict(
                        **item, collection=t.collection, signature=t.signature, **summarize(arr[a])
                    )
                )
            for name, selection in [
                ("Hallmark", info.collection.eq("Hallmark")),
                ("PROGENy", info.collection.eq("PROGENy")),
                ("All", info.eligible),
            ]:
                val = arr[selection.values].mean(axis=0)
                rows.append(dict(**item, collection=name, k=int(selection.sum()), **summarize(val)))
    out = pd.DataFrame(rows)
    ind = pd.DataFrame(individual)
    out.to_csv(st / "signature_transfer.tsv", sep="\t", index=False)
    ind.to_csv(st / "signature_transfer_profiles.tsv", sep="\t", index=False)
    print(
        out.query("collection=='All' and comparison=='difference'")[["source", "rho", "lo", "hi"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("-j", type=int, default=6)
    evaluate(2000, args.parse_args().j)
