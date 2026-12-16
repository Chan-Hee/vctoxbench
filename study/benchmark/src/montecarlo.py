"""Exploratory simulation checks. Retain the locked eight-draw scores in the primary family.
Check 64 and 128 independent draws and use the same latent draws across compounds as a variance reduction control."""

from frozen import *
from matrices import matpath, short, store as putmat, pos, ranked_delta


def simulate(cell, model, ids, feats, common=False):
    s = C / f"matched_{cell}.tsv"
    tab = pd.read_table(s)
    pref = f"matched_{cell}_{model}"
    kind = "PRnet" if model == "PRnet" else "LDM"
    key = short[cell] + ("PR" if model == "PRnet" else "LDM")
    cached = W / "profiles/montecarlo"
    sec = "shared" if common else "independent"
    final = cached / (sec + "_" + pref + ".npz")
    if final.exists():
        return
    reps = 8 if common else 16
    partial = cached / sec / pref
    order = ids.get_indexer(tab.parent_key)
    assert order.min() >= 0
    tic = time.time()
    x = data[cell + "_" + kind].to_numpy()
    z = np.zeros((len(tab), 978), dtype=np.float64)
    result = {}
    for j in range(reps):
        path = partial / (str(j) + ".npz")
        if (not common) and j < 2:
            with np.load(
                W / "profiles" / ("main" if j == 0 else "repeat") / "rows" / (pref + ".npz")
            ) as arr:
                assert arr["request_sha256"].item() == sha(s)
                v = arr["delta"]
        elif path.exists():
            with np.load(path) as ar:
                v = ar["delta"]
        else:
            seeds = (
                (np.zeros(len(tab), int) if common else tab.seed.to_numpy())
                + j * 10**7
                + (1_700_000_000 if common else 0)
            )
            out = []
            for t in range(0, len(tab), 256):
                sl = slice(t, t + 256)
                p = tab.iloc[sl]
                yy, _ = gen(
                    model,
                    x,
                    cell,
                    p.dose_uM.values,
                    p.exposure_h.iloc[0],
                    p.smiles.tolist(),
                    feats[order[sl]],
                    seeds[sl],
                )
                out.append(yy)
            v = np.concatenate(out)
            assert np.isfinite(v).all()
            store(path, delta=v, seeds=seeds)
        z += v
        if j in ([0, 7] if common else [1, 7, 15]):
            n = (j + 1) * 8
            names, delta = reduce_rows(tab, (z / (j + 1))[:, keep], [4, 6, 8])
            result["d" + str(n)] = delta
            suffix = ("c" if common else "") + str(n)
            putmat(matpath(key + suffix), pos(names), ranked_delta(delta).mean(1))
            print(cell, model, sec, n, round(time.time() - tic, 1), flush=True)
    store(final, ids=names, genes=data.gene_symbol.to_numpy(str)[keep], **result)


if __name__ == "__main__":
    names, ffp, mf = embeddings()
    for kind in [False, True]:
        for model, enc in [("PRnet", ffp), ("Perturbed-GE-LDM", mf)]:
            for cell in ["HepaRG", "MCF7"]:
                simulate(cell, model, names, enc, common=kind)
