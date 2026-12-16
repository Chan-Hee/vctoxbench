"""Sensitivity to concentration choice, expression transformation and landmark restriction.
There is no tuning or candidate selection on these scores. Fit the unchanged readout in five cross-fitting partitions.
"""

from readout import *
from pack_profiles import reduce_rows


def prepare(cell):
    tic = time.time()
    h = short[cell]
    cc = MS / "cache_rna" / cell
    source = pd.read_table(cc / "profiles.tsv")
    base = pd.read_table(C / f"matched_{cell}.tsv")
    group = ["parent_key", "epa_sample_id", "dose_level", "dose_uM"]
    rows = base[group].merge(source, on=group, how="left", validate="one_to_one")
    assert rows.row_id.notna().all()
    allgenes = pd.read_table(A / "rna/common_genes.tsv")
    assert allgenes.symbol.is_unique and len(allgenes) == 18917
    raw = np.load(cc / "common_delta.npy", mmap_mode="r")
    assert raw.shape == (len(source), len(allgenes))
    keys = base.parent_key.unique().astype(str)
    assert np.array_equal(keys, np.sort(keys))
    ix = pos(keys)
    full = raw[rows.row_id.values]
    keys0, x = reduce_rows(base, full, [4, 6, 8])
    assert np.array_equal(keys, keys0)
    lm = pd.read_table(A / "rna/landmark_map.tsv")
    where = pd.Index(allgenes.hgnc_id).get_indexer(lm.hgnc_id[lm.both_observed])
    assert np.all(where >= 0)
    with np.load(C / f"{cell}.npz") as z:
        assert np.array_equal(z["ids"], keys)
        r = z["delta"]
        assert np.allclose(x[:, :, where], r, atol=1e-6)
        z9 = z["signed_rank"]
    print(
        cell,
        "verified",
        len(allgenes),
        len(keys),
        "all landmarks",
        round(time.time() - tic, 2),
        flush=True,
    )
    y = np.empty((len(keys), len(allgenes)), dtype=np.float32)
    for part in np.array_split(np.arange(len(keys)), 35):
        y[part] = ranked_delta(x[part]).mean(1)
    store(matpath(h + "Whole"), ix, y)
    save_npz(
        W / "profiles/whole" / f"{cell}.npz", ids=keys, genes=allgenes.symbol.to_numpy(str), delta=x
    )
    store(matpath(h + "Log"), ix, r.mean(1))
    del x, y, full
    rng = np.random.default_rng(875012)
    pp = z9.mean(1)
    shuffle = np.stack([row[rng.permutation(len(row))] for row in pp])
    store(matpath(h + "GeneShuffle"), ix, shuffle)
    for name in ["PR", "LDM", "DIC", "M"]:
        if name == "M":
            zz = z9
        else:
            jj, v = gen("matched", cell, name)
            assert np.array_equal(jj, ix)
            zz = ranked_delta(v)
        for k, tag in enumerate(["Low", "Mid", "High"]):
            store(matpath(h + tag + name), ix, zz[:, k])
        store(matpath(h + "Concat" + name), ix, zz.reshape(len(ix), -1))
    print("complete", cell, time.time() - tic, flush=True)


def fixed_score(s, part, keys):
    if outpath(s, part).exists():
        return
    p = np.full((N, len(keys)), np.nan)
    metrics = np.full((5, len(keys)), -1.0)
    for j, k in enumerate(keys):
        ii, x = read_x(k)
        assert set(s.sel) <= set(ii)
        for ex in exclusions[:5]:
            a, b = s.parts(ex)
            tr, te = local_index(ii, a), local_index(ii, b)
            p[b, j] = logit(x[tr], s.y[a], x[te])
        metrics[0, j] = np.mean([roc_auc_score(s.y[ix], p[ix, j]) for ix in s.blocks.values()])
    commit(s, part, keys, p, metrics)


def run_dose(arg):
    c, e, i, part = arg
    s = Split(c, e, i)
    h = short[c]
    now = time.time()
    names = [
        h + t + m for m in ["PR", "LDM", "DIC", "M"] for t in ["Low", "Mid", "High", "Concat"]
    ] + [h + "Log", h + "GeneShuffle"]
    fixed_score(s, part, names if part == "dose" else [h + "Whole"])
    return part, s.key, round(time.time() - now, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("-j", type=int, default=2)
    a = p.parse_args()
    if a.prepare:
        for c in cells:
            prepare(c)
    tasks = [t + (part,) for part in ["dose", "whole"] for t in tasklist(cells)]
    with mp.get_context("fork").Pool(a.j) as pool:
        for x in pool.imap_unordered(run_dose, tasks):
            print(x, flush=True)
