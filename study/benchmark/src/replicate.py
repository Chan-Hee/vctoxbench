"""Independent-plate repeatability benchmark for the shared response space.
Use all three leave-one-plate-out comparisons per complete triplicate stock.
"""

from base import *
import time


def recover(cell):
    now = time.time()
    cc = MS / "cache_rna" / cell
    lm = (
        pd.read_table(A / "rna/landmark_map.tsv")
        .query("both_observed")
        .sort_values("model_gene_index")
    )
    fi = pd.read_table(A / f"rna/{cell}_files.tsv")
    df = pd.read_table(cc / "libraries.tsv").set_index("sample_id")
    raw = pd.read_table(cc / "profiles.tsv")
    query = pd.read_table(C / f"matched_{cell}.tsv")
    exact = ["parent_key", "cell", "epa_sample_id", "dose_level", "dose_uM", "exposure_h"]
    meta = (
        query[exact].merge(raw, how="left", on=exact, validate="one_to_one").reset_index(drop=True)
    )
    assert meta.sample_ids.notna().all()
    with np.load(cc / "landmarks.npz") as z:
        ref = z["delta"][meta.row_id, :][:, lm.model_gene_index]
        assert np.array_equal(z["genes"][lm.model_gene_index], lm.gene_symbol)
    feat = np.full((len(meta), 3, len(lm)), np.nan, dtype="f4")
    plate = np.full((len(meta), 3), "", dtype="U64")
    loc = lm[cell + "_index"].to_numpy(int)
    for pg, m in meta.groupby("pg_id"):
        checksum = fi.set_index("pg_id").loc[pg, "md5"]
        path = MS / "cache_rna/_stage" / cell / f"v1-{int(pg):02}-{checksum}.npz"
        with np.load(path) as r:
            library = r["sample_id"]
            counts = r["counts"][loc]
            q = df.loc[library]
            sf = q.size_factor.to_numpy()
            assert q.pg_id.eq(pg).all()
            ctrl = q.vehicle & q.qc
            assert (q.loc[ctrl, "size_factor"] > 0).all()
            tx = counts.T.astype("f4", order="C")
            np.divide(tx, sf[:, None], out=tx, where=sf[:, None] > 0)
            np.log2(tx + 0.5, out=tx)
            pos0 = {k: i for i, k in enumerate(library)}
            plate0 = q.plate_id.to_dict()
            means = {
                k: tx[[pos0[v] for v in tab.index]].mean(0)
                for k, tab in q[ctrl].groupby("plate_id")
            }
            nctrl = q[ctrl].groupby("plate_id").size()
            for row in m.itertuples():
                wells = row.sample_ids.split(";")
                plates = row.plate_ids.split(";")
                assert [plate0[w] for w in wells] == plates and len(set(plates)) == len(
                    wells
                ) == row.n_replicates
                for k, (w, p) in enumerate(zip(wells, plates)):
                    assert nctrl[p] >= 2
                    feat[row.Index, k] = tx[pos0[w]] - means[p]
                    plate[row.Index, k] = p
    error = np.max(np.abs(ref - np.nanmean(feat, axis=1)))
    assert error < 1e-5
    # Restrict to the same stocks at all three concentrations, each assayed on three distinct plates.
    keys = ["parent_key", "epa_sample_id"]
    sub = meta.loc[meta.groupby(keys).n_replicates.transform("min").eq(3)].copy()
    assert sub.groupby(keys).size().eq(3).all()
    assert all(
        len(set(t[0])) == 3 and all(set(p) == set(t[0]) for p in t)
        for t in np.split(plate[sub.index], len(sub) // 3)
    )
    ii = pos(np.sort(sub.parent_key.unique()))
    j = index.get_indexer(sub.parent_key)
    for k in range(3):
        order = np.argsort(plate[sub.index], axis=1)
        # Sorted plate identifiers provide a consistent physical replicate split over concentrations.
        assert len(order) == len(j)
    tmp = feat[sub.index][np.arange(len(j))[:, None], order]
    ix = np.searchsorted(ii, j)
    lev = np.searchsorted([4, 6, 8], sub.dose_level)
    allx = np.zeros((len(ii), 3, 3, 969), dtype="f8")
    cnt = np.zeros((len(ii), 3))
    np.add.at(allx, (ix, lev), tmp)
    np.add.at(cnt, (ix, lev), 1)
    assert np.all(cnt > 0) and np.all(cnt == cnt[:, [0]])
    v = (allx / cnt[:, :, None, None]).astype("f4")
    assert np.isfinite(v).all()
    save_npz(
        W / "profiles/replicates" / f"{cell}.npz",
        ids=ids[ii],
        delta=v,
        stock_n=cnt[:, 0],
        genes=lm.gene_symbol.to_numpy(str),
    )
    print(
        cell,
        "n",
        len(ii),
        "stocks",
        cnt[:, 0].sum(),
        "error",
        error,
        "seconds",
        time.time() - now,
        flush=True,
    )


if __name__ == "__main__":
    for c in cells:
        recover(c)
