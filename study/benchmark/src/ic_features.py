"""DeepICER graph-only comparator with the original molecular input and exposure.
The GCN node inputs append dose and time to atom features. No cell input is passed to this branch.
"""

from deepicer import *
from matrices import matpath, store, short


def fun(cell, screen=False):
    scope = "screening" if screen else "matched"
    meta = pd.read_table(C / f"{scope}_{cell}.tsv")
    if screen:
        from rdkit import Chem

        chem = meta.smiles.drop_duplicates()
        sizes = {s: Chem.MolFromSmiles(s).GetNumAtoms() for s in chem}
        big = meta.smiles.map(sizes) > 200
        assert meta.loc[big, "parent_key"].unique().tolist() == ["NSQLIUXCMFBZME"]
        meta = meta.loc[~big].reset_index(drop=True)
    start = time.time()
    inp = pd.DataFrame(
        dict(
            cell_iname=cell, i_SMILES=meta.smiles, pert_dose=meta.dose_uM, pert_time=meta.exposure_h
        )
    )
    ds = ICERDataset(inp.index.to_numpy(), inp, go, cc0)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=graph_collate_func
    )
    graph_all = []
    indices = []
    with torch.no_grad():
        for graph, feat, keys in dl:
            valid = graph.ndata["h"][:, -1].reshape(len(keys), 200, 1).eq(0)
            assert valid.sum(1).min() > 0
            if not indices:
                native = model(graph.clone(), torch.stack(feat), mode="eval")[0]
            x = model.drug_extractor(graph)
            if not indices:
                assert (native - x).abs().max().item() < 1.0e-6
            a = (x * valid).sum(1) / valid.sum(1)
            b = x.masked_fill(~valid, -torch.inf).amax(1)
            graph_all.append(torch.cat([a, b], 1).cpu().numpy())
            indices.extend(keys)
            if not len(indices) % 4096:
                print(scope, cell, len(indices), round(time.time() - start, 2), flush=True)
    assert indices == list(inp.index)
    k, x = reduce_rows(meta, np.vstack(graph_all), [4, 6, 8])
    h = short[cell]
    if screen:
        assert np.array_equal(pos(k), np.flatnonzero(cohort_mask("graphscreening")))
        with np.load(W / "profiles/main" / f"screening_{cell}_DeepICER.npz") as v:
            assert np.array_equal(v["ids"], k) and v["request_sha256"] == sha(
                C / f"screening_{cell}.tsv"
            )
        store(matpath("S" + h + "Gcn"), pos(k), x.mean(1))
        print(scope, cell, x.shape, flush=True)
        return
    assert np.array_equal(pos(k), np.flatnonzero(cohort_mask(cell)))
    with np.load(W / "profiles/native_ft" / (cell + "_DeepICER.npz")) as z:
        assert np.array_equal(z["ids"], k)
        latent = z["H"].reshape(len(k), 3, -1)
    store(matpath(h + "Gcn"), pos(k), x.mean(1))
    store(matpath(h + "ICLatent"), pos(k), latent.mean(1))
    print(cell, x.shape, latent.shape, flush=True)


if __name__ == "__main__":
    for c in args0[1:] or cells:
        fun(c.removeprefix("screen"), c.startswith("screen"))
