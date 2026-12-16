"""Cache native preprojection activations for the complete RNA profiles. No labels or treated RNA enter these calls."""

import sys, os, time
import numpy as np, pandas as pd

if sys.argv[1] == "graph":
    from deepicer import *
else:
    from frozen import *
    from base import save_npz, cells
D = W / "profiles/native_ft"


def verify(name, cell, request, forward, features, linear, sel, basal=None):
    with np.load(W / "profiles/main" / f"matched_{cell}_{name}.npz") as ar:
        target = ar["delta"]
        labels = ar["ids"]
    expected, rows = reduce_rows(request, forward, [4, 6, 8])
    assert np.array_equal(labels, expected)
    e = np.max(np.abs(rows - target))
    print("reference", name, cell, "max error", e, flush=True)
    assert e <= 2.0e-6
    if basal is None:
        basal = np.zeros(969, dtype="f4")
    H = np.asarray(features, "f4")
    k = linear.weight.detach().cpu().numpy()[sel]
    b = linear.bias.detach().cpu().numpy()[sel]
    assert k.shape == (969, H.shape[-1])
    i = pd.MultiIndex.from_product([labels, [4, 6, 8]])
    j = i.get_indexer(pd.MultiIndex.from_frame(request[["parent_key", "dose_level"]]))
    assert min(j) == 0 and np.bincount(j).min() >= 1 and np.bincount(j).max() <= 4
    count = np.bincount(j)
    if name == "PRnet":
        assert H.shape[0] == len(request) * 8
        H = H.reshape(len(request), 8, -1)
        # Every stock retained, including six positions with four stocks.
        indices = np.full((len(count), 4), -1, dtype=int)
        indices[j, pd.Series(j).groupby(j).cumcount().to_numpy()] = np.arange(len(j))
        assert (indices >= 0).sum() == len(j)
        assert np.array_equal(np.sort(indices[indices >= 0]), np.arange(len(j)))
        Z = H
    else:
        if name == "Perturbed-GE-LDM":
            H = H.reshape(len(request), 8, -1).mean(1)
        expected, Z = reduce_rows(request, H, [4, 6, 8])
        assert np.array_equal(labels, expected)
        Z = Z.reshape(-1, H.shape[-1])
        indices = np.arange(len(Z))[:, None]
    assert len(indices) == 3 * len(labels)
    print("activations", name, cell, Z.shape, indices.shape, flush=True)
    save_npz(
        D / (cell + "_" + name + ".npz"),
        ids=labels,
        k=k,
        b=b,
        basal=basal,
        H=Z,
        lookup=indices,
        raw=rows,
        n_stocks=len(request),
        max_abs_error=e,
    )


def graph_cache(cell):
    tic = time.time()
    meta = pd.read_table(C / f"matched_{cell}.tsv")
    inp = pd.DataFrame(
        dict(
            cell_iname=cell, i_SMILES=meta.smiles, pert_dose=meta.dose_uM, pert_time=meta.exposure_h
        )
    )
    ds = ICERDataset(inp.index.to_numpy(), inp, go, cc0)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=graph_collate_func
    )
    part = []
    feats = []
    keys = []
    with torch.no_grad():
        for graph, features, k in dl:
            out = model(graph, torch.stack(features), mode="eval")
            part.append(out[2].cpu().numpy()[:, ix])
            keys.extend(k)
            feats.append(out[-1].cpu().numpy())
    assert keys == list(range(len(ds)))
    verify(
        "DeepICER", cell, meta, np.concatenate(part), np.vstack(feats), model.mlp_decoder.fc5, ix
    )
    print("elapsed", time.time() - tic, flush=True)


def draw_cache(cell, vc, idx, emb):
    meta = pd.read_table(C / f"matched_{cell}.tsv")
    nr = idx.get_indexer(meta.parent_key)
    assert nr.min() >= 0
    start = time.time()
    vals = []
    linear = net.decoder.recon_decoder[0] if vc == "PRnet" else vae.decoder[-1]
    feat = []

    def hook(mod, x):
        feat.append(x[0].detach().float().cpu().numpy())

    h = linear.register_forward_pre_hook(hook)
    basal = data[cell + "_" + ("PRnet" if vc == "PRnet" else "LDM")].to_numpy()
    for j in range(0, len(meta), 256):
        sl = slice(j, j + 256)
        m = meta.iloc[sl]
        out = gen(
            vc,
            basal,
            cell,
            m.dose_uM.values,
            m.exposure_h.iloc[0],
            m.smiles.tolist(),
            emb[nr[sl]],
            m.seed.values,
            draws=8,
        )[0]
        vals.append(out[:, keep])
    h.remove()
    assert len(vals) == len(feat)
    verify(
        vc,
        cell,
        meta,
        np.vstack(vals),
        np.vstack(feat),
        linear,
        np.flatnonzero(keep),
        basal[keep].astype("f4"),
    )
    print("elapsed", time.time() - start, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "graph":
        for cell in cells:
            graph_cache(cell)
    else:
        idx, fpr, emb = embeddings()
        for cell in cells:
            draw_cache(cell, "PRnet", idx, fpr)
            draw_cache(cell, "Perturbed-GE-LDM", idx, emb)
