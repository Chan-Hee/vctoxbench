"""Align stock-specific prompts and keep all distinct concentration requests for the decoder and LoRA."""

from matrices import *
import torch
from safetensors.torch import load_file

d = root / "cell"


def mapping():
    df = pd.read_table(d / "rows_matched.tsv")
    info = json.loads((d / "manifest_matched.json").read_text())
    mol = []
    ctx = []
    main = []
    extra = []
    weight = []
    xmap = []
    i0 = 0
    for i, cell in enumerate(cells):
        path = C / f"matched_{cell}.tsv"
        s = pd.read_table(path)
        assert sha(path) == info[cell]["request_hash"]
        t = df[df.cell == cell].copy()
        assert np.array_equal(t.request_row, np.arange(len(s)))
        s["lookup"] = t.lookup.values
        with np.load(C / f"{cell}.npz") as v:
            keys = v["ids"]
            levels = v["levels"]
        mol.extend(pos(keys))
        ctx.extend([i] * len(keys))
        grouped = s.groupby(["parent_key", "dose_level"]).lookup.apply(list)
        for k in keys:
            for lev in levels:
                q = grouped.loc[(k, lev)]
                a = list(dict.fromkeys(q))
                assert 1 <= len(a) <= 2
                main.append(a[0])
                xmap.append(len(extra) if len(a) == 2 else -1)
                if len(a) == 2:
                    extra.append(a[1])
                weight.append(1 - q.count(a[0]) / len(q))
        i0 += len(keys)
    shape = (i0, 3)
    mapping = np.r_[main, extra]
    assert len(np.unique(mapping)) == info["n_unique"] and min(mapping) == 0
    assert len(main) == 8340 and len(extra) == 64
    return dict(
        mol=np.array(mol),
        ctx=np.array(ctx),
        m1=np.array(main).reshape(shape),
        m2=np.array(extra),
        lookup=np.array(xmap).reshape(shape),
        wt=np.array(weight, dtype="f4").reshape(shape),
    )


def collate():
    table = mapping()
    files = sorted((d / "matched").glob("*.safetensors"))
    blocks = [load_file(p) for p in files]
    idx = torch.cat([b["idx"] for b in blocks])
    o = torch.argsort(idx)
    assert torch.equal(idx[o], torch.arange(8404))

    def array(k):
        return torch.cat([z[k] for z in blocks])[o].float().numpy()

    x = {k: array(k) for k in ["act", "resid", "ple", "hidden", "down", "chem"]}
    primary = table["m1"]
    other = table["m2"]
    weight = table["wt"]
    smi = x.pop("chem")

    def merged(a):
        ii = primary
        z = a[ii]
        e = a[other][table["lookup"]]
        w = weight.reshape(list(weight.shape) + [1] * (a.ndim - 1))
        return z + w * (e - z)

    x["hidden"] = merged(x["hidden"])
    # The SMILES tokens are causal and precede concentration metadata.
    z = merged(smi).mean(1)
    for c, cell in enumerate(cells):
        ii = table["ctx"] == c
        store(matpath(short[cell] + "CGMol"), table["mol"][ii], z[ii])
    quality = dict(
        count=len(idx),
        min_cosine=float(array("tail_cosine").min()),
        max_error=float(array("tail_error").max()),
        stock_pairs=int((weight > 0).sum()),
        combined_shape=x["hidden"].shape,
    )
    assert np.isfinite(x["hidden"]).all()
    print(quality, flush=True)
    save_json(W / "validation/cell_suffix.json", quality)
    save_npz(d / "collated.npz", **table, **x)


if __name__ == "__main__":
    collate()
