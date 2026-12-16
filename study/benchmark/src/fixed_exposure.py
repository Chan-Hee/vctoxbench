"""A separate, single-exposure comparison. Keep exact HepaRG 10 µM stocks only."""

from matrices import *
from extra_native import chars, genes, mask, wave, perturbnet
from pack_profiles import reduce_rows
import torch


def meta():
    x = pd.read_table(C / "matched_HepaRG.tsv")
    ix = x.dose_level.eq(6) & x.dose_uM.eq(10) & x.exposure_h.eq(24)
    sel = x.smiles.map(lambda s: len(s) <= 120 and set(s) <= set(chars))
    assert x[ix].parent_key.nunique() == 1022
    h = x[ix & sel].copy()
    smi = h.drop_duplicates("parent_key").sort_values("parent_key")
    assert len(smi) == 1000 and np.array_equal(
        smi.smiles.values, f.loc[pos(smi.parent_key), "smiles"].values
    )
    path = W / "raw/exact_HepaRG.tsv"
    if not path.exists():
        h.to_csv(path, sep="\t", index=False)
    return x, h, smi


def exact():
    full, x, smi = meta()
    mm = MS / "cache_rna/HepaRG"
    met = pd.read_table(mm / "profiles.tsv")
    r = x.merge(
        met,
        on=["parent_key", "epa_sample_id", "dose_level", "dose_uM", "cell"],
        validate="one_to_one",
        how="left",
    )
    assert not r.row_id.isna().any()
    pp = pos(smi.parent_key)

    def save(name, v):
        assert v.shape == (len(smi), 969) and np.isfinite(v).all()
        save_npz(
            root / "exact" / f"{name}.npz",
            ids=smi.parent_key.to_numpy(str),
            delta=v,
            genes=genes[mask].astype(str),
        )
        store(matpath("EH" + name), pp, ranked_delta(v))

    def actual(name, mat):
        u, vec = reduce_rows(x, mat, [6])
        assert np.array_equal(u, smi.parent_key)
        save(name, vec[:, 0, mask])

    with np.load(mm / "landmarks.npz") as z:
        assert np.array_equal(z["genes"], genes)
        actual("M", z["delta"][r.row_id.to_numpy()])
    for name in ["PR", "LDM"]:
        with np.load(root / "main/rows" / f"matched_HepaRG_{fixed[name]}.npz") as z:
            assert np.array_equal(z["genes"], genes) and np.array_equal(full.seed, z["seed"])
            actual(name, z["delta"][x.index.values])
    b = pd.read_table(A / "models_audit/vehicle_primary.tsv")
    assert np.array_equal(b.gene_symbol, genes)
    basal = torch.as_tensor(b.HepaRG_LDM.to_numpy().copy(), dtype=torch.float32)[None]
    print("eligible", len(smi), len(x), "stocks", flush=True)
    for name, loader in [("WAVE", wave), ("PN", perturbnet)]:
        fn, order, h = loader()
        start = time.time()
        cache = W / "tmp" / ("exact" + name)
        cache.mkdir(exist_ok=True)
        preds = []
        for row, s in enumerate(smi.smiles):
            p = cache / (str(row) + ".npz")
            if p.exists():
                with np.load(p) as z:
                    assert z["s"].item() == s and z["sha"].item() == h
                    draws = z["draws"]
            else:
                samples = []
                for k in range(8):
                    torch.manual_seed(20261214 + row * 8 + k)
                    samples.append((fn(s, basal[:, order])[:, np.argsort(order)] - basal)[0, mask])
                draws = torch.stack(samples).numpy()
                assert np.isfinite(draws).all()
                if row == 0:
                    torch.manual_seed(20261214)
                    v = (fn(s, basal[:, order])[:, np.argsort(order)] - basal)[0, mask]
                    assert np.array_equal(v.numpy(), draws[0])
                save_npz(p, s=s, sha=h, draws=draws)
            preds.append(draws)
            if (row + 1) % 100 == 0:
                print(name, row + 1, round(time.time() - start, 1), flush=True)
        save(name, np.mean(preds, axis=1))
        save_npz(
            root / "exact" / f"{name}_mc.npz",
            draws=np.stack(preds),
            ids=smi.parent_key.to_numpy(str),
        )


if __name__ == "__main__":
    with torch.inference_mode():
        exact()
