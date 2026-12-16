"""Visualize a balanced, outcome-free subset of the L1000 plate comparison."""

from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

root = Path(__file__).resolve().parents[1]
folder = root / "profiles/lincs"
target = root / "validation/plate_ranks.npz"


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def normalize(x):
    r = rankdata(x, axis=-1, method="average")
    return unit(r - r.mean(1, keepdims=True))


def prepare():
    config = json.loads((root / "validation/plate_factorial.json").read_text())
    tab = pd.read_table(folder / "records.tsv")
    sub = tab[tab.plate.isin(config["selected"])]
    group = sub.groupby(["plate", "parent_key"], sort=True)
    count = group.size().unstack()
    keys = count.dropna(axis=1).columns
    assert count.index.tolist() == config["selected"] and len(keys) == config["n_shared"] == 355
    sel = sub[sub.parent_key.isin(keys)].copy()
    index = pd.MultiIndex.from_product([config["selected"], keys])
    inv = index.get_indexer(pd.MultiIndex.from_frame(sel[["plate", "parent_key"]]))
    assert (inv >= 0).all() and (np.bincount(inv) > 0).all()
    with np.load(folder / "series.npz") as z:
        assert np.array_equal(z["rows"], tab.idx)
        keep = z["keep"]
        assert keep.sum() == 969 if keep.dtype == bool else len(keep) == 969

        def agg(vals):
            x = vals[sel.index][:, keep]
            y = np.zeros((len(index), x.shape[1]), dtype="f8")
            np.add.at(y, inv, x)
            return (y / np.bincount(inv)[:, None]).astype("f4")

        obs = agg(z["post"])
        means = [agg(z[k]) for k in ["A", "B"]]
    data = dict(observed=unit(normalize(obs - means[0]) + normalize(obs - means[1])))
    for model in ["PR", "LDM"]:
        pair = []
        for repeat in ["", "_rev"]:
            with np.load(folder / (model + "_plate" + repeat + ".npz")) as z:
                pair.append(normalize(agg(z["delta"])))
        data[model] = unit(sum(pair))
    assert all(np.isfinite(r).all() and r.shape == (1065, 969) for r in data.values())
    np.savez_compressed(
        target,
        plate=index.get_level_values(0).to_numpy(str),
        parent_key=index.get_level_values(1).to_numpy(str),
        **{k: r.astype("f4") for k, r in data.items()},
    )


def nearest(d, plate, mol, k):
    """Equally weight tied members of the last neighbourhood shell."""
    np.fill_diagonal(d, np.inf)
    edge = np.partition(d, k - 1, axis=1)[:, k - 1, None]
    early = d < edge
    tie = d == edge
    w = (early + (k - early.sum(axis=1, keepdims=True)) * tie / tie.sum(axis=1, keepdims=True)) / k
    assert np.allclose(w.sum(axis=1), 1)
    return dict(
        n=len(d),
        neighbours=k,
        same_plate=(w * (plate[:, None] == plate)).sum(1).mean(),
        same_parent=(w * (mol[:, None] == mol)).sum(1).mean(),
        expected_plate=(len(np.unique(mol)) - 1) / (len(mol) - 1),
        expected_parent=(len(np.unique(plate)) - 1) / (len(mol) - 1),
        tied_boundary=(tie.sum(1) > 1).sum(),
    )


def check(embedding=True):
    from scipy.spatial.distance import cdist

    if embedding:
        from umap import UMAP
    else:
        stored = pd.read_table(root / "stats/plate_projection.tsv", float_precision="round_trip")
    results = []
    coords = []
    with np.load(target) as z:
        pl = z["plate"]
        mol = z["parent_key"]
        for source in ["PR", "LDM", "observed"]:
            vals = z[source]
            distances = cdist(vals, vals, metric="cosine")
            for k in [5, 15, 50]:
                results.append(
                    dict(source=source, space="genes", seed=0, **nearest(distances, pl, mol, k))
                )
            print(source, "in 969 genes", results[-2], flush=True)
            for seed in [101, 202, 303]:
                if embedding:
                    xy = (
                        UMAP(
                            n_neighbors=15,
                            min_dist=0.1,
                            n_components=2,
                            metric="cosine",
                            random_state=seed,
                            n_jobs=1,
                        )
                        .fit_transform(vals)
                        .astype("f8")
                    )
                else:
                    d = stored[(stored.source == source) & (stored.seed == seed)]
                    assert np.array_equal(pl, d.plate) and np.array_equal(mol, d.parent_key)
                    xy = d[["umap1", "umap2"]].to_numpy()
                assert np.isfinite(xy).all()
                coords.append(
                    pd.DataFrame(
                        dict(
                            source=source,
                            seed=seed,
                            plate=pl,
                            parent_key=mol,
                            umap1=xy[:, 0],
                            umap2=xy[:, 1],
                        )
                    )
                )
                dxy = cdist(xy, xy)
                for k in [5, 15, 50]:
                    results.append(
                        dict(
                            source=source, space="projection", seed=seed, **nearest(dxy, pl, mol, k)
                        )
                    )
                print(
                    source,
                    "seed",
                    seed,
                    "2-D plate and compound sharing",
                    results[-2]["same_plate"],
                    results[-2]["same_parent"],
                    flush=True,
                )
    if embedding:
        pd.concat(coords).to_csv(root / "stats/plate_projection.tsv", sep="\t", index=False)
    pd.DataFrame(results).to_csv(root / "stats/plate_neighbours.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.prepare:
        prepare()
    check(not a.check)
