"""Recover graph batches from fitted partitions, independently of the training code.
The only graph-normalization exception permitted is a final batch of one atom.
"""

from base import *
from functools import lru_cache
import argparse
from itertools import combinations


@lru_cache(None)
def schedule(o, ex, seed):
    train = (series > 0) & (~np.isin(folds[:, o], (0,) + ex))
    u = np.flatnonzero(train)
    return u, atoms[u].min(), np.random.default_rng(seed)


def audit():
    size = int(cfg["fit"]["batch_compounds"])
    records = []
    summary = []
    for model in ["DeepCE", "scLong"]:
        epcnt = observations = 0
        live = {}
        for p in sorted((W / "rna" / "main" / model).glob("*/*/selection.json")):
            z = json.loads(p.read_text())
            u = tuple(z["ex"])
            o = z["outer"]
            fits = [("refit", 0, z["selected"], r) for r in z["refits"]]
            for q in sorted(p.parent.glob("cv_*.json")):
                _, h, j, seed = q.stem.split("_")
                fits.append(("validation", int(j), int(h), json.loads(q.read_text())))
            for ty, j, h, r in fits:
                ex = tuple(sorted(u + ((j,) if j else ())))
                ids0, smallest, rg = schedule(o, ex, r["seed"])
                assert smallest > 0 and len(ids0) == r["n_parents"]
                n = r["actual"]
                epcnt += n
                observations += n * ((len(ids0) + size - 1) // size)
                if len(ids0) % size != 1:
                    continue
                key = o, ex, r["seed"]
                if key not in live:
                    live[key] = (np.random.default_rng(r["seed"]), [])
                rng, tail = live[key]
                while len(tail) < n:
                    tail.append(rng.permutation(ids0)[-1])
                for epoch in np.flatnonzero(atoms[tail[:n]] == 1) + 1:
                    i = tail[epoch - 1]
                    assert series[i] == 1 and folds[i, o] > 0 and folds[i, o] not in ex
                    records.append(
                        dict(
                            model=model,
                            outer=o,
                            partition=p.parent.name,
                            fit=ty,
                            validation=j,
                            rate_index=h,
                            seed=r["seed"],
                            epoch=epoch,
                            parent_key=ids[i],
                        )
                    )
        nhits = sum(r["model"] == model for r in records)
        summary.append(dict(model=model, epochs=epcnt, batches=observations, singletons=nhits))
    return pd.DataFrame(records), pd.DataFrame(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    a = parser.parse_args()
    series = sum(cohort_mask(c).astype(int) for c in cells)
    with np.load(W / "raw/sclong/graphs.npz") as z:
        assert z["degree"].max() <= 4
        atoms = np.zeros(len(f), int)
        atoms[z["index"]] = z["mask"].sum(1) * series[z["index"]]
    assert np.array_equal(atoms > 0, series > 0)
    cases, table = audit()
    print(table.to_string(index=False))
    if a.final:
        for m in table.model:
            assert len(list((W / "rna/main" / m).glob("*/*/selection.json"))) == 55
        cases.to_csv(W / "validation/singletons.tsv", sep="\t", index=False)
        table.to_csv(W / "validation/graph_batches.tsv", sep="\t", index=False)
