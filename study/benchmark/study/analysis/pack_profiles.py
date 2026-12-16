"""Convert one frozen generator's aligned exposure responses to the benchmark format.

No inference. Each row must be a change from the matched basal input on a native
scale, averaged over the configured draws. No benchmark-fitted component may
be used to generate a global response matrix.
"""

from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from assemble import CACHE, D, check, sha, CONFIG
from prepare_runs import G, verify_inputs


def reduce_rows(x, delta, levels):
    ix = pd.MultiIndex.from_frame(x[["parent_key", "dose_level"]])
    ids = np.sort(x.parent_key.unique().astype(str))
    levels = np.asarray(levels)
    keys = pd.MultiIndex.from_product([ids, levels])
    index = keys.get_indexer(ix)
    check((index >= 0).all() and len(delta) == len(index), "bad record axis")
    n = np.bincount(index, minlength=len(keys))
    check(n.min() > 0, "missing stock or tier")
    z = np.zeros((len(keys), delta.shape[1]), dtype=np.float64)
    np.add.at(z, index, delta)
    return ids, (z / n[:, None]).reshape(len(ids), len(levels), -1).astype("f4")


def run(cell, scope, model, raw, folder):
    _, genes = verify_inputs()
    path = CACHE / (scope + "_" + cell + ".tsv")
    meta = json.loads((D / "checks/preflight.json").read_text())
    request = next(r for r in meta["requests"] if r["file"] == path.name)
    digest = sha(path)
    check(digest == request["sha256"], "exposure request changed")
    for file, expected in meta["fingerprints"].items():
        check(sha(D / file) == expected, "changed " + file)
    x = pd.read_table(path)
    levels = CONFIG["nominal_levels"]
    with np.load(raw, allow_pickle=False) as a:
        for key, expected in [
            ("model", model),
            ("context", cell),
            ("scope", scope),
            ("request_sha256", digest),
            ("draws", G["draws"]),
            ("frozen_external", True),
        ]:
            check(a[key].item() == expected, "wrong " + key)
        check(np.array_equal(x.seed, a["seed"]), "misaligned exposure records")
        z = a["delta"]
        check(
            z.shape == (len(x), len(a["genes"])) and np.isfinite(z).all() and z.dtype.kind == "f",
            "bad predictions",
        )
        order = pd.Index(a["genes"])
        check(order.is_unique and set(genes) <= set(order), "ambiguous or missing gene")
        ids, arr = reduce_rows(x, z[:, order.get_indexer(genes)], levels)
    check(not np.array_equal(arr[:, 0], arr[:, 2]), "single-exposure output")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / (scope + "_" + cell + "_" + model + ".npz")
    check(not output.exists(), "output file exists")
    np.savez_compressed(
        output,
        model=model,
        context=cell,
        scope=scope,
        ids=ids,
        genes=genes,
        levels=levels,
        delta=arr,
        request_sha256=digest,
        source_sha256=sha(raw),
    )
    print(output, arr.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CONFIG["settings"], required=True)
    parser.add_argument("--scope", choices=CONFIG["scope"], required=True)
    parser.add_argument("--model", choices=G["ordered_generators"], required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    run(**vars(parser.parse_args()))
