"""Rebuild the primary features directly from the archived records.

The measured inputs are vehicle-adjusted log changes. The frozen generator
inputs here are the mean changes after simulation and stock aggregation,
before signed ranks. Raw sequencing and model inference are upstream steps.
"""

from pathlib import Path
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def compare_npz(path, target, *, exact=True):
    with np.load(path, allow_pickle=False) as a, np.load(target, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"Arrays differ for {path.name}")
        n = 0
        for key in a.files:
            vals, ref = a[key], b[key]
            if vals.dtype != ref.dtype or vals.shape != ref.shape:
                raise ValueError(f"Layout differs for {path.name}/{key}")
            if exact or vals.dtype.kind != "f":
                np.testing.assert_array_equal(vals, ref, err_msg=f"{path.name}/{key}")
            else:
                np.testing.assert_allclose(
                    vals, ref, rtol=0, atol=2e-11, err_msg=f"{path.name}/{key}"
                )
            n += vals.size
        return n


def chemical():
    # The study directory in the reconstruction workspace is a private copy.
    import assemble

    path = assemble.CACHE / "chemical.npz"
    if path.exists():
        raise FileExistsError(path)
    frame = assemble.read_panel()
    sizes = assemble.chemical_features(frame)
    count = compare_npz(path, ROOT / "study/cache_inputs/chemical.npz")
    print(f"Verified {count:,} structural feature entries including IDs and names ({sizes}).")


def profiles():
    from matrices import cells, short, C, cohort_mask, pos, gen, store, matpath, ranked_delta, fixed

    for cell in cells:
        h = short[cell]
        with np.load(C / f"{cell}.npz", allow_pickle=False) as z:
            idx = pos(z["ids"])
            np.testing.assert_array_equal(idx, np.flatnonzero(cohort_mask(cell)))
            np.testing.assert_array_equal(z["levels"], [4, 6, 8])
            measured = ranked_delta(z["delta"]).mean(1)
            store(matpath(h + "M"), idx, measured)
        for model in fixed:
            ids, x = gen(cell=cell, model=model)
            np.testing.assert_array_equal(ids, idx)
            store(matpath(h + model), idx, ranked_delta(x).mean(1))
        for k in ["M", *fixed]:
            name = matpath(h + k)
            compare_npz(name, ROOT / "matrix" / name.name)
            print(f"Matched {cell} {k} for {len(idx)} compounds.")


if __name__ == "__main__":
    work = Path.cwd()
    if (work / "study").is_symlink() or not work.is_relative_to(ROOT / "runs"):
        raise ValueError(
            "Use run.py refit or run.py structure, not the reconstruction module directly."
        )
    sys.path.insert(0, str(work / "study/analysis"))
    if sys.argv[1:] == ["chemical"]:
        chemical()
    elif sys.argv[1:] == ["profiles"]:
        profiles()
    else:
        raise ValueError("Choose chemical or profiles.")
