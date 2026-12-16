"""Prepare fold-invariant feature matrices. Materialize signed ranks once, enforce the locked axes."""

from base import *
import argparse, time

root = W / "profiles"
fixed = {"PR": "PRnet", "LDM": "Perturbed-GE-LDM", "DIC": "DeepICER"}
short = {"HepaRG": "H", "MCF7": "F"}
structs = ["FFP", "MoL", "CB", "FP", "FP1"]


def name(ctx):
    return "HepaRG" if ctx == "H" else "MCF7"


def store(path, ii, x):
    assert np.isfinite(x).all() and len(ii) == len(x) and len(np.unique(ii)) == len(ii)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(path, index=ii, x=np.ascontiguousarray(x))


def gen(scope="matched", cell="HepaRG", model="PR", series="main", key="delta"):
    path = root / series / f"{scope}_{cell}_{fixed[model]}.npz"
    tab = (W / "raw" if scope == "low" else C) / f"{scope}_{cell}.tsv"
    with np.load(path) as z, np.load(C / f"{cell}.npz") as ref:
        assert (
            z["model"].item() == fixed[model]
            and z["context"].item() == cell
            and z["scope"].item() == scope
        )
        assert np.array_equal(z["genes"], ref["genes"])
        assert z["request_sha256"].item() == sha(tab)
        sk = pos(z["ids"])
        assert np.array_equal(
            sk,
            np.flatnonzero(
                cohort_mask({"matched": cell, "screening": scope, "low": "lowMCF7"}[scope])
            ),
        )
        assert np.array_equal(z["levels"], [4, 6] if scope == "low" else [4, 6, 8])
        return sk, z[key]


def matpath(key):
    return W / "matrix" / (key + ".npz")


def getmat(key, expand=True):
    with np.load(matpath(key)) as z:
        ii, x = z["index"], z["x"]
        return put(ii, x) if expand else (ii, x)


def build():
    for cell in cells:
        h = short[cell]
        with np.load(C / f"{cell}.npz") as z:
            ii = pos(z["ids"])
            assert np.array_equal(ii, np.flatnonzero(cohort_mask(cell)))
            assert np.allclose(z["M"], ranked_delta(z["delta"]).mean(1))
            store(matpath(h + "M"), ii, z["M"])
            store(matpath(h + "Dose"), ii, np.log1p(z["dose_uM"].astype("f4")))
            # Scalar expression perturbation magnitude. This control uses no gene identity.
            z0 = z["delta"]
            intensity = np.concatenate(
                [
                    np.mean(np.abs(z0), axis=-1),
                    np.mean(z0, axis=-1),
                    np.sqrt(np.mean(z0**2, axis=-1)),
                    np.mean(z0 > 0, axis=-1),
                ],
                1,
            )
            store(matpath(h + "Magnitude"), ii, intensity.astype("f4"))
        for scope in ["matched", "screening", "low"]:
            if scope == "low" and cell != "MCF7":
                continue
            sc = {"matched": "", "screening": "S", "low": "2"}[scope]
            if sc == "2":
                with np.load(root / "low_measure.npz") as z:
                    store(matpath("2FM"), pos(z["ids"]), z["M"])
            for model in fixed:
                if model == "DIC" and scope != "matched":
                    continue
                variants = [("main", "delta", "")]
                if model != "DIC":
                    if scope == "matched":
                        variants.extend(
                            [
                                ("basal", "delta", "b"),
                                ("repeat", "delta", "r"),
                                ("main", "delta4", "4"),
                            ]
                        )
                elif cell == "MCF7":
                    variants += [("native", "delta", "n")]
                for series, field, suffix in variants:
                    key = sc + h + model + suffix
                    out = matpath(key)
                    if out.exists():
                        continue
                    ii, x = gen(scope, cell, model, series, field)
                    value = np.concatenate(
                        [
                            ranked_delta(chunk).mean(1)
                            for chunk in np.array_split(x, 1 + len(x) // 800)
                        ]
                    )
                    store(out, ii, value)
                    print(key, len(ii), flush=True)
    for fn, subs in [
        ("encoders", [("ffp", "FFP"), ("molformer", "MoL")]),
        ("chembert", [("features", "CB")]),
        ("morgan1024", [("bits", "FP1")]),
    ]:
        with np.load(root / (fn + ".npz")) as enc:
            assert np.array_equal(ids, enc["ids"])
            for k, key in subs:
                store(matpath(key), np.arange(N), enc[k])
    store(matpath("FP"), np.arange(N), fp)


if __name__ == "__main__":
    build()
