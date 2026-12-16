"""Tanimoto neighborhoods and documented model overlap, computed without using model performance."""

from base import *
from qclassical import kernel
import argparse

D = W / "validation"


def flags():
    z = pd.read_table(DD / "validation/overlap_flags.tsv")
    z = z[z.cohort.isin(["either", "screening"])].copy()
    assert not z.parent_key.duplicated().any()
    z = z.set_index("parent_key").reindex(ids)
    keep = coverage.either.eq(1) | (coverage.screening.eq(1) & f.any_primary.eq(1))
    assert np.array_equal(z.cohort.notna().values, keep)
    data = f[
        [
            "parent_key",
            "outer_fold",
            "split_group",
            "scaffold_key",
            "scaffold_count",
            "smiles_count",
        ]
    ].copy()
    data["cohort"] = z.cohort.fillna("other").to_numpy()
    for name in ["PRnet", "LDM", "DeepICER"]:
        for s in ["parent", "scaffold"]:
            k = name + "_" + s
            data[k] = z[k].fillna(-1).astype(int).to_numpy()
    for n, methods in enumerate([["PRnet", "LDM"], ["PRnet", "LDM", "DeepICER"]], start=2):
        for test, axes in [("no_parent", ["parent"]), ("unlisted", ["parent", "scaffold"])]:
            data[test + str(n)] = (
                data[[k + "_" + axis for k in methods for axis in axes]].eq(0).all(axis=1)
            )
    with np.load(W / "profiles/encoders.npz") as enc:
        assert np.array_equal(enc["ids"], ids)
        data["molformer_tokens"] = enc["n_tokens"]
        data["molformer_exact"] = enc["exact"]
        data["molformer_unknown"] = enc["unknown_tokens"]
        data["molformer_short"] = (
            enc["exact"] & (enc["unknown_tokens"] == 0) & (enc["n_tokens"] <= 202)
        )
    with np.load(W / "profiles/chembert.npz") as enc:
        assert np.array_equal(enc["ids"], ids)
        data["chemberta_tokens"] = enc["sizes"]
        data["chemberta_unknown"] = enc["unknown"]
    data["outside_replication"] = ~data.parent_key.isin(
        pd.read_table(root / "external/flags.tsv").parent_key
    )
    data["dominant"] = groups == big
    data["unique_scaffold_assignment"] = data.scaffold_count == 1
    data["single_smiles"] = data.smiles_count == 1
    data["same_sample"] = f.same_DTXSID.eq(1)
    print(
        data.groupby("cohort")[
            [
                "no_parent2",
                "unlisted2",
                "unlisted3",
                "molformer_short",
                "outside_replication",
                "dominant",
                "same_sample",
            ]
        ]
        .sum()
        .to_string()
    )
    data.to_csv(D / "parent_audit.tsv", sep="\t", index=False)
    return data


def similarity(cohort, ep):
    coll = []
    for i in range(1, 6):
        s = Split(cohort, ep, i)
        m = fp[s.test].astype("f4")
        t = fp[s.tr].astype("f4")
        raw = kernel(m, t)
        best = np.argmax(raw, axis=1)
        # Direct integer bit counts avoid threshold rounding and multiplication overflow.
        numer = (m * t[best]).astype(bool).sum(axis=1)
        denom = ((m + t[best]) > 0).sum(axis=1)
        assert denom.min() > 0
        sim = numer / denom
        assert np.allclose(sim, raw.max(1), atol=1e-7)
        result = pd.DataFrame(
            dict(
                parent_key=ids[s.test],
                outer_fold=i,
                cohort=cohort,
                endpoint=ep,
                n_train=len(s.tr),
                intersection=numer,
                union=denom,
                similarity=sim,
                exact_fp=(sim == 1),
                bin=np.select([sim < 0.4, sim < 0.7], ["low", "middle"], default="high"),
            )
        )
        coll.append(result)
    return pd.concat(coll).sort_values("parent_key")


if __name__ == "__main__":
    root = W / "profiles"
    a = flags()
    b = pd.concat(
        [similarity(c, e) for c in cells + ["both", "screening"] for e in eps], ignore_index=True
    )
    assert not b.duplicated(["parent_key", "cohort", "endpoint"]).any()
    print(b[b.cohort.eq("screening")].groupby(["endpoint", "bin"]).size().unstack())
    print("Tanimoto=1", b.groupby("cohort").exact_fp.sum().to_dict())
    b.to_csv(D / "similarity.tsv", sep="\t", index=False)
