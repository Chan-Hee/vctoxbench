"""Plate distributions of the identification measure in the L1000 control."""

from base import *


def aggregate():
    a = pd.read_table(W / "profiles/lincs/plate_units.tsv", float_precision="round_trip")
    keys = ["model", "drug", "shared", "plate", "parent_key"]
    assert not a.duplicated(keys + ["reversal"]).any()
    pairs = a.groupby(keys, as_index=False).agg(
        rows=("reversal", "size"), id_plate=("id_plate", "mean"), id_mixed=("id_mixed", "mean")
    )
    assert pairs.rows.eq(2).all()
    t = pairs.groupby(keys[:4], as_index=False).agg(
        n=("parent_key", "size"), id_plate=("id_plate", "mean"), id_mixed=("id_mixed", "mean")
    )
    summary = pd.read_table(W / "stats/lincs_plate_summary.tsv")
    for i in summary.itertuples():
        p = t[(t.model == i.model) & (t.drug == i.drug) & (t.shared == i.shared)]
        assert len(p) == i.nplate == 125 and p.n.sum() == i.n
        for k in ["id_plate", "id_mixed"]:
            assert abs(np.average(p[k], weights=p.n) - getattr(i, k)) < 1e-12
    print(
        t.groupby(["model", "drug", "shared"]).agg(
            {"id_plate": ["min", "max"], "id_mixed": ["min", "max"]}
        )
    )
    t.to_csv(W / "stats/plate_distribution.tsv", sep="\t", index=False)


if __name__ == "__main__":
    aggregate()
