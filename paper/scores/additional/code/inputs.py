"""Export the existing held-out scores needed to interpret the independent review."""

from pathlib import Path
import sys, numpy as np, pandas as pd

root = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def read(p):
    return pd.read_table(root / p, float_precision="round_trip")


def save(d, f):
    assert not d.duplicated(["context", "endpoint", "parent_key"]).any()
    assert (
        d.groupby("split_group").outer_fold.nunique().max() == 1
        and d.groupby("parent_key").split_group.nunique().max() == 1
    )
    d.to_csv(out / f, sep="\t", index=False, compression={"method": "gzip", "mtime": 0})


def build():
    p = read("benchmark/study/analysis/panel/compounds.tsv")
    keys = ["context", "endpoint", "parent_key", "outer_fold", "split_group", "y"]
    full = read("figure2/source_data/outer.tsv.gz").rename(
        columns={"setting": "context", "assay": "endpoint", "outer": "outer_fold"}
    )
    assert len(full) == 11097 and full.parent_key.nunique() == 1839
    a = read("analysis/results/dose_scores_verified.tsv")
    z = read("analysis/results/predicted_summary_scores.tsv")
    f = full.merge(
        a[
            keys
            + ["QS", "QS+M", "QS+V", "QS+W", "QS+High", "QS+NoHigh", "QS+Low", "QS+Mid", "Q+W"]
        ],
        on=keys,
        validate="1:1",
        suffixes=("", "_verify"),
    )
    assert len(f) == len(a) == len(full)
    for k0, k in [("QS", "QS_verify"), ("QS_M", "QS+M"), ("QS_V", "QS+V")]:
        assert abs(f[k0] - f.pop(k)).max() < 1.0e-9
    summary = [
        "QS+Magnitude",
        "QS+Sim",
        "QS+Sim+Magnitude",
        "QS+Sim+Magnitude+M",
        "QS+ConcatM",
        "QS+VMagnitude",
        "QS+VSim",
        "QS+VSim+VMagnitude",
        "QS+VSim+VMagnitude+VM",
        "QS+VConcatM",
    ]
    f = f.merge(
        z[keys + ["QS", "QS+V", "QS+M"] + summary],
        on=keys,
        validate="1:1",
        suffixes=("", "_verify"),
    )
    assert len(f) == len(z) == len(full)
    for k0, k in [("QS", "QS_verify"), ("QS_M", "QS+M"), ("QS_V", "QS+V")]:
        assert abs(f[k0] - f.pop(k)).max() < 1.0e-9
    save(f, "scores12.tsv.gz")
    parts = []
    for c, h in [("MCF7", "F"), ("HepaRG", "H")]:
        for e in ["HSE", "p53", "ATAD5", "AR", "AR_LBD", "ER_LBD", "Aromatase", "PPARg"]:
            for j in range(1, 6):
                with np.load(root / f"analysis/scores/{c}_{e}_{j}.npz") as data:
                    d = (
                        p.loc[data["index"], ["parent_key", "outer_fold", "split_group", e]]
                        .rename(columns={e: "y"})
                        .copy()
                    )
                    d["y"] = d["y"].astype(int)
                    d["context"] = c
                    d["endpoint"] = e
                    assert d.outer_fold.eq(j).all()
                    for name, k in [("QS", "QS"), ("QS_M", f"QS+{h}M"), ("QS_V", f"QS+{h}V")]:
                        d[name] = data["pred"][:, data["columns"].tolist().index(k)]
                    parts.append(d)
    extra = pd.concat(parts, ignore_index=True)
    assert len(extra) == 18920 and extra.parent_key.nunique() == 1801 and extra.y.sum() == 1013
    d = pd.concat([f[keys + ["QS", "QS_V", "QS_M"]], extra], ignore_index=True)
    print("28 tasks", len(d), d.parent_key.nunique(), d.split_group.nunique())
    save(d, "scores28.tsv.gz")


if __name__ == "__main__":
    build()
