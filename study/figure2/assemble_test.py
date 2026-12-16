"""Join locked outer predictions to unmasked labels only after nested selection."""

from select8 import HERE, SRC, FAMS, contexts
from estimate import read, cells, eps, W
import pandas as pd
import numpy as np


def main():
    sel = pd.read_table(SRC / "selections.tsv").set_index(["setting", "assay", "outer"])
    assert sel.index.is_unique and len(sel) == 60
    wide = pd.read_table(HERE / "wide" / "pred.tsv", float_precision="round_trip")
    assert not wide.duplicated(["setting", "assay", "idx"]).any()
    out = []
    for c in cells:
        h = contexts(c)
        for e in eps:
            z, _ = read(c, e, "all")
            assignment = sel.loc[(c, e, slice(None)), "selected"].droplevel([0, 1])
            tab = (
                z[["outer_fold", "split_group", "parent_key", "y"]]
                .rename(columns={"outer_fold": "outer"})
                .copy()
            )
            tab["setting"] = c
            tab["assay"] = e
            tab["idx"] = z.index
            tab["selected"] = tab.outer.map(assignment)
            ext = wide[(wide.setting == c) & (wide.assay == e)].set_index("idx").loc[z.index]
            assert np.array_equal(ext.outer, tab.outer)
            for q in ["Q", "QS", "QS_full"]:
                tab[q] = ext[q] if q == "QS_full" else z[q]
                for m in FAMS + ["M"]:
                    tab[q + "_" + m] = ext[m] if q == "QS_full" else z[q + "+" + h + m]
                tab[q + "_V8"] = np.choose(
                    [FAMS.index(m) for m in tab.selected], [tab[q + "_" + m] for m in FAMS]
                )
                if q != "QS_full":
                    for m in ["V", "V3"]:
                        tab[q + "_" + m] = z[q + "+" + h + m]
            out.append(tab)
    data = pd.concat(out, ignore_index=True)
    assert len(data) == 11097 and data.parent_key.nunique() == 1839
    assert data.groupby("split_group").outer.nunique().max() == 1
    assert data.notna().all().all()
    data.to_csv(
        SRC / "outer.tsv.gz", sep="\t", index=False, compression=dict(method="gzip", mtime=0)
    )
    from shutil import copyfile

    copyfile(W / "stats" / "primary.tsv", SRC / "original_primary.tsv")


if __name__ == "__main__":
    main()
