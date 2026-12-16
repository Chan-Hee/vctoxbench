"""Check the two zero-gain ties and the influence of individual assay–setting pairs."""

from estimate8 import SRC, FAMS, bases, roc_auc_score, np, pd


def main():
    sel = pd.read_table(SRC / "selections.tsv", float_precision="round_trip")
    scores = sel[FAMS].round(12)
    tied = scores.eq(scores.max(axis=1), axis=0)
    assert scores.idxmax(axis=1).equals(sel.selected)
    assert (tied.sum(axis=1) > 1).sum() == 2
    sel["last"] = scores.iloc[:, ::-1].idxmax(axis=1)
    sel["fallback"] = sel.selected.where(scores.max(axis=1) > 0, "Q")
    sel["ties"] = tied.sum(axis=1)
    sel.to_csv(SRC / "tie_checks.tsv", sep="\t", index=False)
    data = pd.read_table(SRC / "outer.tsv.gz", float_precision="round_trip")
    z = data.merge(
        sel[["setting", "assay", "outer", "selected", "last", "fallback"]],
        on=["setting", "assay", "outer", "selected"],
        validate="m:1",
    )
    assert len(z) == len(data)
    records = []
    for base in bases:
        for selection in ["selected", "last", "fallback"]:
            pred = z[base].copy()
            for m in FAMS:
                ix = z[selection] == m
                pred[ix] = z.loc[ix, base + "_" + m]
            if selection == "selected":
                np.testing.assert_array_equal(pred, z[base + "_V8"])
            gains = []
            for (c, e), sub in z.groupby(["setting", "assay"]):
                gain = roc_auc_score(sub.y, pred.loc[sub.index]) - roc_auc_score(sub.y, sub[base])
                gains.append(gain)
                records.append([base, selection, c, e, gain])
            records.append([base, selection, "Mean", "All", np.mean(gains)])
            loo = [np.delete(gains, i).mean() for i in range(12)]
            records.append([base, selection, "Leave one task out", "Minimum", min(loo)])
            records.append([base, selection, "Leave one task out", "Maximum", max(loo)])
    frame = pd.DataFrame(records, columns=["base", "rule", "setting", "assay", "delta"])
    frame.to_csv(SRC / "sensitivity.tsv", sep="\t", index=False)
    print(
        frame[frame.setting.isin(["Mean", "Leave one task out"])].round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
