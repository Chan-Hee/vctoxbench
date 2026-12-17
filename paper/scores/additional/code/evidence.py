"""Calculate the numbers printed in Table S7 and the paired attribution diagnostics."""

from pathlib import Path
import sys, pandas as pd, numpy as np
import contrasts as a

root = Path(sys.argv[1])
a.root = root
c = pd.read_table(root / "contrasts.tsv", float_precision="round_trip")
dose = pd.read_table(root / "dose_effects.tsv", float_precision="round_trip")


def select(df, g, sub, arm, ref):
    z = df[
        (df.analysis == g) & (df.subset == sub) & (df.augmented == arm) & (df.reference == ref)
    ]
    assert len(z) == 1, (g, sub, arm, ref)
    return z.iloc[0][["delta", "lower", "upper"]].astype(float).values


def triple(group, label, which, pre, m, v, ref):
    df = dose if which == "dose" else c
    collector.append(
        [
            group,
            label,
            *select(df, which, pre, v, ref),
            *select(df, which, pre, m, ref),
            *select(df, which, pre, m, v),
        ]
    )


collector = []
for doseid, display in [
    ("Lower", "1 and 10 µM"),
    ("High", "100 µM"),
    ("All", "All three concentrations"),
]:
    triple("dose", display, "dose", "all", "M_" + doseid, "V8_" + doseid, "QS")
triple(
    "imaging",
    "QSAR and cell imaging",
    "imaging",
    "MCF-7",
    "QS+Image+M",
    "QS+Image+V8",
    "QS+Image",
)
for tag, label in [
    ("SR", "Stress response (5)"),
    ("NR", "Nuclear receptor panel (7)"),
    ("in pilot", "HSE and p53"),
    ("absent from pilot", "Six outside the pilot"),
]:
    triple("assay", label, "assays", tag, "QS_M", "QS_V", "QS")
s = a.get("scores12")
comp = [
    ("QS+Magnitude", "QS+VMagnitude"),
    ("QS+Sim", "QS+VSim"),
    ("QS+Sim+Magnitude", "QS+VSim+VMagnitude"),
    ("QS+Sim+Magnitude+M", "QS+VSim+VMagnitude+VM"),
    ("QS+Sim", "QS+Magnitude"),
    ("QS+VSim+VMagnitude+VM", "QS+VSim+VMagnitude"),
]
a.means = []
a.per = []
z = a.frame(s, 20261218, comp, "main")
for k in comp:
    a.store("main", "equal", *k, a.avg(z, k))
cc = pd.DataFrame(a.means, columns=c.columns)
test = select(cc, "main", "equal", *comp[2])
assert np.max(abs(test - select(c, "main", "equal", *comp[2]))) < 1.0e-11
c = pd.concat([c, cc]).drop_duplicates(subset=["analysis", "subset", "augmented", "reference"])
for (m, v), label in zip(
    comp, ["Global changes", "Profile similarity", "Both summaries", "Summaries and gene score"]
):
    triple("profiles", label, "main", "equal", m, v, "QS")
columns = ["group", "condition"] + [
    f"{key}_{k}"
    for key in ("predicted", "measured", "difference")
    for k in ("change", "lo", "hi")
]
t = pd.DataFrame(collector, columns=columns)
print(t.round(4).to_string(index=False))
assert np.allclose(t.difference_change, t.measured_change - t.predicted_change)
t.to_csv(root / "support.tsv", sep="\t", index=False)
cc.to_csv(root / "feature_contrasts.tsv", sep="\t", index=False)
print(cc.round(5).to_string(index=False))
