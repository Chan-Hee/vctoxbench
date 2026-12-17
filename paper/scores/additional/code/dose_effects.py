"""Paired dose contrasts, always comparing the same scoring strategy within a task."""

import contrasts as a
import sys
from pathlib import Path
import pandas as pd
import numpy as np

a.root = Path(sys.argv[1])
a.per = []
a.means = []
d = a.get("dose_models")
models = ["PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "DCE", "CG", "V8", "M"]
comp = []
for m in models:
    for level in ["Lower", "High", "All"]:
        comp.append((m + "_" + level, "QS"))
    comp.append((m + "_High", m + "_Lower"))
    comp.append((m + "_High", m + "_All"))
comp.extend([("M_" + k, "V8_" + k) for k in ["Lower", "High", "All"]])
z = a.frame(d, 20261218, comp, "dose")
for k in comp:
    a.store("dose", "all", *k, a.avg(z, k))
    for c in ("HepaRG", "MCF7"):
        a.store("dose", c, *k, a.avg({b: r for b, r in z.items() if b[0] == c}, k))
a.store(
    "dose",
    "all",
    "M high minus lower",
    "V8 high minus lower",
    a.avg(z, ("M_High", "M_Lower")) - a.avg(z, ("V8_High", "V8_Lower")),
)
summ = pd.DataFrame(
    a.means,
    columns=[
        "analysis",
        "subset",
        "augmented",
        "reference",
        "delta",
        "lower",
        "upper",
        "valid",
    ],
)
q = a.get("scores12").sort_values(["context", "endpoint", "parent_key"])
d = d.sort_values(["context", "endpoint", "parent_key"])
for m in models:
    assert np.max(abs(d[m + "_All"].values - q["QS_" + m].values)) < 1.0e-8
for k, v in [("M_High", "QS+High"), ("M_Lower", "QS+NoHigh")]:
    assert np.max(abs(d[k].values - q[v].values)) < 1.0e-9
summ.to_csv(a.root / "dose_effects.tsv", sep="\t", index=False)
pd.DataFrame(
    a.per,
    columns=[
        "analysis",
        "context",
        "endpoint",
        "n",
        "active",
        "augmented",
        "reference",
        "base_auc",
        "combined_auc",
        "delta",
        "lower",
        "upper",
        "valid",
    ],
).to_csv(a.root / "dose_by_task.tsv", sep="\t", index=False)
print(
    summ[summ.subset.eq("all") & (summ.augmented.str.startswith(("M_", "V8_", "M ")))]
    .round(5)
    .to_string(index=False)
)
