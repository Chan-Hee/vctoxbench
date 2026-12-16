"""Verify actual shortlists without using any function from triage.py."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parents[1]


def main():
    t = here / "stats"
    read = lambda name: pd.read_table(t / ("triage_" + name + ".tsv"), float_precision="round_trip")
    dec = read("decisions")
    assert len(dec) == 2 * 11097
    cases = read("cases").query('split=="main" and selection=="within"')
    macro = read("macro").query('split=="main" and selection=="within"')
    records = []
    audit = []
    mmp = []
    by = ["reference", "context", "endpoint"]
    for (ref, cell, e), sub in dec.groupby(by, sort=True):
        ne = len(sub)
        quota = (ne + 9) // 10
        group = sub.groupby("outer_fold")
        shares = group.size() * quota
        alloc = shares // ne
        for j in (
            (shares % ne).sort_values(ascending=False, kind="stable").index[: quota - alloc.sum()]
        ):
            alloc.loc[j] += 1
        for i, x in group:
            x = x.set_index("parent_key")
            assert x.index.is_unique
            slots = alloc.loc[i]
            assert x.assay_slots.eq(slots).all()
            priority = {}
            for k in ("reference", "V", "M", "Whole"):
                scores = x[k + "_score"].to_dict()
                priority[k] = sorted(
                    list(x.index),
                    key=lambda j: (-scores[j], hashlib.sha256(j.encode("ascii")).hexdigest()),
                )
                assert x.loc[priority[k], k + "_rank"].tolist() == list(range(1, len(x) + 1)), (
                    ref,
                    cell,
                    e,
                    i,
                    k,
                )
            ordered = priority["reference"]
            base = set(ordered[:slots])
            for rule in ("boundary", "double", "fivefold", "all"):
                keep = slots // 2 if rule == "boundary" else 0
                number = {
                    "boundary": slots,
                    "double": 2 * slots,
                    "fivefold": 5 * slots,
                    "all": len(ordered),
                }[rule]
                candidates = set(ordered[keep : keep + number])
                y = x.y.to_dict()
                active = lambda subset: sum(y[j] for j in subset)
                for name in ("V", "M", "Whole"):
                    selected = [j for j in priority[name] if j in candidates][: slots - keep]
                    chosen = set(ordered[:keep] + selected)
                    assert len(chosen) == slots and (chosen ^ base) <= candidates
                    records.append(
                        (
                            ref,
                            cell,
                            e,
                            rule,
                            name,
                            i,
                            len(candidates),
                            slots,
                            active(base),
                            active(chosen),
                            active(chosen - base),
                            active(base - chosen),
                            len(chosen - base),
                        )
                    )
                    if (cell, e, ref, name, rule) == ("MCF7", "MMP", "QS", "Whole", "boundary"):
                        z = x.loc[sorted(candidates)].copy()
                        z["before"] = z.index.isin(base)
                        z["after"] = z.index.isin(chosen)
                        for tag, key in [("before", "reference"), ("after", "Whole")]:
                            lo = z.loc[~z[tag], key + "_score"].max()
                            hi = z.loc[z[tag], key + "_score"].min()
                            assert lo < hi
                            z[tag + "_cutoff"] = (lo + hi) / 2
                            z[tag + "_margin"] = z[key + "_score"] - z[tag + "_cutoff"]
                            assert (z[tag + "_margin"].gt(0) == z[tag]).all()
                        mmp.append(z.reset_index())
    cols = by + ["strategy", "arm"]
    counts = [
        "candidates",
        "tested",
        "original_hits",
        "hits",
        "added_active",
        "lost_active",
        "n_changed",
    ]
    tab = pd.DataFrame(records, columns=cols + ["fold"] + counts)
    totals = tab.groupby(cols)[counts].sum()
    target = cases.set_index(cols).loc[totals.index]
    assert len(target) == len(totals) == 288
    for k in counts[:4]:
        assert target[k].eq(totals[k]).all()
    totals["net"] = totals.added_active - totals.lost_active
    assert totals.net.eq(target.net).all()
    totals["change_pp"] = 100 * totals.net / totals.tested
    assert np.allclose(totals.change_pp, target.change_pp, atol=1.0e-12, rtol=0)
    keys = ["reference", "strategy", "arm"]
    chk = totals.groupby(keys).change_pp.mean()
    gap = np.max(np.abs(chk - macro.set_index(keys).loc[chk.index].change_pp))
    assert gap < 1.0e-11
    print(
        len(tab),
        "fold decisions,",
        len(totals),
        "cases,",
        len(chk),
        "mean changes verified. Max error",
        gap,
    )
    totals.reset_index().to_csv(t / "triage_exchanges.tsv", sep="\t", index=False)
    pd.concat(mmp).to_csv(t / "triage_mmp.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
