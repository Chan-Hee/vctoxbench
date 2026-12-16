"""Cross-tabulate within-fold ranks of disjoint gene scores without fitting any labels."""

from base import *
from pair_rank import draws
from scipy.stats import rankdata
from signature_profiles import path, split_path
from itertools import product

st = W / "stats"


def decile(val, ix):
    keys = folds[ix, 0]
    out = np.zeros_like(val, dtype=np.int16)
    for fold in np.unique(keys):
        p = keys == fold
        a = rankdata(val[p], axis=0, method="average")
        out[p] = np.floor((a - 0.5) * 10 / sum(p))
    assert out.min() >= 0 and out.max() <= 9
    return out


def counts(x, y):
    n = x.shape[0]
    assert x.shape == y.shape == (n, 62)
    v = (x * 10 + y) + np.arange(n)[:, None] * 100
    hit = np.bincount(v.ravel(), minlength=n * 100).reshape(n, 100)
    assert np.all(hit.sum(1) == 62)
    return hit


def collect(cell, w):
    with np.load(path(cell)) as scores, np.load(split_path(cell)) as z:
        loc = z["index"]
        ix = np.searchsorted(scores["index"], loc)
        assert np.array_equal(scores["index"][ix], loc)
        assert np.array_equal(scores["names"], z["names"])
        models = [
            "ExPO",
            "kNN",
            "PR",
            "LDM",
            "DIC",
            "TuneDIC",
            "Ridge",
            "CG",
            "CPA",
            "sL",
            "DCE",
            "LPM",
            "sLPM",
        ]
        test = {m: decile(scores["X_" + m][ix], loc) for m in models}
        inputs = {h: decile(z["X_" + h], loc) for h in ["1", "2", "3", "12", "13", "23"]}
        reference = {h: decile(z["Ref_" + h], loc) for h in ["1", "2", "3"]}
    n = len(loc)
    wt = w[:, loc]
    out = {}
    tallies = []
    for ref, c in zip("123", ["23", "13", "12"]):
        a = {**test, "M2": inputs[c], "M1shared": inputs[ref]}
        for k in range(2):
            a["M1other_" + str(k)] = inputs[c[k]]
            a["M2shared_" + str(k)] = inputs["".join(sorted([ref, c[k]]))]
        for tag, x in a.items():
            hit = counts(x, reference[ref])
            key = tag.split("_")[0]
            out[key] = out.get(key, 0) + hit
    probs = {}
    for tag, a in out.items():
        nrot = 6 if tag in ("M2shared", "M1other") else 3
        assert np.all(a.sum(1) == 62 * nrot)
        total = (wt @ a).reshape(len(wt), 10, 10)
        nxy = total / total.sum((1, 2), keepdims=True)
        xx = nxy.sum(2, keepdims=True)
        yy = nxy.sum(1, keepdims=True)
        assert yy.min() > 0
        if xx.min() == 0:
            print("missing deciles", cell, tag, np.round(xx[0, :, 0], 5))
        cond = np.divide(nxy, xx, out=np.full_like(nxy, np.nan), where=xx > 0)
        probs[tag] = {
            "lift": cond / yy,
            "conditional": cond,
            "marginal": np.broadcast_to(yy, nxy.shape),
        }
        for j, k in product(range(10), repeat=2):
            tallies.append(
                dict(
                    cell=cell,
                    source=tag,
                    landmark=j + 1,
                    reference=k + 1,
                    n=n,
                    rotations=nrot,
                    signatures=62,
                    observations=int(total[0, j, k]),
                    in_input=int(total[0, j].sum()),
                    in_reference=int(total[0, :, k].sum()),
                )
            )
        for j in [0, 9]:
            if xx[0, j, 0] == 0:
                continue
            assert np.allclose(probs[tag]["conditional"][0, j], total[0, j] / total[0, j].sum())
    return probs, tallies


def run():
    universe = np.flatnonzero(cohort_mask(cells[0]) | cohort_mask(cells[1]))
    w = np.zeros((2001, len(f)))
    w[:, universe] = draws(groups[universe], n=2000, seed=729082)
    vals = {}
    counts = []
    for c in cells:
        vals[c], tallies = collect(c, w)
        counts.extend(tallies)
    pooled = {
        key: {
            met: np.mean([vals[c][key][met] for c in cells], axis=0)
            for met in ["lift", "conditional", "marginal"]
        }
        for key in vals[cells[0]]
    }
    vals["combined"] = pooled
    rec = []
    for c, v in vals.items():
        for tag, r in v.items():
            for x, y in product(range(10), repeat=2):
                a = dict(cell=c, source=tag, landmark=x + 1, reference=y + 1, draws=len(w) - 1)
                for name, z in r.items():
                    t = z[:, x, y]
                    a[name] = t[0]
                    a[name + "_draws"] = np.isfinite(t[1:]).sum()
                    if a[name + "_draws"] == len(w) - 1:
                        a[name + "_lo"], a[name + "_hi"] = np.quantile(t[1:], [0.025, 0.975])
                rec.append(a)
    d = pd.DataFrame(rec)
    d = d.merge(
        pd.DataFrame(counts),
        how="left",
        on=["cell", "source", "landmark", "reference"],
        validate="one_to_one",
    )
    d.to_csv(st / "signature_grid.tsv", sep="\t", index=False)
    print(d.lift.min(), d.lift.max())
    print(
        d.query('landmark==10 and reference==10 and cell=="combined"')[
            ["source", "lift", "conditional", "conditional_lo", "conditional_hi", "marginal"]
        ].round(4)
    )


if __name__ == "__main__":
    run()
