"""Parent-weighted summaries with immutable connected-group resampling.
Confidence limits condition on the training fits. In whole-cohort comparisons, query and candidate weights are paired."""

from fidelity import *
from estimate import resample
from scipy.stats import rankdata
from functools import lru_cache
import glob

S = W / "stats"
cols = ["rho", "id", "foil", "specific", "top50", "mae", "mse"]


@lru_cache(maxsize=6)
def wgt(b):
    ii = np.frombuffer(b, dtype="i8")
    g = pd.factorize(f.split_group.values[ii], sort=True)[0]
    w = resample(g).astype("f8")
    return w / w.sum(axis=1, keepdims=True)


def weights(ii):
    return wgt(np.asarray(ii, dtype="i8").tobytes())


def read_tables():
    tabs = list(sorted((OUT / "per_parent").glob("*.tsv")))
    z = pd.concat([pd.read_table(p) for p in tabs], ignore_index=True)
    z["ix"] = pos(z.parent_key)
    z = z.sort_values(["cell", "level", "model", "ix"]).reset_index(drop=True)
    assert not z.duplicated(["cell", "level", "model", "ix"]).any()
    return z


def agg(x, choose=cols):
    ii = x.ix.to_numpy()
    assert np.array_equal(ii, np.unique(ii))
    w = weights(ii)
    a = x[choose].to_numpy("f8")
    info = {"n": len(ii), "n_groups": len(np.unique(groups[ii]))}
    valid = np.isfinite(a)
    if valid.all():
        means = w @ a
    else:
        den = w @ valid.astype(float)
        means = np.divide(w @ np.nan_to_num(a), den, out=np.full_like(den, np.nan), where=den > 0)
    for j, k in enumerate(choose):
        vec = a[:, j][valid[:, j]]
        if len(vec):
            info[k] = vec.mean()
            info[k + "_lo"], info[k + "_hi"] = np.nanquantile(means[:, j], [0.025, 0.975])
            info[k + "_q1"], info[k + "_median"], info[k + "_q3"] = np.quantile(
                vec, [0.25, 0.5, 0.75]
            )
        info[k + "_n"] = len(vec)
    return info


def revise(info, cell, models, level, ix):
    arr = []
    for model in models:
        with np.load(pairfile(cell, model)) as z:
            assert np.array_equal(z["keys_" + level], ids[ix])
            arr.append(z[level])
    scores = arr[0] if len(arr) == 1 else arr[0] - arr[1]
    for j, c in enumerate(["id", "foil", "specific"]):
        if c not in info:
            continue
        assert abs(info[c] - scores[0, j]) < 1e-10
        info[c + "_lo"], info[c + "_hi"] = np.nanquantile(scores[1:, j], [0.025, 0.975])
    return info


def report(z):
    rows = []
    for (cell, level, tag), group in z.groupby(["cell", "level", "model"], sort=True):
        rows.append(
            dict(
                cell=cell,
                level=level,
                model=tag,
                **revise(agg(group), cell, [tag], level, group.ix.to_numpy()),
            )
        )
    t = pd.DataFrame(rows)
    t.to_csv(S / "fidelity.tsv", sep="\t", index=False)
    print("RNA summaries", len(t), flush=True)
    return t


def pairs(z):
    rows = []
    for cell in cells:
        a = z[(z.cell == cell) & z.level.eq("integrated")]
        models = {name: sub.set_index("ix") for name, sub in a.groupby("model")}
        for name in models:
            compare = []
            if name in ["RPR", "RLDM", "RDIC"]:
                compare = [name[1:], name + "Perm", "sMean", "sRidge"]
            elif name.startswith("Tune"):
                compare = [name[4:], "R" + name[4:], "sMean", "sRidge"]
            elif name in ("DCE", "sL"):
                compare = ["sMean", "sRidge"] + (["DCE"] if name == "sL" else [])
            elif name == "sLPM":
                compare = ["LPM", "sRidge", "sMean"]
            elif name == "LoRA":
                compare = ["CG", "sMean"]
            elif name in ["CG", "ExPO", "CPA", "LPM", "PR", "LDM", "DIC"]:
                compare = ["sRidge", "sMean"]
            elif name in ["PR16", "PR64", "PR128", "PRc8", "PRc64", "PR4", "PRb", "PRr"]:
                compare = ["PR"]
            elif name in ["LDM16", "LDM64", "LDM128", "LDMc8", "LDMc64", "LDM4", "LDMb", "LDMr"]:
                compare = ["LDM"]
            elif name == "DICn":
                compare = ["DIC"]
            elif name.startswith("Center"):
                compare = [name[6:]]
            for base in compare:
                if base not in models:
                    continue
                u = models[name]
                v = models[base]
                assert u.index.equals(v.index)
                for ep in (
                    ["all"] + eps
                    if base in ["PR", "LDM", "DIC", "CG"]
                    and name in ("RPR", "RLDM", "RDIC", "LoRA", "TunePR", "TuneLDM", "TuneDIC")
                    else ["all"]
                ):
                    ii = u.index.to_numpy()
                    if ep != "all":
                        ii = ii[f.iloc[ii][ep].notna().to_numpy()]
                    d = (u.loc[ii, cols] - v.loc[ii, cols]).reset_index()
                    info = agg(d, ["rho", "id", "specific", "top50", "mae"])
                    if ep == "all":
                        revise(info, cell, [name, base], "integrated", ii)
                    rows.append(
                        dict(
                            cell=cell,
                            first=name,
                            second=base,
                            endpoint=ep,
                            rho_first=u.loc[ii, "rho"].mean(),
                            rho_second=v.loc[ii, "rho"].mean(),
                            **info,
                        )
                    )
    tab = pd.DataFrame(rows)
    tab.to_csv(S / "fidelity_contrasts.tsv", sep="\t", index=False)
    print("paired RNA changes", len(tab))


def robust(z):
    # Condition on experimental repeatability, without using any assay labels. Display as descriptive sensitivity.
    report = []
    for (cell, level), a in z[~z.level.eq("exact10")].groupby(["cell", "level"]):
        rep = a[a.model == "Plate"].set_index("ix").rho
        ix = q = rep[rep >= 0.20].index
        for tag, b in a.groupby("model"):
            if tag not in [
                "Mean",
                "Ridge",
                "kNN",
                "sMean",
                "PR",
                "LDM",
                "DIC",
                "RPR",
                "RLDM",
                "RDIC",
                "ExPO",
                "CPA",
                "LPM",
                "sLPM",
                "CG",
                "LoRA",
                "DCE",
                "sL",
            ]:
                continue
            bb = b[b.ix.isin(ix)]
            if len(bb) > 0:
                report.append(
                    dict(
                        cell=cell,
                        level=level,
                        model=tag,
                        n_assessed=len(rep),
                        **agg(bb, ["rho", "id", "specific", "top50"]),
                    )
                )
    pd.DataFrame(report).to_csv(S / "fidelity_repeatable.tsv", sep="\t", index=False)


def main():
    df = read_tables()
    report(df)
    pairs(df)
    robust(df)


if __name__ == "__main__":
    main()
