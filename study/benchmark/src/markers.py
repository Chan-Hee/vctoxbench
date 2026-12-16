"""Explanatory marker responses. Selection of these programmes followed the primary comparisons.
All fold-specific structural scores come from the locked, nested structural branch.
"""

from pathlib import Path
import argparse
import multiprocessing as mp
import numpy as np
import pandas as pd
from base import W, A, C, ids, pos, cells, eps, f, cohort_mask, Split
from estimate import read, resample, bootstrap_scores, interval
from combine import Stacker, logit
from sklearn.metrics import roc_auc_score

programmes = {
    "AhR": ["CYP1A1", "CYP1B1", "AHRR", "TIPARP"],
    "ER": ["GREB1", "PGR", "TFF1"],
    "NRF2": ["GCLC", "GCLM", "HMOX1", "NQO1", "SRXN1", "TXNRD1"],
    "ISR": ["DDIT3", "ASNS", "CHAC1", "PCK2"],
    "p53": ["CDKN1A", "DDB2", "GADD45A", "MDM2"],
}
example = {
    "LDH": "Magnitude",
    "Ames": "p53",
    "ARE": "NRF2",
    "MMP": "ISR",
    "AhR": "AhR",
    "ERa": "ER",
}
markers = sum(programmes.values(), [])
names = list(programmes) + ["Magnitude"]
levels = [4, 6, 8]
loc = W / "validation"


def prepare():
    raw = []
    lm = pd.read_table(A / "rna/landmark_map.tsv").query("both_observed")
    genes = pd.read_table(A / "rna/common_genes.tsv")
    assert genes.symbol.is_unique and len(set(markers)) == len(markers) == 21
    assert set(markers) <= set(genes.symbol)
    membership = pd.DataFrame(
        [
            dict(programme=p, gene=k, landmark=int(k in set(lm.gene_symbol)))
            for p, g in programmes.items()
            for k in g
        ]
    )
    membership.to_csv(loc / "marker_genes.tsv", sep="\t", index=False)
    for c in cells:
        with np.load(W / "profiles/whole" / f"{c}.npz") as z, np.load(C / f"{c}.npz") as s:
            assert np.array_equal(z["genes"], genes.symbol) and np.array_equal(z["ids"], s["ids"])
            peaks = z["delta"]
            keys = z["ids"]
            dose = s["dose_uM"]
        where = pd.Index(genes.symbol).get_indexer(markers)
        keep = ~genes.symbol.isin(markers)
        assert keep.sum() == 18896
        mag = np.abs(peaks[:, :, keep]).mean(2, dtype="f8")
        for j, k in enumerate(levels):
            q = pd.DataFrame(peaks[:, j, where], columns=markers)
            q.insert(0, "dose_uM", dose[:, j])
            q.insert(0, "level", k)
            q.insert(0, "context", c)
            q.insert(0, "parent_key", keys)
            q["abs_other"] = mag[:, j]
            raw.append(q)
    pd.concat(raw, ignore_index=True).to_csv(
        loc / "marker_measurements.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


def panel(c):
    x = pd.read_table(loc / "marker_measurements.tsv.gz", float_precision="round_trip")
    x = x[x.context == c].sort_values(["parent_key", "level"])
    mask = cohort_mask(c)
    assert np.array_equal(x.parent_key, np.repeat(ids[mask], 3))
    assert np.array_equal(x.level, np.tile(levels, mask.sum()))
    result = {}
    for prog in names:
        vals = x[programmes[prog]].mean(axis=1).values if prog in programmes else x.abs_other.values
        a = np.full((len(ids), 3), np.nan)
        a[mask] = vals.reshape(-1, 3)
        result[prog] = a
    return result


def boot_groups(z, pp):
    g = pd.factorize(pp, sort=True)[0]
    w = resample(g)
    valid = (w[:, z == 1].sum(1) > 0) & (w[:, z == 0].sum(1) > 0)
    return w[valid], g.max() + 1


def contrasts(vals, y, w):
    wr = w * y[None, :]
    wl = w * (1 - y)[None, :]
    active = vals[y == 1].mean(0)
    inactive = vals[y == 0].mean(0)
    assert np.isfinite(vals).all()
    boot = wr @ vals / wr.sum(1)[:, None] - wl @ vals / wl.sum(1)[:, None]
    return active, inactive, boot


def pred(c, e, stage, features):
    """Refit only the original final score combination, keeping the training OOF score for Q."""
    data, _ = read("both", e, stage)
    scores = pd.DataFrame(index=data.index)
    for o in range(1, 6):
        spl = Split("both", e, o)
        st = Stacker(spl, ["chemical"])
        st.choose()
        q = st.pred["Q"][:, None]
        tr = len(spl.tr)
        y = spl.y[spl.tr]

        def fit(*keys):
            x = np.column_stack([q] + [features[k][st.order] for k in keys])
            return logit(x[:tr], y, x[tr:])

        assert np.allclose(fit(), data.loc[spl.test, "Q"], rtol=0, atol=1.0e-11)
        for programme in names:
            scores.loc[spl.test, programme] = fit(programme)
            if programme != "Magnitude":
                scores.loc[spl.test, "Magnitude+" + programme] = fit("Magnitude", programme)
    assert np.isfinite(scores.values).all()
    return scores


def task(item):
    e, stage = item
    data, _ = read("both", e, stage)
    ix = data.index.to_numpy()
    y = data.y.to_numpy(int)
    w, n = boot_groups(y, data.split_group)
    assert len(w) >= 1900
    info = dict(endpoint=e, n=len(data), positive=y.sum(), n_groups=n, valid=len(w))
    out = []
    auc = []
    obs = []
    sensitivity = []
    between = []
    reference = data.Q.values
    qb = bootstrap_scores(y, reference, w)
    qa = roc_auc_score(y, reference)
    paired = {}
    for c in cells:
        vals = panel(c)
        scores = pred(c, e, stage, vals)
        frame = scores.copy()
        frame.insert(0, "parent_key", data.parent_key)
        frame.insert(0, "endpoint", e)
        frame.insert(0, "context", c)
        obs.append(frame)
        b = {"Q": qb}
        a = {"Q": qa}
        for key in scores:
            a[key] = roc_auc_score(y, scores[key])
            b[key] = bootstrap_scores(y, scores[key].values, w)
        for key in scores:
            base = "Magnitude" if "+" in key else "Q"
            lo, hi = interval(b[key] - b[base])
            prog = key.split("+")[-1]
            auc.append(
                dict(
                    context=c,
                    **info,
                    programme=prog,
                    reference=base,
                    example=prog == example[e],
                    ref_auroc=a[base],
                    auroc=a[key],
                    gain=a[key] - a[base],
                    gain_lo=lo,
                    gain_hi=hi,
                )
            )
        for prog in names:
            z = vals[prog][ix]
            allx = np.column_stack([z, z.mean(1)])
            assert np.isfinite(allx).all()
            high, low, draws = contrasts(allx, y, w)
            for i, k in enumerate(levels + [0]):
                lo, hi = interval(draws[:, i])
                out.append(
                    dict(
                        context=c,
                        **info,
                        programme=prog,
                        example=prog == example[e],
                        level=k,
                        active=high[i],
                        inactive=low[i],
                        diff=high[i] - low[i],
                        lo=lo,
                        hi=hi,
                    )
                )
            paired[c, prog] = (high - low, draws, a[prog], b[prog])
        # Response contrasts only. No fitted model or test outcomes are transferred to this stratum.
        mask = cohort_mask(c, e) & ~cohort_mask("both")
        y2 = f.loc[mask, e].values.astype(int)
        if len(y2) and min(y2.sum(), len(y2) - y2.sum()) >= 10:
            w2, n2 = boot_groups(y2, f.loc[mask, "split_group"])
            for prog in names:
                vals2 = vals[prog][mask]
                high, low, draws = contrasts(np.column_stack([vals2, vals2.mean(1)]), y2, w2)
                for i, k in enumerate(levels + [0]):
                    lo, hi = interval(draws[:, i])
                    sensitivity.append(
                        dict(
                            context=c,
                            endpoint=e,
                            n=len(y2),
                            positive=y2.sum(),
                            n_groups=n2,
                            valid=len(w2),
                            programme=prog,
                            example=prog == example[e],
                            level=k,
                            active=high[i],
                            inactive=low[i],
                            diff=high[i] - low[i],
                            lo=lo,
                            hi=hi,
                        )
                    )
    for prog in names:
        h, hb, ha, hba = paired["HepaRG", prog]
        m, mb, ma, mba = paired["MCF7", prog]
        for i, k in enumerate(levels + [0]):
            lo, hi = interval(hb[:, i] - mb[:, i])
            al, ah = interval(hba - mba)
            between.append(
                dict(
                    **info,
                    programme=prog,
                    example=prog == example[e],
                    level=k,
                    diff_h_minus_m=h[i] - m[i],
                    lo=lo,
                    hi=hi,
                    auc_diff_h_minus_m=ha - ma if k == 0 else np.nan,
                    auc_lo=al if k == 0 else np.nan,
                    auc_hi=ah if k == 0 else np.nan,
                )
            )
    return [
        pd.DataFrame(out),
        pd.DataFrame(auc),
        pd.concat(obs),
        pd.DataFrame(sensitivity),
        pd.DataFrame(between),
    ]


def coactivity():
    mask = cohort_mask("both", "ARE") & cohort_mask("both", "MMP")
    tab = f.loc[mask]
    combo = tab.ARE.astype(int) * 2 + tab.MMP.astype(int)
    g = pd.factorize(tab.split_group, sort=True)[0]
    w = resample(g)
    result = []
    for c in cells:
        for k, vals in panel(c).items():
            z = vals[mask]
            for j in range(4):
                sel = combo.values == j
                a = z[sel]
                wj = w[:, sel]
                ok = wj.sum(1) > 0
                avg = wj[ok] @ a / wj[ok].sum(1)[:, None]
                for i, lev in enumerate(levels):
                    lo, hi = interval(avg[:, i])
                    result.append(
                        dict(
                            context=c,
                            programme=k,
                            ARE=j // 2,
                            MMP=j % 2,
                            n=len(a),
                            valid=ok.sum(),
                            level=lev,
                            mean=a[:, i].mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    pd.DataFrame(result).to_csv(W / "stats/marker_coactivity.tsv", sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--stage", default="all")
    ap.add_argument("-j", type=int, default=4)
    a = ap.parse_args()
    if a.prepare:
        prepare()
    with mp.get_context("fork").Pool(a.j) as pool:
        results = pool.map(task, [(e, a.stage) for e in eps])
    for idx, name in enumerate(["contrast", "added", "probabilities", "unshared", "paired"]):
        table = pd.concat([t[idx] for t in results], ignore_index=True)
        table.to_csv(W / "stats" / ("marker_" + name + ".tsv"), sep="\t", index=False)
        print(name, len(table), flush=True)
    coactivity()


if __name__ == "__main__":
    main()
