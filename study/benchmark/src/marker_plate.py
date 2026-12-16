"""Exact plate matching and paired dose differences for the exploratory AhR interpretation."""

from base import *
from estimate import resample, interval
import argparse

loc = W / "validation"
genes = ["CYP1A1", "CYP1B1", "AHRR", "TIPARP"]


def prepare():
    parts = []
    common = pd.read_table(A / "rna/common_genes.tsv").set_index("symbol")
    for c in cells:
        d = pd.read_table(W / "profiles/budget" / f"{c}_sources.tsv")
        d = d[d.parent_key.isin(ids[cohort_mask(c, "AhR")])]
        assert d.groupby("parent_key").size().eq(3).all()
        enrich = common.loc[genes, c + "_index"].values
        b = pd.read_table(MS / "cache_rna" / c / "libraries.tsv").set_index("sample_id")
        fi = pd.read_table(A / f"rna/{c}_files.tsv").set_index("pg_id")
        for group, r in d.groupby("pg_id"):
            path = MS / "cache_rna/_stage" / c / f"v1-{group:02}-{fi.loc[group, 'md5']}.npz"
            with np.load(path) as z:
                ix = z["sample_id"]
                x = z["counts"][enrich].T.astype("f8")
            lab = b.loc[ix]
            vv = lab.qc & lab.vehicle
            sf = lab.size_factor.values
            tr = lab.used & ~lab.vehicle
            assert (sf[vv | tr] > 0).all() and lab.pg_id.eq(group).all()
            mat = pd.DataFrame(
                np.log2(x / np.where(sf > 0, sf, 1)[:, None] + 0.5), index=ix, columns=genes
            )
            base = mat[vv].groupby(lab.loc[vv, "plate_id"]).mean()
            for z in r.itertuples():
                wells = z.sample_ids.split(";")
                plates = z.plate_ids.split(";")
                assert list(lab.loc[wells].plate_id) == plates and len(set(plates)) == 3
                for well, plate in zip(wells, plates):
                    rec = dict(
                        context=c,
                        level=z.dose_level,
                        parent_key=z.parent_key,
                        plate_id=plate,
                        sample_id=well,
                    )
                    for k in genes:
                        rec[k] = mat.loc[well, k]
                        rec[k + "_veh"] = base.loc[plate, k]
                    parts.append(rec)
    pd.DataFrame(parts).to_csv(
        loc / "ahr_plate_wells.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


def paired_summary(q, mask, scope, setting, subset):
    frame = q[mask].reset_index(drop=True)
    target = frame.AhR.to_numpy(int)
    pos0, neg0 = np.where(
        (target[:, None] == 1)
        & (target[None, :] == 0)
        & (frame.plates.values[:, None] == frame.plates.values[None, :])
    )
    if scope == "plate_fold":
        v = frame.outer_fold.values
        same = v[pos0] == v[neg0]
        pos0 = pos0[same]
        neg0 = neg0[same]
    assert len(pos0)
    labels = frame.split_group
    w = resample(pd.factorize(labels, sort=True)[0]).astype("i2")
    n = len(frame)
    info = dict(
        context=setting,
        subset=subset,
        matching=scope,
        n=n,
        positive=target.sum(),
        positive_paired=len(set(pos0)),
        negative_paired=len(set(neg0)),
        plate_sets=frame.iloc[pos0].plates.nunique(),
        pairs=len(pos0),
        groups=labels.nunique(),
    )
    seq = ["programme", "Q", "Qplus", "QS", "QSplus"]
    vals = {}
    for arm in seq:
        a = frame[arm].to_numpy()
        d = a[pos0] - a[neg0]
        vals[arm] = d if arm == "programme" else (d > 0) + 0.5 * (d == 0)
    full = np.column_stack([vals[k] for k in seq])
    ratios = []
    for v in np.array_split(w, 20):
        bw = v[:, pos0] * v[:, neg0]
        ok = bw.sum(axis=1) > 0
        ratios.append(bw[ok] @ full / bw[ok].sum(axis=1)[:, None])
    bt = np.vstack(ratios)
    assert len(bt) > 1900
    out = []
    for j, k in enumerate(seq):
        point = full[:, j].mean()
        lo, hi = interval(bt[:, j])
        gain = gl = gh = np.nan
        if k.endswith("plus"):
            gain = point - full[:, j - 1].mean()
            gl, gh = interval(bt[:, j] - bt[:, j - 1])
        out.append(
            dict(
                **info,
                valid=len(bt),
                arm=k,
                estimate=point,
                lo=lo,
                hi=hi,
                gain=gain,
                gain_lo=gl,
                gain_hi=gh,
            )
        )
    return out


def analyze():
    rows = []
    summ = []
    checks = []
    raw = pd.read_table(loc / "ahr_plate_wells.tsv.gz", float_precision="round_trip")
    ref = pd.read_table(loc / "marker_measurements.tsv.gz", float_precision="round_trip")
    en = pd.read_table(loc / "marker_ensemble.tsv.gz", float_precision="round_trip")
    for c in cells:
        keys = ["parent_key", "level"]
        d = raw[raw.context.eq(c)].copy()
        for k in genes:
            d[k] -= d[k + "_veh"]
        assert d.groupby(keys).plate_id.nunique().eq(3).all()
        comb = d.groupby(keys)[genes].mean()
        base = ref[ref.context.eq(c)].set_index(keys).loc[comb.index, genes]
        diff = (base - comb).abs()
        assert diff.max().max() < 1.0e-5
        for k in genes:
            checks.append(dict(context=c, gene=k, conditions=len(comb), max_abs=diff[k].max()))
        sets = d.groupby("parent_key").plate_id.agg(lambda s: ";".join(sorted(set(s))))
        assert sets.str.split(";").map(len).eq(3).all()
        idx = pos(sets.index)
        q = f.iloc[idx][["parent_key", "split_group", "AhR", "outer_fold"]].copy()
        q["plates"] = sets.to_numpy()
        with np.load(loc / f"ahr_scores_{c}.npz") as z:
            scores = pd.DataFrame(z["scores"], index=z["index"], columns=z["columns"])
        q["Q"] = scores.loc[idx, "Q"]
        q["Qplus"] = scores.loc[idx, "set"]
        ensemble = (
            en[en.context.eq(c) & en.endpoint.eq("AhR")].set_index("parent_key").loc[sets.index]
        )
        assert np.array_equal(q.outer_fold, ensemble.outer)
        q["QS"] = ensemble.QS.to_numpy()
        q["QSplus"] = ensemble.AhR.to_numpy()
        low = comb.xs(4, level=1).loc[sets.index]
        high = comb.xs(8, level=1).loc[sets.index]
        q["programme"] = high.mean(1).to_numpy()
        for ind, gene in enumerate(genes + ["programme"]):
            h = high[gene] if gene in genes else high.mean(1)
            l = low[gene] if gene in genes else low.mean(1)
            for label, mask in [
                ("both", cohort_mask("both")[idx]),
                ("single", ~cohort_mask("both")[idx]),
            ]:
                if ind == 0:
                    for rule in ["plate", "plate_fold"]:
                        rows.extend(paired_summary(q, mask, rule, c, label))
                for y in [0, 1]:
                    jj = np.flatnonzero(mask & q.AhR.eq(y).to_numpy())
                    w = resample(pd.factorize(q.iloc[jj].split_group, sort=True)[0])
                    a = h.to_numpy()[jj]
                    b = l.to_numpy()[jj]
                    delta = (w @ (a - b)) / w.sum(1)
                    lo, hi = interval(delta)
                    summ.append(
                        dict(
                            context=c,
                            subset=label,
                            gene=gene,
                            active=y,
                            n=len(jj),
                            mean_low=b.mean(),
                            mean_high=a.mean(),
                            median_high=np.median(a),
                            delta=(a - b).mean(),
                            lo=lo,
                            hi=hi,
                            high_above_low=int((a > b).sum()),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(W / "stats/ahr_within_plates.tsv", sep="\t", index=False)
    pd.DataFrame(summ).to_csv(W / "stats/ahr_dose_pairs.tsv", sep="\t", index=False)
    pd.DataFrame(checks).to_csv(loc / "ahr_plate_checks.tsv", sep="\t", index=False)
    print(
        df[df.arm.isin(["Qplus", "QSplus"])][
            ["context", "subset", "matching", "pairs", "arm", "gain", "gain_lo", "gain_hi"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    if p.parse_args().prepare:
        prepare()
    analyze()
