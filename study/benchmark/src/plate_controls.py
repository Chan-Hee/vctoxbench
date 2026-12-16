"""How much of the advantage of measured RNA can survive loss of chemical identity on the same plates?
Shuffle complete series in the ASSESSMENT fold, never mixing data across a training boundary.
"""

from estimate import *
from combine import Stacker
from matrices import short
from scipy.stats import rankdata
from scipy.special import expit
from readout import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from functools import lru_cache


@lru_cache(maxsize=2)
def matched(c):
    req = pd.read_table(C / f"matched_{c}.tsv")
    info = pd.read_table(MS / "cache_rna" / c / "profiles.tsv")
    full = req.merge(
        info,
        on=["parent_key", "epa_sample_id", "cell", "exposure_h", "dose_level", "dose_uM"],
        how="left",
        validate="one_to_one",
    )
    assert len(full) == len(req) and not full.pg_id.isna().any()
    full["plates"] = full.plate_ids.str.split(";").apply(lambda s: ";".join(sorted(s)))
    v = full.groupby("parent_key").agg(
        stock=("epa_sample_id", "nunique"),
        number=("plates", "nunique"),
        plates=("plates", "first"),
        n=("n_replicates", "min"),
        levels=("dose_level", "nunique"),
    )
    assert v.levels.eq(3).all()
    v = v[(v.stock == 1) & (v.number == 1) & (v.n == 3)]
    return v


def shuf(g, rng, reps):
    valid = np.asarray(g)
    result = np.empty((reps, len(g)), int)
    for label in np.unique(valid):
        ix = np.flatnonzero(valid == label)
        assert len(ix) >= 2
        # Shift each independent random order by one to guarantee loss of self-matches.
        order = np.argsort(rng.random((reps, len(ix))), axis=1)
        v = np.argsort(order, axis=1)
        result[:, ix] = ix[np.take_along_axis(np.roll(order, 1, axis=1), v, axis=1)]
    assert np.all(valid[result] == valid[None, :]) and np.all(result != np.arange(len(g))[None, :])
    assert np.all(np.sort(result, axis=1) == np.arange(len(g))[None, :])
    return result


def auc(y, p):
    u = rankdata(p, method="average", axis=1)[:, y == 1]
    n = len(y)
    k = int(sum(y))
    assert n > k > 0
    return (u.sum(1) - k * (k + 1) / 2) / (k * (n - k))


def apply(c, e, reps=1000):
    pop = matched(c)
    h = short[c]
    m = h + "M"
    tab, cols = read(c, e, "core")
    meta = []
    preds = []
    for i in range(1, 6):
        s = Split(c, e, i)
        t = Stacker(s, ["chemical", "core"])
        t.choose()
        t.add("Q")
        t.add("Q", m)
        assert np.allclose(t.scores["Q+" + m], tab.loc[s.test, "Q+" + m], atol=1e-12, rtol=0)
        assert np.allclose(t.scores["Q"], tab.loc[s.test, "Q"], atol=1e-12, rtol=0)
        order = t.order
        x = np.stack([t.pred["Q"], t.pred[m]], axis=1)
        z = StandardScaler().fit(x[: len(s.tr)])
        # Match the exact fit, including the memory layout of the two input columns.
        scaled = z.transform(x)
        model = LogisticRegression(**cfg["fixed_readout"]).fit(scaled[: len(s.tr)], s.y[s.tr])
        ii = s.test
        qc = pop.reindex(ids[ii])
        use = qc.plates.notna() & qc.plates.duplicated(keep=False)
        loc = ii[use]
        v = scaled[len(s.tr) :][use]
        assert np.allclose(model.predict_proba(v)[:, 1], tab.loc[loc, "Q+" + m], rtol=0, atol=1e-10)
        rng = np.random.default_rng(1240 + i)
        blocks = pd.factorize(qc.plates[use], sort=True)[0]
        a = shuf(blocks, rng, reps)
        b = shuf(np.zeros(len(v), int), rng, reps)
        contribution = v[:, 0] * model.coef_[0, 0] + model.intercept_[0]
        joint = v[:, 1] * model.coef_[0, 1]
        assert np.allclose(expit(contribution + joint), tab.loc[loc, "Q+" + m], rtol=0, atol=1e-10)
        preds.append(
            np.concatenate([expit(contribution + joint[a]), expit(contribution + joint[b])], axis=0)
        )
        rows = tab.loc[loc, ["parent_key", "outer_fold", "y", "Q", "Q+" + m]].copy()
        rows["plate_triplet"] = qc.plates[use].to_numpy()
        meta.append(rows)
    d = pd.concat(meta)
    v = np.concatenate(preds, axis=1)
    assert d.parent_key.is_unique
    y = d.y.values
    baseline = roc_auc_score(y, d["Q"])
    obs = roc_auc_score(y, d["Q+" + m])
    null = auc(y, v)
    assert all(abs(roc_auc_score(y, v[i]) - null[i]) < 1e-12 for i in [0, reps, 2 * reps - 1])
    details = []
    for key, bits in [("same_plate", null[:reps]), ("different_or_same_plate", null[reps:])]:
        rr = dict(
            cell=c,
            endpoint=e,
            control=key,
            n=len(d),
            positive=y.sum(),
            plates=d.plate_triplet.nunique(),
            sets=d.groupby(["outer_fold", "plate_triplet"]).ngroups,
            structural=baseline,
            measured=obs,
            observed_gain=obs - baseline,
            median=np.median(bits),
            median_gain=np.median(bits) - baseline,
            lower=np.quantile(bits, 0.025) - baseline,
            upper=np.quantile(bits, 0.975) - baseline,
            n_replicates=reps,
        )
        details.append(rr)
    save_npz(
        ST / "scramble" / f"{c}_{e}.npz",
        ids=d.parent_key.to_numpy(str),
        fold=d.outer_fold.values,
        auc=null,
    )
    return details


if __name__ == "__main__":
    allx = []
    for c in cells:
        for e in eps:
            v = apply(c, e)
            allx.extend(v)
            u = v[0]
            print(
                c,
                e,
                u["n"],
                round(u["observed_gain"], 3),
                round(u["median_gain"], 3),
                round(v[1]["median_gain"], 3),
                flush=True,
            )
    pd.DataFrame(allx).to_csv(ST / "scramble.tsv", sep="\t", index=False)
