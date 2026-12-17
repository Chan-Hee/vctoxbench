"""Cross-check pooled effects, rank reversals and the calibration after adding imaging.
This verification reads but never changes the distributed tables.
"""

from pathlib import Path
import argparse, re
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--results", type=Path, default=root / "additional/results")
args = p.parse_args()


def read(n):
    return pd.read_table(args.results / n, float_precision="round_trip")


def eq(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


def show_task_means():
    rows = pd.concat([read("by_task.tsv"), read("dose_by_task.tsv")], ignore_index=True)
    files = {
        "main": "scores12",
        "plate": "plate_by_concentration",
        "imaging": "imaging_scores",
        "dose": "dose_models",
        "assays": "scores28",
    }
    seen = 0
    for g, df in rows.groupby("analysis"):
        d = read(files[g] + ".tsv.gz")
        assert d.groupby("split_group").outer_fold.nunique().max() == 1
        assert not d.duplicated(["context", "endpoint", "parent_key"]).any()
        for (c, e), part in df.groupby(["context", "endpoint"]):
            temp = d[(d.context == c) & (d.endpoint == e)]
            y = temp.y.to_numpy() == 1
            n = int(y.sum())
            assert part.n.eq(len(temp)).all() and part.active.eq(n).all()
            # Mann–Whitney U with midranks, independent of the original sorter.
            scores = {}
            for col in set(part.reference) | set(part.augmented):
                scores[col] = (rankdata(temp[col])[y].sum() - n * (n + 1) / 2) / (
                    n * (len(y) - n)
                )
            base = part.reference.map(scores)
            new = part.augmented.map(scores)
            eq(base, part.base_auc)
            eq(new, part.combined_auc)
            eq(new - base, part.delta)
            seen += len(part)
    print("Agreement of task-level changes with independent rank sums:", seen)


def refit():
    scores = read("imaging_scores.tsv.gz")
    raw = read("imaging_calibration.tsv.gz")
    assert len(raw) == 32480 and len(scores) == 6496
    assert not raw.duplicated(["parent_key", "endpoint", "outer_fold"]).any()
    joined = raw.merge(
        scores[["parent_key", "endpoint", "y", "split_group", "outer_fold"]].rename(
            columns={"outer_fold": "test_fold"}
        ),
        on=["parent_key", "endpoint"],
        how="left",
        validate="many_to_one",
    )
    assert joined.y.notna().all()
    assert np.array_equal(joined.block == 0, joined.test_fold == joined.outer_fold)
    n = 0
    maxerr = 0
    # Recover cell counts, membrane permeability and caspase measures at three concentrations.
    features = read("imaging_features.tsv.gz").sort_values(["parent_key", "dose_level"])
    assert (
        features.groupby("parent_key").dose_level.apply(lambda x: tuple(x) == (4, 6, 8)).all()
    )
    signals = ["mean_norm_cell_count", "mean_perc_resp_pi", "mean_perc_resp_casp"]
    H = pd.DataFrame(
        features[signals].to_numpy().reshape(-1, 9), index=features.parent_key.unique()
    )
    max_image_error = 0
    for (ep, fold), d in joined.groupby(["endpoint", "outer_fold"]):
        assert sorted(d.block.unique()) == [0, 1, 2, 3, 4]
        assert d.groupby("split_group").block.nunique().max() == 1
        train = d[d.block != 0]
        test = d[d.block == 0]
        for block in range(5):
            training = train[train.block != block]
            evaluating = d[d.block == block]
            assert set(training.split_group).isdisjoint(evaluating.split_group)
            tf = StandardScaler()
            lr = LogisticRegression(max_iter=3000).fit(
                tf.fit_transform(H.loc[training.parent_key]), training.y
            )
            pred = lr.predict_proba(tf.transform(H.loc[evaluating.parent_key]))[:, 1]
            max_image_error = max(
                max_image_error, float(np.max(np.abs(pred - evaluating.Image.to_numpy())))
            )
        check = (
            scores[(scores.endpoint == ep) & (scores.outer_fold == fold)]
            .set_index("parent_key")
            .loc[test.parent_key]
        )
        for model in [k for k in check if k == "QS" or k.startswith("QS+")]:
            cols = ["LR", "KNN", "SVM", "RF", "DMP"] + model.split("+")[1:]
            t = StandardScaler()
            a = t.fit_transform(train[cols].to_numpy())
            b = t.transform(test[cols].to_numpy())
            model_fit = LogisticRegression(max_iter=3000, solver="lbfgs", C=1.0).fit(a, train.y)
            err = float(abs(model_fit.predict_proba(b)[:, 1] - check[model].to_numpy()).max())
            maxerr = max(maxerr, err)
            n += 1
    assert max_image_error < 1e-8, max_image_error
    print(
        "Imaging readouts from the nine input features: 150, largest absolute discrepancy",
        format(max_image_error, ".4g"),
    )
    assert n == 300 and maxerr < 1.0e-8, (n, maxerr)
    print(
        "Imaging calibration refits:", n, "largest absolute discrepancy", format(maxerr, ".4g")
    )


def compare_pairs():
    pairs = pd.read_table(
        root / "figures/Fig4/a_adjacent.tsv", float_precision="round_trip"
    ).rename(columns={"fold": "outer_fold"})
    task = ["context", "endpoint"]
    keys = task + ["outer_fold"]
    assert len(pairs) == 1306
    for g, fn in [("imaging", "imaging_scores"), ("dose", "dose_models")]:
        test = read(fn + ".tsv.gz")
        source = pairs[pairs.context.isin(test.context.unique())].copy()
        out = read("pair_contrasts.tsv")
        out = out.query("analysis == @g").copy()
        assert len(source) == out.pairs.iloc[0]

        # Join on the original membership, without reconstructing pairs from the new model scores.
        def side(t):
            z = source[keys + [t]].merge(
                test.rename(columns={"parent_key": t}),
                how="left",
                on=keys + [t],
                validate="one_to_one",
            )
            assert z.y.eq(int(t == "active")).all()
            return z

        a, b = side("active"), side("inactive")
        eq(a.QS - b.QS, source.delta_structure)
        levels, codes = np.unique(test.split_group, return_inverse=True)
        rng = np.random.default_rng(20261218)
        mult = np.empty((5000, len(levels)), dtype=np.int32)
        for j in range(len(mult)):
            mult[j] = np.bincount(rng.choice(len(levels), len(levels)), minlength=len(levels))
        group_index = {k: v for k, v in zip(test.parent_key, codes)}
        keep1 = a.active.map(group_index).to_numpy()
        keep2 = b.inactive.map(group_index).to_numpy()
        cols = list(out[out.reference == "accuracy"].arm)
        win = (a[cols] > b[cols]).astype(float) + 0.5 * (a[cols] == b[cols]).astype(float)
        result = []
        for ix in a.groupby(task).indices.values():
            wt = mult[:, keep1[ix]] * mult[:, keep2[ix]]
            reverse = win.iloc[ix].to_numpy()
            base = np.mean(reverse, axis=0)
            assert np.min(wt.sum(axis=1)) > 0
            result.append(np.vstack([base, wt.dot(reverse) / wt.sum(axis=1)[:, None]]))
        values = pd.DataFrame(np.mean(result, axis=0), columns=cols)
        for r in out.itertuples():
            vals = (
                values[r.arm]
                if r.reference == "accuracy"
                else values[r.arm] - values[r.reference]
            )
            eq(
                [r.estimate, r.lower, r.upper],
                [vals.iloc[0], *np.percentile(vals.iloc[1:], [2.5, 97.5])],
            )
        print("Pairs checked:", g, len(source), "comparisons", len(out), "draws", len(mult))


def verify_display():
    table = pd.read_table(root / "tables/S7.tsv", dtype=str)
    source = read("support.tsv")
    assert len(table) == len(source) == 12
    assert list(table.Comparison) == list(source.condition)
    for i in range(len(table)):
        s = " ".join(table.iloc[i].values[2:]).replace("−", "-")
        nums = re.findall(r"<?-?\d+\.\d+", s)
        assert len(nums) == 9
        for cell, unrounded in zip(nums, source.iloc[i, 2:]):
            if cell[0] == "<":
                assert 0 < unrounded < float(cell[1:])
            else:
                assert cell == format(unrounded, ".4f"), (cell, unrounded)
    print("All 108 values and limits match Table S7.")


if __name__ == "__main__":
    show_task_means()
    refit()
    compare_pairs()
    verify_display()
