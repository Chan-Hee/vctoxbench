"""Independent reconstruction of the exploratory ten-rate comparison.

Only requires the offline analysis environment from the benchmark's README.
"""

import argparse
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from fit import RATES

HERE = Path(__file__).resolve().parent
NAMES = ("unchanged", "original", "six", "ten")
KEY = ["model", "outer", "partition", "rate_index", "validation", "seed"]


def read(path):
    return pd.read_table(path, float_precision="round_trip")


def records(folder):
    table = read(folder / "validation/training_response.tsv.gz")
    with np.load(folder / "validation/curves/response.npz") as arrays:
        return table, arrays["offset"], arrays["validation"]


def validate(root, folder):
    import verify_training as vt

    vt.ROOT = folder
    settings = json.loads((root / "src/protocol.json").read_text())["fit"]
    audit = vt.inspect("response", settings)
    assert audit["validation_fits"] == 4200 and audit["refits"] == 165
    six = root / "sensitivity"
    previous, idx, values = records(six)
    current, starts, losses = records(folder)
    previous = (
        previous[(previous.model == "LoRA") & (previous.validation > 0)]
        .reset_index()
        .set_index(KEY, verify_integrity=True)
    )
    assert list(current.model.unique()) == ["LoRA"]
    train = current[current.validation.gt(0)].reset_index().set_index(KEY, verify_integrity=True)
    reference = train.loc[previous.index]
    cols = ["lr", "n", "n_val", "status", "epochs_completed", "best_epoch", "loss", "restored"]
    assert len(reference) == 2520 and (reference[cols].values == previous[cols].values).all()
    common = 0
    for i, j in zip(previous["index"], reference["index"]):
        np.testing.assert_array_equal(
            values[idx[i] : idx[i + 1]], losses[starts[j] : starts[j + 1]]
        )
        common += idx[i + 1] - idx[i]
    audit.update(
        reused_validation_fits=len(reference),
        new_validation_fits=len(train) - len(reference),
        new_losses=len(losses) - common,
    )
    assert audit["new_validation_fits"] == 1680
    training = read(HERE / "training_only.tsv").set_index(["outer", "rate"], verify_integrity=True)
    assert len(training) == 50
    summary = []
    for (o, part), g in current.groupby(["outer", "partition"]):
        cv = g[g.validation > 0]
        s = cv.groupby("lr", sort=True)
        mean = s.loss.mean()
        assert mean.index.tolist() == RATES
        assert (s.size() == 3 * (5 - len(part))).all()
        if part == "x":
            for lr, loss in mean.items():
                a = training.loc[(o, lr)]
                assert a.validation_fits == 12 and abs(a.loss - loss) < 1e-14
                v = cv[cv.lr == lr]
                assert float(v.best_epoch.median()) == a.median_selected_epoch
                assert (
                    v.best_epoch == 0
                ).sum() == a.zero_epochs and v.epochs_completed.max() == a.longest_training
        fit = g[g.validation == 0].set_index("seed")
        best = mean.idxmin()
        earlier = mean.iloc[:6].idxmin()
        assert len(fit) == 3 and fit.lr.eq(best).all()
        summary.append(
            dict(
                outer=o,
                partition=part,
                rate_six=earlier,
                rate_ten=best,
                loss_six=mean[earlier],
                loss_ten=mean[best],
                relative_change_pct=100 * (mean[best] / mean[earlier] - 1),
                picked_upper_limit=int(best == RATES[-1]),
                **{f"refit_{k}": int(fit.loc[k, "epochs_completed"]) for k in [101, 202, 303]},
            )
        )
    d = pd.DataFrame(summary)
    assert len(d) == 55 and (d.loss_ten <= d.loss_six).all()
    print(
        "Recovered the 2,520 shared validation histories, 50 diagnostic means and all 165 refit durations."
    )
    return d, pd.DataFrame([audit])


def fidelity(root, folder):
    out = []
    for cell, n in (("HepaRG", 1159), ("MCF7", 1621)):
        values = {}
        folds = None
        paths = [root / "fidelity/per_parent" / f"{cell}_{k}.tsv" for k in ("CG", "LoRA")]
        paths.extend([x / "profile_agreement.tsv.gz" for x in (root / "sensitivity", folder)])
        for arm, f in zip(NAMES, paths):
            d = read(f)
            if "level" in d:
                d = d[d.level.eq("integrated")].rename(columns={"fold": "outer"})
            else:
                d = d[(d.cell == cell) & (d.branch == "LoRA")]
            d = d.set_index("parent_key", verify_integrity=True).sort_index()
            assert len(d) == n and np.isfinite(d.rho).all()
            if folds is None:
                folds = d.outer
            assert d.outer.equals(folds)
            values[arm] = d.rho.mean()
        out.append(dict(cell=cell, series=n, **values))
    return pd.DataFrame(out)


def delta(block):
    d = {k: vals[0] for k, vals in zip(NAMES, block)}
    for name, ref in zip(NAMES[:-1], block[:-1]):
        diff = block[-1] - ref
        key = "ten_minus_" + name
        d[key] = diff[0]
        d[key + "_lo"], d[key + "_hi"] = np.quantile(diff[1:], [0.025, 0.975])
    return d


def assess(root, folder, control):
    from paired import _weighted_auc
    from summary import read_original, DRAWS, CELLS

    assert DRAWS == 5000
    tasks = json.loads((root / "src/protocol.json").read_text())["primary"]
    master = read(root / "study/analysis/panel/compounds.tsv")
    ref = read(root / "sensitivity/results/assays.tsv")
    ref = ref[ref.branch.eq("LoRA")].set_index(["cell", "endpoint"])
    scores = []
    for src in [root / "sensitivity", folder]:
        df = read(src / "test_probabilities.tsv.gz")
        assert len(df) == 11097 and df.parent_key.nunique() == 1839 and df.LoRA.between(0, 1).all()
        scores.append(
            df.set_index(["cell", "endpoint", "parent_key"], verify_integrity=True).sort_index()
        )
    assert scores[0].index.equals(scores[1].index)
    universe = master[master.parent_key.isin(scores[0].index.get_level_values("parent_key"))]
    groups = pd.Index(np.sort(universe.split_group.unique()))
    assert len(groups) == 1068
    rng = np.random.default_rng(20261218)
    w = np.ones((DRAWS + 1, len(groups)), dtype=np.int16)
    for j in range(1, len(w)):
        w[j] = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
    tests = []
    vectors = []
    for cell in CELLS:
        for ep in tasks:
            original, meta = read_original(root, cell, ep, master)
            inputs = [original.CG.to_numpy(), original.LoRA.to_numpy()]
            for d in scores:
                one = d.loc[(cell, ep)].loc[meta.index]
                assert one.outer.equals(meta.outer_fold)
                inputs.append(one.LoRA.to_numpy())
            ids = groups.get_indexer(meta.split_group)
            assert min(ids) >= 0
            weights = w[:, ids]
            y = meta[ep].to_numpy(int)
            assert all((weights[:, y == label].sum(axis=1) > 0).all() for label in [0, 1])
            block = []
            for prediction in inputs:
                fun = _weighted_auc(y, prediction)
                auroc = np.concatenate([fun(x) for x in np.array_split(weights, 40)])
                assert (
                    np.isfinite(auroc).all()
                    and abs(auroc[0] - roc_auc_score(y, prediction)) < 1e-13
                )
                block.append(auroc)
            for got, key in zip(block, ("unchanged", "original", "wider")):
                assert abs(got[0] - ref.loc[(cell, ep), key]) < 2e-11
            if control:
                np.testing.assert_array_equal(block[2], block[3])
            vectors.append(np.array(block))
            tests.append(
                dict(
                    cell=cell,
                    endpoint=ep,
                    n=len(y),
                    positive=int(y.sum()),
                    draws=DRAWS,
                    **delta(block),
                )
            )
    assert sum(z["n"] for z in tests) == 11097
    vec = np.stack(vectors)
    averages = []
    for cell, arr in [("both", vec), ("HepaRG", vec[:6]), ("MCF7", vec[6:])]:
        averages.append(dict(cell=cell, tasks=len(arr), draws=DRAWS, **delta(arr.mean(axis=0))))
    print(
        "Reconstructed the three reference conditions, twelve contrasts and 5,000 paired group draws."
    )
    return pd.DataFrame(tests), pd.DataFrame(averages)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parents[1])
    p.add_argument("--inputs", type=Path, default=HERE)
    p.add_argument("--out", type=Path)
    p.add_argument("--six-rate-control", action="store_true")
    a = p.parse_args()
    root, folder = a.root.resolve(), a.inputs.resolve()
    for k in (root, root / "study/analysis", root / "sensitivity"):
        sys.path.insert(0, str(k))
    frames = {}
    if not a.six_rate_control:
        frames["selection"], frames["audit"] = validate(root, folder)
    frames["profile"] = fidelity(root, folder)
    frames["assays"], frames["averages"] = assess(root, folder, a.six_rate_control)
    if a.six_rate_control:
        assert a.out is None and frames["profile"].six.equals(frames["profile"].ten)
        print("Six-rate positive control matched.")
        return
    if a.out is not None:
        a.out.mkdir(exist_ok=False, parents=True)
        for name, d in frames.items():
            d.to_csv(a.out / f"{name}.tsv", index=False, sep="\t")
    else:
        for name, d in frames.items():
            prev = read(HERE / "results" / f"{name}.tsv")
            pd.testing.assert_frame_equal(d, prev, check_exact=False, atol=2e-11, rtol=0)
        print("All five tables of the ten-rate sensitivity agree.")
    print(frames["averages"].to_string(index=False))


if __name__ == "__main__":
    main()
