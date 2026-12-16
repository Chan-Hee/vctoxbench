"""Reconstruct the learning-rate sensitivity from archived training traces and scores.

Usage from the benchmark directory: python sensitivity/summary.py
Requires the analysis environment. No model weights or compute accelerator.
"""

from __future__ import annotations
import argparse, json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BRANCH = {
    "TunePR": ("PRnet", "PR"),
    "TuneLDM": ("LDM", "LDM"),
    "TuneDIC": ("DeepICER", "DIC"),
    "LoRA": ("CellGemma", "CG"),
}
CELLS = ("HepaRG", "MCF7")
DRAWS = 5000


def read(p):
    return pd.read_table(p, float_precision="round_trip")


def validate(root, source):
    sys.path.insert(0, str(root))
    import verify_training as vt

    settings = json.loads((root / "src/protocol.json").read_text())["fit"]
    vt.ROOT = source
    report = vt.inspect("response", settings)
    assert report["refits"] == 660
    old = read(root / "validation/training_response.tsv.gz")
    old = old[old.model.isin(BRANCH) & old.validation.gt(0)]
    wide = read(source / "validation/training_response.tsv.gz")
    assert set(wide.model) == set(BRANCH)
    assert len(old) == 6669 and wide.in_base_grid.sum() == len(old)
    keys = ["model", "outer", "partition", "rate_index", "validation", "seed"]
    prior = wide[wide.in_base_grid == 1]
    fields = ["lr", "n", "n_val", "epochs_completed", "best_epoch", "loss", "restored"]
    a = old.set_index(keys)[fields].sort_index()
    b = prior.set_index(keys)[fields].sort_index()
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)
    with (
        np.load(root / "validation/curves/response.npz") as a,
        np.load(source / "validation/curves/response.npz") as b,
    ):
        x, y = a["validation"], b["validation"]
        xo, yo = a["offset"], b["offset"]
        ii = old.reset_index().set_index(keys)["index"].sort_index()
        jj = prior.reset_index().set_index(keys)["index"].sort_index()
        assert ii.index.equals(jj.index)
        for i, j in zip(ii, jj):
            np.testing.assert_array_equal(x[xo[i] : xo[i + 1]], y[yo[j] : yo[j + 1]])
        extra = int(np.diff(yo)[(wide.in_base_grid == 0) & (wide.validation > 0)].sum())
    refits = read(source / "validation/refits.tsv").set_index(["model", "outer", "partition"])
    results = []
    for key, g in wide[wide.validation.gt(0)].groupby(["model", "outer", "partition"]):
        name, o, part = key
        rates = g.groupby("rate_index", sort=True)
        mean = rates.loss.mean()
        lr = rates.lr.first()
        previous = g[g.in_base_grid.eq(1)].groupby("rate_index", sort=True).loss.mean()
        win = mean.idxmin()
        earlier = previous.idxmin()
        assert len(lr) >= 6 and lr.is_unique
        end = [1e-4, 2e-4, 4e-4] if name == "LoRA" else [0.0027, 0.0081, 0.0243]
        assert all(np.isclose(lr, t, rtol=1e-12, atol=0).any() for t in end)
        assert (
            win == refits.loc[key, "winner"]
            and abs(refits.loc[key, "minimum_loss"] - mean[win]) < 1e-14
        )
        assert lr[win] == refits.loc[key, "winning_rate"]
        selected = wide[
            (wide.model == name)
            & (wide.outer == o)
            & (wide.partition == part)
            & wide.validation.eq(0)
        ].sort_values("seed")
        assert (
            selected.epochs_completed.tolist()
            == refits.loc[key, ["seed_101", "seed_202", "seed_303"]].tolist()
        )
        results.append(
            dict(
                branch=name,
                model=BRANCH[name][0],
                outer=o,
                partition=part,
                original_rate=lr[earlier],
                expanded_rate=lr[win],
                original_loss=previous[earlier],
                expanded_loss=mean[win],
                loss_reduction_percent=100 * (previous[earlier] - mean[win]) / previous[earlier],
                original_upper=int(earlier == lr.loc[previous.index].idxmax()),
                expanded_upper=int(win == lr.idxmax()),
                new_candidate=int(win not in previous.index),
                zero_epoch_refits=int((selected.epochs_completed == 0).sum()),
            )
        )
    df = pd.DataFrame(results)
    assert len(df) == 220 and df.query("partition=='x'").original_upper.sum() == 20
    assert np.all(df.expanded_loss <= df.original_loss + 1e-14)
    print(
        "Original and added validation fits, new loss observations and new refits",
        len(old),
        report["validation_fits"] - len(old),
        extra,
        report["refits"],
    )
    print("Validation and learning-rate decisions verified across", len(df), "partitions.")
    return df, dict(
        **report,
        new_validation_fits=report["validation_fits"] - len(old),
        new_losses=extra,
        retained_validation_fits=len(old),
    )


def check_fidelity(root, source):
    extra = read(source / "profile_agreement.tsv.gz")
    d = read(root / "source/Fig4/d.tsv").set_index(["cell", "updated"])
    assert len(extra) == 11120
    rows = []
    for c in CELLS:
        for tag, (model, baseline) in BRANCH.items():
            frame = extra[(extra.cell == c) & (extra.branch == tag)].set_index(
                "parent_key", verify_integrity=True
            )
            assert len(frame) == d.loc[(c, tag), "n_rna"]
            scores = {}
            for k, v in [("unchanged", baseline), ("original", tag)]:
                file = read(root / "fidelity/per_parent" / f"{c}_{v}.tsv")
                values = file[file.level == "integrated"].set_index(
                    "parent_key", verify_integrity=True
                )
                assert len(values) == len(frame) and values.loc[frame.index, "fold"].equals(
                    frame.outer
                )
                scores[k] = values.loc[frame.index, "rho"].mean()
            scores["wider"] = frame.rho.mean()
            assert abs(scores["original"] - scores["unchanged"] - d.loc[(c, tag), "rho"]) < 2e-11
            rows.append(
                {
                    "cell": c,
                    "model": model,
                    "branch": tag,
                    "series": len(frame),
                    **scores,
                    "wider_minus_unchanged": scores["wider"] - scores["unchanged"],
                    "wider_minus_original": scores["wider"] - scores["original"],
                }
            )
    return pd.DataFrame(rows)


def read_original(root, c, ep, master):
    mark = "H" if c == "HepaRG" else "F"
    arms = [mark + col for tag, (model, b) in BRANCH.items() for col in (b, tag)]
    values = []
    for fold in range(1, 6):
        with np.load(root / "scores/all" / f"{c}_{ep}_{fold}.npz", allow_pickle=False) as ar:
            cols = pd.Index(ar["columns"]).get_indexer(["Q+" + s for s in arms])
            assert cols.min() >= 0
            t = pd.DataFrame(ar["pred"][:, cols], columns=[s[1:] for s in arms], index=ar["index"])
            assert master.loc[t.index, "outer_fold"].eq(fold).all()
            values.append(t)
    original = pd.concat(values).sort_index()
    assert original.index.is_unique
    meta = master.loc[original.index, ["parent_key", "split_group", "outer_fold", ep]]
    return original.set_axis(meta.parent_key, axis=0), meta.set_index("parent_key")


def intervals(v):
    low, high = np.quantile(v[1:], [0.025, 0.975])
    return dict(delta=v[0], lo=low, hi=high)


def assess(root, source):
    sys.path.insert(0, str(root / "study/analysis"))
    from paired import _weighted_auc

    endpoints = json.loads((root / "src/protocol.json").read_text())["primary"]
    original = read(root / "source/Fig4/d_assays.tsv").set_index(["cohort", "endpoint", "model"])
    expected = read(root / "source/Fig4/d.tsv").set_index(["cell", "updated"])
    w = read(source / "test_probabilities.tsv.gz")
    assert len(w) == 11097 and np.isfinite(w[list(BRANCH)].values).all()
    master = read(root / "study/analysis/panel/compounds.tsv")
    include = master.parent_key.isin(w.parent_key)
    union = master.loc[include]
    groups = pd.Index(np.sort(union.split_group.unique()))
    assert len(union) == 1839 and len(groups) == 1068 and len(w.parent_key.unique()) == 1839
    rng = np.random.default_rng(20261218)
    weights = np.ones((DRAWS + 1, len(groups)), dtype=np.int16)
    for j in range(1, len(weights)):
        weights[j] = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
    rows = []
    vectors = []
    for c in CELLS:
        for ep in endpoints:
            saved, meta = read_original(root, c, ep, master)
            fit = w[(w.cell == c) & (w.endpoint == ep)].set_index(
                "parent_key", verify_integrity=True
            )
            assert len(saved) == len(fit) == len(meta)
            fit = fit.loc[meta.index]
            assert fit.outer.equals(meta.outer_fold)
            y = meta[ep].to_numpy(int)
            g = groups.get_indexer(meta.split_group)
            assert min(g) >= 0
            current = weights[:, g]
            assert np.all(current[:, y == 1].sum(axis=1) > 0) and np.all(
                current[:, y == 0].sum(axis=1) > 0
            )

            def one(p):
                fn = _weighted_auc(y, p)
                auc = np.concatenate([fn(block) for block in np.array_split(current, 40)])
                assert np.isfinite(auc).all() and abs(auc[0] - roc_auc_score(y, p)) < 1e-13
                return auc

            block = []
            for tag, (m, b) in BRANCH.items():
                a = one(saved[b].to_numpy())
                r = one(saved[tag].to_numpy())
                s = one(fit[tag].to_numpy())
                assert abs((r - a)[0] - original.loc[(c, ep, m), "auc"]) < 2e-11
                block.append([a, r, s])
                z = dict(
                    cell=c,
                    endpoint=ep,
                    branch=tag,
                    model=m,
                    n=len(y),
                    positive=int(y.sum()),
                    unchanged=a[0],
                    original=r[0],
                    wider=s[0],
                )
                for name, p in (
                    ("original_minus_unchanged", r - a),
                    ("wider_minus_unchanged", s - a),
                    ("wider_minus_original", s - r),
                ):
                    z.update(
                        {
                            name + ("_" + k if k != "delta" else ""): v
                            for k, v in intervals(p).items()
                        }
                    )
                rows.append(z)
            vectors.append(np.asarray(block))
    assert len(rows) == 48
    matrix = np.stack(vectors)
    macro = []
    for context, section in [("both", matrix), ("HepaRG", matrix[:6]), ("MCF7", matrix[6:])]:
        for j, (k, (m, b)) in enumerate(BRANCH.items()):
            a, r, s = section[:, j].mean(axis=0)
            if context != "both":
                exp = expected.loc[(context, k)]
                np.testing.assert_allclose(
                    list(intervals(r - a).values()),
                    exp[["delta", "lo", "hi"]].astype(float).values,
                    atol=2e-11,
                    rtol=0,
                )
            rec = dict(
                cell=context,
                model=m,
                branch=k,
                tasks=len(section),
                draws=DRAWS,
                unchanged=a[0],
                original=r[0],
                wider=s[0],
            )
            for name, p in (
                ("original_minus_unchanged", r - a),
                ("wider_minus_unchanged", s - a),
                ("wider_minus_original", s - r),
            ):
                rec.update(
                    {
                        name + ("_" + key if key != "delta" else ""): v
                        for key, v in intervals(p).items()
                    }
                )
            rec["higher_after_wider_search"] = int(
                (section[:, j, 2, 0] > section[:, j, 1, 0]).sum()
            )
            macro.append(rec)
    frame = pd.DataFrame(macro)
    print(
        "Verified 48 published assay contrasts and eight original setting means with confidence limits."
    )
    print(
        frame.head(4)[
            [
                "model",
                "original_minus_unchanged",
                "wider_minus_unchanged",
                "wider_minus_original",
                "wider_minus_original_lo",
                "wider_minus_original_hi",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    return pd.DataFrame(rows), frame


def write(dest, frames):
    dest.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        p = dest / (name + ".tsv")
        if p.exists():
            raise FileExistsError(p)
        df.to_csv(p, index=False, sep="\t")


def run(archive, source, dest, original_control=False):
    frames = {}
    if not original_control:
        decisions, audit = validate(archive, source)
        frames["selection"] = decisions
        frames["audit"] = pd.DataFrame([audit])
    frames["profile"] = check_fidelity(archive, source)
    frames["assays"], frames["averages"] = assess(archive, source)
    if original_control:
        assert frames["profile"].wider_minus_original.abs().max() < 2e-11
        assert frames["assays"].wider_minus_original.abs().max() < 2e-11
        print("Matched every original contrast under the control run.")
    if dest:
        write(dest, frames)
    else:
        for name, df in frames.items():
            wanted = read(source / "results" / (name + ".tsv"))
            pd.testing.assert_frame_equal(df, wanted, check_dtype=False, rtol=0, atol=2e-11)
        print("All wider-search summaries agree with the archived tables.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parent
    p.add_argument("--archive", type=Path, default=default.parent)
    p.add_argument("--inputs", type=Path, default=default)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--control", action="store_true", help="Use only with an export from the original grid"
    )
    opts = p.parse_args()
    run(opts.archive.resolve(), opts.inputs.resolve(), opts.out, opts.control)
