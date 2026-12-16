"""Build exposure requests, blinded to assay values. No model inference or fitting."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from assemble import D, CACHE, CONFIG, read_panel, check, sha

G = json.loads((D / "generation.json").read_text())
CHECKS = D / "checks"


def verify_inputs():
    control = D / G["controls"]
    h = json.loads(control.with_suffix(".json").read_text())
    index = json.loads((CHECKS / "assembly.json").read_text())
    check(h["output_sha256"] == sha(control), "calibration version")
    check(
        h["protocol_sha256"] == index["protocol_sha256"] == sha(D / "protocol.json"),
        "protocol version",
    )
    check(sha(D / "panel/folds.tsv") == index["folds_sha256"], "folds version")
    for file, digest in index["artifacts"].items():
        check(sha(CACHE / file) == digest, file + " changed")
    v = pd.read_table(control)
    genes = v.loc[v.both_observed, "gene_symbol"].to_numpy(str)
    check(len(v) == 978 and len(genes) == 969, "gene mask")
    f = read_panel()
    with np.load(CACHE / "chemical.npz", allow_pickle=False) as ar:
        check(np.array_equal(ar["ids"], f.parent_key), "feature order")
        check(
            ar["morgan"].shape == (len(f), 2048) and ar["descriptors"].shape == (len(f), 12),
            "chemistry",
        )
    return f, genes


def make_requests(f, genes, cell, scope):
    params = CONFIG["settings"][cell]
    levels = CONFIG["nominal_levels"]
    if scope == "matched":
        x = pd.read_table(
            CACHE / (cell + "_records.tsv"),
            usecols=["parent_key", "epa_sample_id", "dose_level", "dose_uM", "exposure_h"],
        )
        x = x.merge(f[["parent_key", "smiles"]], on="parent_key", validate="many_to_one")
        with np.load(CACHE / (cell + ".npz"), allow_pickle=False) as a:
            check(
                np.array_equal(genes, a["genes"]) and np.array_equal(levels, a["levels"]),
                "gene or dose mismatch",
            )
            check(np.array_equal(a["ids"], np.sort(x.parent_key.unique())), "measured membership")
            check(
                a["M"].shape == (x.parent_key.nunique(), 969) and np.isfinite(a["M"]).all(),
                "measured feature error",
            )
    else:
        x = f.loc[f.any_primary.eq(1), ["parent_key", "smiles"]].copy()
        x["epa_sample_id"] = "grid"
        x["exposure_h"] = params["hours"]
        x = x.merge(pd.DataFrame(dict(dose_level=levels, dose_uM=params["dose_uM"])), how="cross")
    x["cell"] = cell
    cols = ["parent_key", "epa_sample_id", "dose_level"]
    check(not x.duplicated(cols).any(), "duplicate request")
    check(
        set(x.dose_level) == set(levels) and x.groupby(cols[:2]).size().eq(len(levels)).all(),
        "incomplete dose series",
    )
    check(x.exposure_h.eq(params["hours"]).all() and x.dose_uM.gt(0).all(), "exposure")
    x = (
        x[cols + ["cell", "exposure_h", "dose_uM", "smiles"]]
        .sort_values(cols)
        .reset_index(drop=True)
    )
    # Reuse deterministic request seeds across repeats and models. Draw j uses seed+j.
    x["seed"] = np.arange(len(x)) * G["draws"] + G["seed"]
    path = CACHE / (scope + "_" + cell + ".tsv")
    x.to_csv(path, sep="\t", index=False)
    return dict(
        file=path.name, parents=int(x.parent_key.nunique()), requests=len(x), sha256=sha(path)
    )


def main():
    f, genes = verify_inputs()
    flags = pd.read_table(CHECKS / "tier_eligibility.tsv")
    check(f.parent_key.equals(flags.parent_key), "eligibility order")
    out = dict(
        requests=[],
        fingerprints={
            str(q.relative_to(D)): sha(q)
            for q in (
                D / "protocol.json",
                D / "generation.json",
                D / G["controls"],
                D / "panel/folds.tsv",
                D / "panel/compounds.tsv",
                CHECKS / "tier_eligibility.tsv",
                CHECKS / "assembly.json",
            )
        },
    )
    runs = []
    for cell in CONFIG["settings"]:
        for scope in CONFIG["scope"]:
            request = make_requests(f, genes, cell, scope)
            out["requests"].append(request)
            for ep in CONFIG["primary"]:
                label = f[ep].notna()
                use = label & flags[cell].eq(1) if scope == "matched" else label
                for o in range(1, 6):
                    fit = use & f.outer_fold.ne(o)
                    query = use & f.outer_fold.eq(o)
                    if scope == "screening":
                        query &= f.screening.eq(1)
                    inner = "inner_" + str(o)
                    check(f.loc[fit, ep].nunique() == 2, "untrainable")
                    check(
                        f.loc[fit].groupby(inner)[ep].nunique().eq(2).all(),
                        "inner fold missing class",
                    )
                    check(f.loc[fit, inner].nunique() == 4, "inner split count")
                    check(
                        set(f.loc[fit, "split_group"]).isdisjoint(set(f.loc[query, "split_group"])),
                        "leakage",
                    )
                    check(f.loc[query, ep].nunique() == 2, "outer fold missing class")
                    runs.append(
                        [
                            scope,
                            cell,
                            ep,
                            o,
                            fit.sum(),
                            int(f.loc[fit, ep].sum()),
                            query.sum(),
                            int(f.loc[query, ep].sum()),
                        ]
                    )
    plan = pd.DataFrame(
        runs,
        columns=[
            "scope",
            "cell",
            "endpoint",
            "outer_fold",
            "n_training",
            "training_positive",
            "n_test",
            "test_positive",
        ],
    )
    plan.to_csv(CHECKS / "run_plan.tsv", sep="\t", index=False)
    out.update(
        n_outer_runs=len(plan),
        status="inputs_verified_no_fit",
        open_checks=[
            "original assay calls and flags",
            "backbone-specific forward passes and output validation",
            "coverage intersection for each model and endpoint",
        ],
    )
    (CHECKS / "preflight.json").write_text(json.dumps(out, indent=2) + "\n")
    print(len(plan), "outer-fold tasks. No predictions or performance estimates.")
    for r in out["requests"]:
        print(r["file"], r["parents"], r["requests"])


if __name__ == "__main__":
    main()
