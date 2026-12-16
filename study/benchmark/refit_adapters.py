"""Refit both residual experiments without internet access, vendor software or model weights.

Use run.py residual or run.py objectives. Readout training and calibration
include all double exclusions, not only the five outer fits. Comparison to
the reference is performed *after* fitting, never to select a model.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import json

import subprocess

ROOT = Path(__file__).resolve().parent
CELLS = ("HepaRG", "MCF7")
MODELS = {"PR": "PRnet", "LDM": "Perturbed-GE-LDM", "DIC": "DeepICER"}
NAMES = {"PR": "PRnet", "LDM": "LDM", "DIC": "DeepICER"}
SUPERVISION = ("RNA", "Label", "Joint")
SUFFIX = ("", "Perm")


def train_residuals(runner, n_gpus):
    """One partition per (worker, model, shuffle, split); the jobs share no fitted state."""
    response_exe = runner.env["VC_RESPONSE_PYTHON"]
    backend = subprocess.check_output(
        [response_exe, "-c", "import torch,numpy;print(torch.__version__,numpy.__version__)"],
        text=True,
        env=runner.env,
        cwd=runner.work,
    ).strip()
    print("RNA training uses PyTorch and NumPy", backend, flush=True)
    if backend != "2.4.1+cu121 1.26.4":
        raise RuntimeError("For strict RNA replay use the environment described by env/frozen.txt.")
    device_count = int(
        subprocess.check_output(
            [response_exe, "-c", "import torch;print(torch.cuda.device_count())"],
            text=True,
            env=runner.env,
            cwd=runner.work,
        ).strip()
    )
    cvd = runner.env.get("CUDA_VISIBLE_DEVICES")
    devices = cvd.split(",") if cvd else [str(i) for i in range(device_count)]
    if device_count < n_gpus or len(set(devices[:n_gpus])) != n_gpus:
        raise RuntimeError(
            f"Requested {n_gpus} distinct visible CUDA devices. Found {device_count}."
        )

    def execute(slot):
        env = dict(runner.env, CUDA_VISIBLE_DEVICES=devices[slot])
        for perm in (False, True):
            log = runner.work / "logs" / f"fit_{slot}_{'shuffled' if perm else 'matched'}.txt"
            cmd = ["src/rna_train.py", *MODELS.values(), "--slice", str(slot), str(n_gpus)]
            if perm:
                cmd.append("--perm")
            print(" ".join(cmd), flush=True)
            with log.open("w") as out:
                invocation = subprocess.run(
                    [response_exe, "-u", *cmd],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    cwd=runner.work,
                    env=env,
                )
            if invocation.returncode:
                raise RuntimeError(f"Fitting failed. See {log}\n" + log.read_text()[-1200:])
            print(f"Completed {log.name}", flush=True)

    with ThreadPoolExecutor(max_workers=n_gpus) as pool:
        list(pool.map(execute, range(n_gpus)))


def audit_traces(work, mode):
    """Match all losses, selected epochs and refit durations by their explicit partition keys."""
    import numpy as np
    import pandas as pd

    block = "response" if mode == "residual" else "assay"
    base = ROOT / "validation"
    files = pd.read_table(base / f"training_{block}.tsv.gz", float_precision="round_trip")
    with np.load(base / "curves" / (block + ".npz"), allow_pickle=False) as f:
        offset, trace = f["offset"], f["validation"]
    if mode == "residual":
        mask = files.model.isin([n + s for n in MODELS.values() for s in SUFFIX])
        expected_n = 3510
    else:
        mask = files.model.isin([t + m for t in SUPERVISION for m in MODELS]) & files.cohort.isin(
            ["HepaRG_H", "MCF7_F"]
        )
        expected_n = 63180
    records = files[mask]
    assert len(records) == expected_n
    n = 0
    val = 0
    refits = 0
    maximum = 0.0
    saved_path = None
    for r in records.itertuples():
        if mode == "residual":
            group = "perm" if r.model.endswith("Perm") else "main"
            folder = (
                work / "rna" / group / r.model.removesuffix("Perm") / str(r.outer) / r.partition
            )
            if r.validation:
                record = json.loads(
                    (folder / f"cv_{r.rate_index}_{r.validation}_{r.seed}.json").read_text()
                )
            else:
                record = next(
                    t
                    for t in json.loads((folder / "selection.json").read_text())["refits"]
                    if t["seed"] == r.seed
                )
            dur = record["actual"]
            epoch = record["epoch"]
            assert record["train_n"] == r.n and record["val_n"] == r.n_val
        else:
            setting, h = r.cohort.split("_")
            filename = (
                work
                / "local"
                / (h + r.model)
                / f"{setting}_{r.endpoint}_{r.outer}"
                / (r.partition + ".json")
            )
            if filename != saved_path:
                group = json.loads(filename.read_text())
                saved_path = filename
            part = group["validation"] if r.validation else group["refit"]
            record = next(
                t for t in part if t["seed"] == r.seed and t.get("val", 0) == r.validation
            )
            dur = record["epochs"]
            epoch = record["selected"]
            assert record["n"] == r.n and record["nv"] == r.n_val
        assert dur == r.epochs_completed and epoch == r.best_epoch, (
            r.model,
            r.cohort,
            r.endpoint,
            r.seed,
            dur,
            epoch,
        )
        if r.validation:
            pred = np.asarray([z[2] for z in record["history"]])
            obs = trace[offset[r.Index] : offset[r.Index + 1]]
            np.testing.assert_allclose(
                pred, obs, rtol=0, atol=2e-11, err_msg=f"{r.model} {r.partition} {r.seed}"
            )
            maximum = max(maximum, float(np.max(np.abs(pred - obs))))
            n += len(pred)
            val += 1
        else:
            refits += 1
    manifest = dict(
        mode=mode, validation_fits=val, validation_losses=n, refits=refits, max_loss_error=maximum
    )
    (work / "stats/traces.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Matched {val:,} complete validation histories ({n:,} losses) and {refits:,} refits.",
        flush=True,
    )


def check_outputs(work, mode):
    """Recalculate the changes in Figs. 2c,d and 4b,c and compare every relevant score."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    study = ROOT / "study/analysis"
    v = pd.read_table(study / "panel/compounds.tsv")
    eps = json.loads((ROOT / "src/protocol.json").read_text())["primary"]
    stages = ROOT / "scores/all"
    a = mode == "residual"
    if a:
        response = pd.read_table(ROOT / "source/Fig2/cd.tsv").set_index(["cell", "model"])
        paired = pd.read_table(ROOT / "source/Fig4/b.tsv").set_index(["cell", "model", "endpoint"])
    else:
        objective = pd.read_table(ROOT / "source/Fig4/c.tsv").set_index(
            ["cohort", "model", "endpoint", "objective"]
        )
    out = []
    molecules = 0
    max_err = 0.0
    n_scores = 0
    for cell, h in zip(CELLS, ("H", "F")):
        responses = {}
        if a:
            for model in list(MODELS) + ["R" + m + s for m in MODELS for s in SUFFIX]:
                table = pd.read_table(work / "fidelity/per_parent" / f"{cell}_{model}.tsv")
                t = table[table.level == "integrated"].set_index("parent_key")
                assert t.index.is_unique and len(t) == response.loc[(cell, model), "n"]
                np.testing.assert_allclose(
                    t[["rho", "id"]].mean().to_numpy(),
                    response.loc[(cell, model), ["rho", "id"]].to_numpy(dtype=float),
                    rtol=0,
                    atol=2e-11,
                )
                responses[model] = t.rho
        for ep in eps:
            part = []
            for fold in range(1, 6):
                name = f"{cell}_{ep}_{fold}.npz"
                with (
                    np.load(work / "scores" / mode / name, allow_pickle=False) as z,
                    np.load(stages / name, allow_pickle=False) as ref,
                ):
                    idx = z["index"]
                    np.testing.assert_array_equal(idx, ref["index"])
                    fields = list(z["columns"])
                    assert len(fields) == len(set(fields)) == (52 if a else 88)
                    selection = pd.Index(ref["columns"]).get_indexer(fields)
                    assert min(selection) >= 0
                    actual = z["pred"]
                    target = ref["pred"][:, selection]
                    np.testing.assert_allclose(actual, target, rtol=0, atol=2e-11, err_msg=name)
                    max_err = max(max_err, float(np.abs(actual - target).max()))
                    n_scores += actual.size
                    part.append(pd.DataFrame(actual, index=idx, columns=fields))
            scores = pd.concat(part).sort_index()
            assert scores.index.is_unique
            truth = v.loc[scores.index, ep].to_numpy()
            ids = v.loc[scores.index, "parent_key"]
            molecules += len(truth)
            for m in MODELS:
                baseline = roc_auc_score(truth, scores["Q+" + h + m])
                for method in ["R"] if a else SUPERVISION:
                    code = "Q+" + h + method + m
                    after = roc_auc_score(truth, scores[code])
                    delta = after - baseline
                    key = (cell, NAMES[m], ep)
                    row = dict(
                        setting=cell,
                        model=NAMES[m],
                        assay=ep,
                        training=method,
                        n=len(truth),
                        frozen_auroc=baseline,
                        adapted_auroc=after,
                        delta_auroc=delta,
                    )
                    if a:
                        d = (responses["R" + m].loc[ids] - responses[m].loc[ids]).mean()
                        target = paired.loc[key]
                        np.testing.assert_allclose(
                            [d, delta], [target.delta_rho, target.delta_auc], rtol=0, atol=2e-11
                        )
                        row["delta_rho"] = d
                    else:
                        target = objective.loc[key + (method,)]
                        np.testing.assert_allclose(
                            [baseline, after, delta],
                            [target.reference_auc, target.arm_auc, target.auc],
                            rtol=0,
                            atol=2e-11,
                        )
                    assert len(truth) == int(target.n)
                    out.append(row)
    df = pd.DataFrame(out)
    assert len(df) == (36 if a else 108) and molecules == 11097
    df.to_csv(work / "stats" / (mode + ".tsv"), sep="\t", index=False)
    if a:
        assert (df.delta_rho > 0).sum() == 36 and (df.delta_auroc > 0).sum() == 12
        print(
            "Matched the 18 frozen, shuffled and aligned response summaries in Fig. 2c,d.",
            flush=True,
        )
    else:
        assert len(df.groupby(["model", "training"])) == 9
        means = pd.read_table(ROOT / "source/Fig4/c_means.tsv").set_index(["model", "objective"])
        for key, u in df.groupby(["model", "training"]):
            assert len(u) == 12
            np.testing.assert_allclose(
                u.delta_auroc.mean(), means.loc[key, "mean"], rtol=0, atol=2e-11
            )
    summary = {
        "mode": mode,
        "contrasts": len(df),
        "test_observations": molecules,
        "compared_probabilities": n_scores,
        "max_absolute_error": max_err,
        "absolute_tolerance": 2e-11,
    }
    (work / "stats" / "agreement.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Matched {n_scores:,} probabilities on {molecules:,} test records (largest error {max_err:.3g})."
    )
    print(f"Reconstructed {len(df)} contrasts in Fig. 4{'b' if a else 'c'}.", flush=True)


def rerun(runner, mode, gpus):
    """Recompute on a clean copy. Only read reference results at the comparison stage."""
    assert mode in ("residual", "objectives")
    for name in ("local", "rna", "fidelity"):
        p = runner.work / name
        assert p.is_dir() and not p.is_symlink() and not any(p.iterdir())
    parts = ["chemical", "core"]
    if mode == "residual":
        train_residuals(runner, gpus)
        extra = ["R" + m + s for m in MODELS for s in SUFFIX]
        runner.call("src/fidelity.py", *MODELS, *extra, "-j", runner.workers)
        parts += extra
    else:
        runner.call("src/adapt.py", "--cohorts", *CELLS, "-j", runner.workers)
    runner.call("src/readout.py", "--parts", *parts, "--cohorts", *CELLS, "-j", runner.workers)
    runner.call(
        "src/combine.py",
        "--stage",
        mode,
        "--folder",
        mode,
        "--cohorts",
        *CELLS,
        "-j",
        runner.workers,
    )
    audit_traces(runner.work, mode)
    check_outputs(runner.work, mode)
