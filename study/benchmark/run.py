"""Offline replay of the scaffold benchmark, with an isolated output directory per run.

Run python run.py check immediately after extracting the archive. The primary
replay, including selection, readouts and recalibration, needs no raw counts,
network connection, model repository or GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from analyses import GROUPS, replay
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
PARAMETERS = json.loads((ROOT / "release.json").read_text())
STAGE = PARAMETERS["stage"]
CELLS = ["HepaRG", "MCF7"]


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def verify():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    for entry in entries:
        target, name = entry.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(name)
        if checksum(path) != target:
            raise ValueError(f"Checksum mismatch in {name}")
    print(f"Verified {len(entries):,} archived files.", flush=True)


def project(mode):
    """Materialize a writable workspace while keeping all archived data intact."""
    base = ROOT / "runs"
    base.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=mode + "_", dir=base))
    for name in ["src", "paper", "validation"]:
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in [
        "upstream",
        "raw",
        "design",
        "study",
        "matrix",
        "qfit",
        "fidelity",
        "profiles",
        "transfer_screen",
        "local",
        "rna",
        "cache",
        "assets",
    ]:
        if mode in ("residual", "objectives") and name in ("rna", "local", "fidelity"):
            (work / name).mkdir()
        elif mode in ("frozen", "counts") and name == "profiles":
            (work / name).mkdir()
        elif mode in ("refit", "structure", "counts", "frozen") and name == "study":
            shutil.copytree(ROOT / name, work / name)
            if mode == "structure":
                (work / name / "cache_inputs" / "chemical.npz").unlink()
        elif (mode in ("refit", "structure") and name == "matrix") or (
            mode == "structure" and name == "qfit"
        ):
            (work / name).mkdir()
        elif (ROOT / name).exists():
            (work / name).symlink_to(ROOT / name, target_is_directory=True)
    for name in ["stats", "scores", "logs", "outofsample", "figures"]:
        (work / name).mkdir()
    if mode == "analysis":
        shutil.copytree(ROOT / "outofsample", work / "outofsample", dirs_exist_ok=True)
    if mode in ("figures", "workbook"):
        shutil.copytree(ROOT / "stats", work / "stats", dirs_exist_ok=True)
    if mode in ("primary", "estimates", "figures", "analysis"):
        for stage in PARAMETERS["cohorts"]:
            (work / "scores" / stage).symlink_to(ROOT / "scores" / stage, target_is_directory=True)
    return work


class Replay:
    def __init__(self, mode, workers):
        self.work = project(mode)
        self.workers = str(workers)
        self.n = 0
        self.env = dict(os.environ)
        self.env.update(
            PR=str(self.work / "upstream"),
            MS=str(self.work / "study"),
            DD=str(self.work / "design"),
            DM=str(self.work / "figures"),
            W=str(self.work),
            A=str(self.work / "study/analysis"),
            PYTHONPATH=str(self.work / "src"),
            MPLCONFIGDIR=str(self.work / "mpl"),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            VC_FROM_ARCHIVE="1",
            VC_FINAL="0",
            VC_STAGE=STAGE,
        )
        self.env.pop("PYTHONOPTIMIZE", None)
        print(f"Output directory {self.work}", flush=True)

    def call(self, module, *args):
        self.n += 1
        log = self.work / "logs" / f"{self.n:02}_{Path(module).stem}.txt"
        print(" ".join([module, *args]), flush=True)
        with log.open("w") as out:
            proc = subprocess.run(
                [sys.executable, module, *args],
                env=self.env,
                cwd=self.work,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            print(log.read_text()[-2500:], file=sys.stderr)
            raise RuntimeError(f"See {log}")

    def equal(self, files, tolerance=2e-11):
        import pandas as pd

        for rel in files:
            a = pd.read_table(ROOT / rel)
            b = pd.read_table(self.work / rel)
            pd.testing.assert_frame_equal(
                a, b, check_dtype=False, rtol=0, atol=tolerance, check_exact=False
            )
            print(f"Matched {len(a):,} rows in {rel}.", flush=True)

    def panel(self):
        out = self.work / "relinked"
        self.call("study/analysis/prep_panel.py", "--project", self.env["PR"], "--out", str(out))
        self.call("study/analysis/prep_panel.py", "--verify-only", "--out", str(out))
        target = json.loads((ROOT / "study/analysis/panel/manifest.json").read_text())
        for name, digest in target["files_sha256"].items():
            if checksum(out / name) != digest:
                raise ValueError("Derived table differs from archive: " + name)
        print("All eight tables match the archived files byte for byte.", flush=True)
        self.call("src/audit_labels.py")
        self.equal(["validation/" + f + ".tsv" for f in ("ncats", "ncats_mask", "label_sources")])

    def verify_arrays(self, relative):
        """Assert exact agreement with every array released for a given intermediate file."""
        import numpy as np

        with (
            np.load(ROOT / relative, allow_pickle=False) as ref,
            np.load(self.work / relative, allow_pickle=False) as actual,
        ):
            for key in ref.files:
                if not np.array_equal(ref[key], actual[key]):
                    raise ValueError(f"{relative} differs from the archived {key}.")
            print(f"Verified {len(ref.files)} arrays in {relative}.", flush=True)

    def counts(self, folder):
        """Reprocess all GEO counts and rebuild the dose series from a clean directory."""
        study = self.work / "study"
        sources = study / "cache_rna"
        for cell in CELLS:
            shutil.rmtree(sources / cell)
            (study / "cache_inputs" / (cell + ".npz")).unlink()
        check = study / "analysis" / "rna"
        for p in check.iterdir():
            if p.suffix in (".tsv", ".json"):
                p.unlink()
        shutil.copyfile(study / "input_metadata" / "mcf5.csv", sources / "mcf5.csv")
        if folder:
            for series in ("GSE284321", "GSE272548"):
                data = folder.resolve() / series
                if not data.is_dir():
                    raise FileNotFoundError(data)
                (sources / series).symlink_to(data, target_is_directory=True)
        project = ["--project", self.env["PR"]]
        self.call("study/analysis/rna_prep.py", *project, *([] if folder else ["--fetch"]))
        self.call("study/analysis/rna/check_profiles.py", *project)
        expected = ROOT / "study/analysis/rna"
        for pattern in ["*.tsv", "*.json"]:
            for target in expected.glob(pattern):
                if checksum(target) != checksum(check / target.name):
                    raise ValueError("RNA processing differs in " + target.name)
        self.call("study/analysis/assemble.py")
        for cell in CELLS:
            self.verify_arrays("study/cache_inputs/" + cell + ".npz")
        self.equal(
            ["study/analysis/checks/tier_eligibility.tsv", "study/analysis/checks/tier_counts.tsv"]
        )
        print(
            "Verified the 70 GEO count files, well-level checks, gene maps and measured response arrays."
        )

    def frozen(self, models, branch):
        """Regenerate dose-resolved profiles using separately supplied released models."""
        home = models.resolve()
        if not home.is_dir():
            raise FileNotFoundError(home)
        destination = self.work / "model_inputs"
        destination.mkdir()
        (destination / "models").symlink_to(home, target_is_directory=True)
        self.env["PR"] = str(destination)
        if branch in ("primary", "all"):
            self.call(str(ROOT / "infer_primary.py"))
            for cell in CELLS:
                for family in ["PRnet", "Perturbed-GE-LDM"]:
                    self.verify_arrays(f"profiles/main/matched_{cell}_{family}.npz")
        if branch in ("graph", "all"):
            self.call("src/deepicer.py", *CELLS)
            for cell in CELLS:
                self.verify_arrays(f"profiles/main/matched_{cell}_DeepICER.npz")

    def structure(self, n_gpus):
        """Rebuild Morgan inputs, fit all conventional and graph QSAR partitions, and verify."""
        from reconstruct import compare_npz

        self.call(str(ROOT / "reconstruct.py"), "chemical")
        probe = subprocess.check_output(
            [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
            text=True,
            env=self.env,
            cwd=self.work,
        )
        count = int(probe.strip())
        if count < n_gpus:
            raise RuntimeError(f"{n_gpus} CUDA device(s) requested, {count} visible.")
        available = self.env.get("CUDA_VISIBLE_DEVICES")
        devices = available.split(",") if available else list(map(str, range(count)))
        if len(devices) < n_gpus or len(set(devices[:n_gpus])) < n_gpus:
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES to distinct device identifiers.")

        def fit(worker):
            env = self.env.copy()
            if worker < 0:
                name = "qclassical"
                args = ["src/qclassical.py", "-j", self.workers, *CELLS]
            else:
                name = f"qgraph_{worker}"
                env["CUDA_VISIBLE_DEVICES"] = devices[worker]
                args = ["src/qgraph.py", "--slice", str(worker), str(n_gpus), *CELLS]
            log = self.work / "logs" / (name + ".txt")
            print(" ".join(args), flush=True)
            with log.open("w") as out:
                r = subprocess.run(
                    [sys.executable, "-u", *args],
                    env=env,
                    cwd=self.work,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            if r.returncode:
                raise RuntimeError(f"Fit failed in {log}\n" + log.read_text()[-1000:])
            print(f"Completed {name}.", flush=True)

        with ThreadPoolExecutor(max_workers=n_gpus + 1) as pool:
            list(pool.map(fit, range(-1, n_gpus)))
        for method in ("classic", "graph"):
            targets = sorted((ROOT / "qfit").glob(f"*_{method}.npz"))
            assert len(targets) == 60
            for target in targets:
                compare_npz(self.work / "qfit" / target.name, target, exact=(method == "graph"))
            print(f"Matched {len(targets)} {method} fits with nested exclusions.", flush=True)
        self.primary(rebuild=True)

    def primary(self, rebuild=False):
        label = STAGE
        self.call("study/analysis/prep_panel.py", "--verify-only")
        self.call("study/analysis/test_paired.py")
        if rebuild:
            # Structure mode regenerates the QSAR estimates. Refit mode
            # uses the supplied estimates, including double exclusions.
            self.call(str(ROOT / "reconstruct.py"), "profiles")
            self.call(
                "src/readout.py",
                "--parts",
                "chemical",
                "core",
                "--cohorts",
                *CELLS,
                "-j",
                self.workers,
            )
            label = "core"
            self.call(
                "src/combine.py",
                "--stage",
                "core",
                "--folder",
                label,
                "--cohorts",
                *CELLS,
                "-j",
                self.workers,
            )
        self.call("src/estimate.py", "primary", "--stage", label)
        self.call("src/verify_primary.py", label)
        self.equal(["stats/primary.tsv", "stats/primary_probs.tsv"])
        print("Verified all 12 paired tests, including Holm probabilities and confidence limits.")

    def estimates(self, stages):
        for stage in stages:
            cohorts = PARAMETERS["cohorts"][stage]
            self.call(
                "src/estimate.py",
                "all",
                "--stage",
                stage,
                "--cohorts",
                *cohorts,
                "-j",
                self.workers,
            )
            self.call(
                "src/contrasts.py", "--stage", stage, "--cohorts", *cohorts, "-j", self.workers
            )
            if stage == "all":
                self.call("src/pooled.py", stage, "5000")
                self.call("src/size_contrasts.py", stage, "5000")
                for module in ["subgroups", "secondary"]:
                    self.call(f"src/{module}.py", "--stage", stage, "-j", self.workers)
            files = sorted((ROOT / "stats" / stage).glob("*.tsv"))
            self.equal([p.relative_to(ROOT) for p in files])

    def embedding(self):
        """Fit the nine projections using the archived standardized rank vectors."""
        self.call("src/plate_map.py")
        self.equal(["stats/plate_projection.tsv", "stats/plate_neighbours.tsv"])
        print("Matched UMAP coordinates and high-dimensional neighbours for all three seeds.")

    def workbook(self):
        self.call("paper/workbook.py", "--final")
        print("Verified all numeric entries and internal worksheet links.")

    def figures(self, ids, export):
        if export:
            self.env["VC_FINAL"] = "1"
        for j in ids:
            self.call("src/figure" + j + ".py")
        from compare_tables import compare

        for j in ids:
            compare(ROOT / "source" / ("Fig" + j), self.work / "source" / ("Fig" + j))
        print("Matched source tables for", len(ids), "figures.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that all validation checks remain enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "check",
            "counts",
            "frozen",
            "training",
            "panel",
            "primary",
            "refit",
            "structure",
            "residual",
            "objectives",
            "estimates",
            "workbook",
            "figures",
            "analysis",
            "embedding",
        ],
    )
    parser.add_argument("-j", "--jobs", type=int, default=4)
    raw = parser.add_mutually_exclusive_group()
    raw.add_argument(
        "--count-dir",
        type=Path,
        help="Directory with the GSE284321 and GSE272548 GEO subdirectories.",
    )
    raw.add_argument(
        "--fetch", action="store_true", help="Download public GEO files in counts mode."
    )
    parser.add_argument(
        "--models",
        type=Path,
        help="Local directory with PRnet, Perturbed-GE-LDM and/or additional_v4/DeepICER.",
    )
    parser.add_argument(
        "--branch", choices=("primary", "graph", "all"), help="Select predictors for frozen mode."
    )
    parser.add_argument(
        "--response-python",
        type=Path,
        help="Interpreter for the RNA training step in residual mode (env/frozen.txt). Defaults to .frozen/bin/python in this package.",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        help="Use the first N visible devices in structure or residual mode (default 1).",
    )
    parser.add_argument("--group", nargs="+", choices=sorted(GROUPS))
    parser.add_argument("--part", nargs="+", choices=list(PARAMETERS["cohorts"]))
    parser.add_argument("--figure", nargs="+", choices=PARAMETERS["figures"])
    parser.add_argument(
        "--export", action="store_true", help="Also render editable and print formats."
    )
    args = parser.parse_args()
    if bool(args.count_dir or args.fetch) != (args.mode == "counts"):
        parser.error("Use exactly one of --count-dir or --fetch with counts and only with counts.")
    if bool(args.models) != (args.mode == "frozen") or (args.branch and args.mode != "frozen"):
        parser.error(
            "Use --models with frozen and only with frozen. The --branch option also requires frozen."
        )
    if args.gpus is not None and (args.mode not in ("structure", "residual") or args.gpus < 1):
        parser.error("--gpus takes a positive count in structure or residual mode.")
    if args.response_python is not None and args.mode != "residual":
        parser.error("Use --response-python with residual.")
    if args.jobs < 1:
        parser.error("Use a positive worker count.")
    if args.group and args.mode != "analysis":
        parser.error("Use --group with analysis.")
    if args.part and args.mode != "estimates":
        parser.error("Use --part with estimates.")
    if (args.figure or args.export) and args.mode != "figures":
        parser.error("Use --figure and --export with figures.")
    verify()
    if args.mode == "check":
        return
    runner = Replay(args.mode, args.jobs)
    if args.mode == "counts":
        runner.counts(args.count_dir)
    elif args.mode == "frozen":
        runner.frozen(args.models, args.branch or "primary")
    elif args.mode == "training":
        runner.call(str(ROOT / "verify_training.py"))
        runner.equal(["stats/early_stopping.tsv"])
        print("Verified 147,111 complete validation traces and 46,860 refit durations.")
    elif args.mode == "panel":
        runner.panel()
    elif args.mode == "structure":
        runner.structure(args.gpus or 1)
    elif args.mode in ("residual", "objectives"):
        from refit_adapters import rerun

        if args.mode == "residual":
            interp = args.response_python or ROOT / ".frozen/bin/python"
            if not interp.is_file():
                parser.error(
                    "Set --response-python to the Python executable from env/frozen.txt for GPU fitting."
                )
            # Preserve the venv path even if its executable is a symlink.
            runner.env["VC_RESPONSE_PYTHON"] = str(interp.absolute())
        rerun(runner, args.mode, args.gpus or 1)
    elif args.mode in ["primary", "refit"]:
        runner.primary(args.mode == "refit")
    elif args.mode == "estimates":
        runner.estimates(args.part or list(PARAMETERS["cohorts"]))
    elif args.mode == "analysis":
        replay(runner, args.group or list(GROUPS))
    elif args.mode == "embedding":
        runner.embedding()
    elif args.mode == "workbook":
        runner.workbook()
    else:
        runner.figures(args.figure or PARAMETERS["figures"], args.export)
    print(f"Completed. See {runner.work}.")


if __name__ == "__main__":
    main()
