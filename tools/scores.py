"""Verify the article from the companion score archive, without refitting models."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

PAPER = Path(__file__).resolve().parents[1] / "paper"
PUBLIC = "81bc4a518547fa3dcf3491d5340cc3846c508e7d2d49095cd51961ca3fc82221"
LEGACY = "f2ac594a93b16c232af3e46d754bd3c12f26f3255bb43c8400d57cd8382662eb"


def choices(root, destination):
    """Export Supplementary Table S6A from the verified inner-fold choices."""
    with (root / "figures/Fig2/b_selection.tsv").open() as src, destination.open("x") as dst:
        rows = list(csv.DictReader(src, delimiter="\t"))
        assert len(rows) == 60
        writer = csv.writer(dst, delimiter="\t", lineterminator="\n")
        writer.writerow(["screen", "assay", "fold", "structural", "selected"])
        for row in rows:
            writer.writerow([row[key] for key in ("setting", "assay", "outer", "structural", "selected")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--quick", action="store_true", help="Skip the two supplementary replays")
    parser.add_argument("--output", type=Path, help="New directory for verified selection tables")
    args = parser.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Run with assertions enabled")
    with TemporaryDirectory(prefix="vctoxbench-") as tmp:
        root = Path(tmp) / "VCtoxBench"
        with args.archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest not in (PUBLIC, LEGACY):
                parser.error("Use the unmodified VCtoxBench_scores_v1.0.zip or legacy VCtoxBench_data.zip")
            stream.seek(0)
            with ZipFile(stream) as archive:
                archive.extractall(tmp)
        src = PAPER / "scores"
        scripts = {p.relative_to(src): p for p in src.rglob("*.py")}
        if digest == PUBLIC:
            # Only the public bundle also includes its own standalone runner and checks.
            for name in ("results_check", "check_data", "check_figure4_controls", "verify5c",
                         "verify_5_6", "verify_new", "verify_fig3", "selection_check"):
                key = Path("checks", name + ".py")
                scripts[key] = PAPER / key
            scripts[Path("paired/verify_primary.py")] = PAPER / "checks/verify_primary.py"
        expected = set(scripts)
        if digest == PUBLIC:
            expected.add(Path("run_replay.py"))
        if expected != {p.relative_to(root) for p in root.rglob("*.py")}:
            raise ValueError("Score script inventory differs")
        for name, path in scripts.items():
            if path.read_bytes() != (root / name).read_bytes():
                raise ValueError(f"Score code mismatch: {name}")

        def run(script, *inputs):
            print(f"Checking {script.name}", flush=True)
            subprocess.run([sys.executable, "-B", script, *inputs], cwd=root,
                           env=dict(os.environ, NEWD=str(root)), check=True)

        run(root / "check.py")
        run(PAPER / "checks/verify_primary.py", root)
        for check in ("results_check", "check_data", "check_figure4_controls",
                      "verify5c", "verify_5_6", "verify_new"):
            run(PAPER / "checks" / (check + ".py"), root)
        run(PAPER / "checks/verify_fig3.py", root / "figures/Fig3")
        out = Path(tmp) / "selections"
        run(PAPER / "checks/selection_check.py", root, out)
        choices(root, out / "matched_choices.tsv")
        if not args.quick:
            for group in ("additional", "revision"):
                run(root / group / "replay.py")
        if args.output:
            shutil.copytree(out, args.output)
        print("Score checks passed")


if __name__ == "__main__":
    main()
