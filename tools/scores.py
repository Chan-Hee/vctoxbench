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
EXPECTED = "f2ac594a93b16c232af3e46d754bd3c12f26f3255bb43c8400d57cd8382662eb"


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
            if hashlib.file_digest(stream, "sha256").hexdigest() != EXPECTED:
                parser.error("Use the unmodified VCtoxBench_data.zip for this edition")
            stream.seek(0)
            with ZipFile(stream) as archive:
                archive.extractall(tmp)
        src = PAPER / "scores"
        scripts = {p.relative_to(src) for p in src.rglob("*.py")}
        if scripts != {p.relative_to(root) for p in root.rglob("*.py")}:
            raise ValueError("Score script inventory differs")
        for name in scripts:
            if (src / name).read_bytes() != (root / name).read_bytes():
                raise ValueError(f"Score code mismatch: {name}")
            shutil.copyfile(src / name, root / name)

        def run(script, *inputs):
            print(f"Checking {script.name}", flush=True)
            subprocess.run([sys.executable, "-B", script, *inputs], cwd=root,
                           env=dict(os.environ, NEWD=str(root)), check=True)

        run(root / "check.py")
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
