"""Challenge held-out assay labels and measured RNA in the nested primary benchmark.

Run with the analysis environment and an extracted, unmodified Online Resource 4.
Each outer fold has its own private copy. The structural fits and virtual profiles
are fixed inputs. This tests the readout, selection and combination stages.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import concurrent.futures


def check_files(root, rel):
    checks = {
        p: sha
        for line in (root / "SHA256SUMS").read_text().splitlines()
        for sha, p in [line.split("  ", 1)]
    }
    for name in rel:
        for p in (root / name).rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            key = p.relative_to(root).as_posix()
            assert key in checks and hashlib.sha256(p.read_bytes()).hexdigest() == checks[key], key


def single_task(t):
    import readout, combine, numpy as np

    fold, context, ep, work, target, changed_m = t
    assert fold in range(1, 6)
    split = readout.Split(context, ep, fold)
    assert split.y[split.test].max() == -1
    # The changed in-memory table is shared by all loaded study modules.
    assert readout.f is combine.f
    n_test = len(split.test)
    assert (readout.f.iloc[split.test].outer_fold == fold).all()
    for part in ("core", "chemical"):
        assert not readout.outpath(split, part).exists()
        readout.run((context, ep, fold, part))
    result = combine.run_stack(((context, ep, fold), "core", work / "scores", False))
    assert not result[2]
    fname = split.key + ".npz"
    prefix = "H" if context == "HepaRG" else "F"
    columns = [
        "Q",
        "QS",
        prefix + "V",
        "Q+" + prefix + "V",
        "QS+" + prefix + "V",
        prefix + "M",
        "Q+" + prefix + "M",
        "QS+" + prefix + "M",
    ]
    with (
        np.load(work / "scores" / fname, allow_pickle=False) as got,
        np.load(target / fname, allow_pickle=False) as ref,
    ):
        assert np.array_equal(got["index"], ref["index"]) and np.array_equal(
            got["index"], split.test
        )
        a = got["pred"][:, [got["columns"].tolist().index(c) for c in columns]]
        b = ref["pred"][:, [ref["columns"].tolist().index(c) for c in columns]]
    error = np.abs(a - b)
    assert np.isfinite(error).all()
    immune = 5 if changed_m else len(columns)
    np.testing.assert_allclose(a[:, :immune], b[:, :immune], rtol=0, atol=2e-11)
    different = (error[:, 5:] > 2e-11).sum(axis=0)
    if changed_m:
        # Positive control. Each of the three scoring rules with measured RNA
        # must change predictions when measured test inputs are replaced.
        assert min(different) > 0, (context, ep, fold, different)
    return dict(
        intervention="labels_and_measured_RNA" if changed_m else "labels_only",
        fold=fold,
        cohort=context,
        endpoint=ep,
        test_rows=n_test,
        unchanged_scores=n_test * immune,
        max_error_invariant=float(np.max(error[:, :immune])),
        changed_M=int(different[0]),
        changed_QM=int(different[1]),
        changed_QSM=int(different[2]),
    )


def worker(root, work, fold, change_m, processes):
    import multiprocessing
    import numpy as np

    sys.path.insert(0, str(work / "src"))
    import base, readout, combine

    assert base.W == work and readout.f is base.f and combine.f is base.f
    original = base.f[base.eps].copy()
    idx = base.f.outer_fold.eq(fold)
    base.f.loc[idx, base.eps] = 1 - original.loc[idx]
    assert base.f[base.eps].isna().equals(original.isna())
    assert base.f.loc[~idx, base.eps].equals(original.loc[~idx])
    for ep in base.eps:
        m = idx & original[ep].notna()
        assert m.any() and (base.f.loc[m, ep] != original.loc[m, ep]).all()
    if change_m:
        for name in ("HM", "FM"):
            p = work / "matrix" / (name + ".npz")
            assert not p.is_symlink()
            with np.load(p, allow_pickle=False) as z:
                ii, x = z["index"], z["x"]
            held = idx.to_numpy()[ii]
            other = x.copy()
            other[held] = -x[held, ::-1]
            assert np.array_equal(other[~held], x[~held])
            assert np.all(np.any(other[held] != x[held], axis=1))
            np.savez(p, index=ii, x=other)
    jobs = [(fold, c, e, work, root / "scores/all", change_m) for c in base.cells for e in base.eps]
    with multiprocessing.get_context("fork").Pool(processes) as pool:
        records = pool.map(single_task, jobs)
    (work / "observed.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        "outer",
        fold,
        "changed RNA",
        change_m,
        "entries",
        sum(r["test_rows"] for r in records),
        flush=True,
    )


def run_pair(root, dest, fold, procs):
    rows = []
    for test in ("labels", "labels_rna"):
        work = dest / f"{test}_{fold}"
        work.mkdir()
        for branch in ("src", "matrix"):
            shutil.copytree(
                root / branch, work / branch, ignore=shutil.ignore_patterns("__pycache__")
            )
        for branch in ("study", "qfit", "design"):
            (work / branch).symlink_to(root / branch, target_is_directory=True)
        for branch in ("outofsample", "scores"):
            (work / branch).mkdir()
        env = dict(os.environ)
        for name in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONOPTIMIZE",
            "W",
            "A",
            "PR",
            "MS",
            "DD",
            "DM",
        ):
            env.pop(name, None)
        env.update(
            MS=str(work / "study"),
            PR=str(work / "upstream"),
            DD=str(work / "design"),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            VC_FROM_ARCHIVE="1",
        )
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            str(root),
            str(work),
            "--internal",
            str(fold),
            "-j",
            str(procs),
        ]
        if test == "labels_rna":
            cmd.append("--change-rna")
        subprocess.run(cmd, cwd=work, env=env, check=True)
        rows.extend(json.loads((work / "observed.json").read_text()))
    return rows


def main(root, dest, workers):
    assert not dest.exists() and workers > 0
    check_files(root, ["src", "matrix", "qfit", "study", "scores/all"])
    dest.mkdir(parents=True)
    all_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, workers)) as executor:
        futures = [
            executor.submit(run_pair, root, dest, i, max(1, workers // 5)) for i in range(1, 6)
        ]
        for future in futures:
            all_records.extend(future.result())
    assert len(all_records) == 120
    for cond in ("labels_only", "labels_and_measured_RNA"):
        rows = [r for r in all_records if r["intervention"] == cond]
        assert sum(r["test_rows"] for r in rows) == 11097
        print(
            cond,
            sum(r["unchanged_scores"] for r in rows),
            "invariant scores, max absolute error",
            max(r["max_error_invariant"] for r in rows),
            "changed measured RNA counts",
            *[sum(r[c] for r in rows) for c in ("changed_M", "changed_QM", "changed_QSM")],
        )
    with (dest / "readouts.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, delimiter="\t", fieldnames=list(all_records[0]))
        w.writeheader()
        w.writerows(all_records)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without optimization so that all checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("-j", type=int, default=5)
    parser.add_argument("--internal", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--change-rna", action="store_true", help=argparse.SUPPRESS)
    p = parser.parse_args()
    a, b = p.archive.resolve(), p.work.resolve()
    if p.internal:
        assert b == Path.cwd() and b.name in (
            "labels_" + str(p.internal),
            "labels_rna_" + str(p.internal),
        )
        worker(a, b, p.internal, p.change_rna, p.j)
    else:
        main(a, b, p.j)
