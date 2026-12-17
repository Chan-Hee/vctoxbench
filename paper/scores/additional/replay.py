"""Recompute the supplementary score analyses in a temporary directory and compare all outputs."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import pandas as pd

here = Path(__file__).resolve().parent
src = here / "results"
with TemporaryDirectory(prefix="VCtoxBench-") as td:
    tmp = Path(td)
    env = os.environ.copy()
    for lib in ["MKL", "NUMEXPR", "OPENBLAS", "NUMBA", "OMP"]:
        env[lib + "_NUM_THREADS"] = "1"
    env["NUMBA_CACHE_DIR"] = str(tmp / "cache")
    for p in src.glob("*.gz"):
        copyfile(p, tmp / p.name)
    for name in ("contrasts", "dose_effects", "evidence", "pair_contrasts"):
        cmd = [sys.executable, "-B", str(here / "code" / (name + ".py")), str(tmp)]
        if name == "pair_contrasts":
            cmd.append(str(here.parent / "figures/Fig4/a_adjacent.tsv"))
        print("Running", name, flush=True)
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
    assert {p.name for p in tmp.glob("*.tsv")} == {p.name for p in src.glob("*.tsv")}
    rows = 0
    for p in sorted(src.glob("*.tsv")):
        old = pd.read_table(p, float_precision="round_trip")
        new = pd.read_table(tmp / p.name, float_precision="round_trip")
        pd.testing.assert_frame_equal(old, new, rtol=0, atol=1e-11)
        print(p.name, len(new), "rows agree")
        rows += len(new)
    print("Verified", rows, "rows across all regenerated tables.")
    subprocess.run(
        [sys.executable, "-B", str(here / "code/check_scores.py"), "--results", str(tmp)],
        env=env,
        check=True,
    )
