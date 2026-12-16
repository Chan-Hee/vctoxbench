"""Compare every plotted quantity with its archived source."""

from pathlib import Path
import pandas as pd


def compare(original: Path, reproduced: Path):
    files = {p.name for p in original.glob("*.tsv")}
    new = {p.name for p in reproduced.glob("*.tsv")}
    if not files or files != new:
        raise ValueError(f"Panel files differ for {original.name}: {files ^ new}")
    rows = 0
    for name in sorted(files):
        a = pd.read_table(original / name)
        b = pd.read_table(reproduced / name)
        pd.testing.assert_frame_equal(
            a,
            b,
            check_dtype=False,
            rtol=1e-11,
            atol=1e-12,
            check_exact=False,
            obj=f"{original.name}/{name}",
        )
        rows += len(a)
    print(f"Matched {len(files)} tables and {rows:,} rows for {original.name}.")
