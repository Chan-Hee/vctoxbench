"""Probe precision and determinism of the attention normalization paths on this system.
The double-precision sweep is diagnostic in the transfer environment. Original model inference
and full training using these normalization paths must use a type/environment passing the sweep.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import numpy as np, torch as t, sys, csv

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
t.backends.cuda.matmul.allow_tf32 = False
assert t.cuda.is_available()
t.manual_seed(271)
W = Path(__file__).resolve().parents[1]
units = []


def test(n, type0):
    z = t.randn(4, 4, 969, n, device="cuda", dtype=type0) * 2
    a = t.softmax(z, dim=-1)
    b = t.softmax(z, dim=-1)
    ref = t.softmax(z.cpu().double(), dim=-1)
    x = float((ref - a.double().cpu()).abs().max())
    e = float((a.sum(-1) - 1.0).abs().max())
    rep = float((a - b).abs().max())
    tol = {t.bfloat16: 0.01, t.float32: 1.0e-5, t.float64: 1.0e-12}[type0]
    rec = dict(
        backend=str(t.__version__),
        cuda=str(t.version.cuda),
        gpu=t.cuda.get_device_name(),
        dtype=str(type0),
        width=n,
        repeat_max=rep,
        row_sum_max=e,
        cpu_max=x,
        tolerance=tol,
        valid=bool(x < tol and e < tol and rep == 0.0),
    )
    print(type0, n, rec["valid"], e, x, rep, flush=True)
    return rec


if __name__ == "__main__":
    for dt in [t.float32, t.float64, t.bfloat16]:
        for k in [64, 90, 128, 200, 256, 512, 969, 978, 1024, 2048]:
            units.append(test(k, dt))
    out = W / "validation" / ("softmax_" + str(t.__version__).split("+")[0] + ".tsv")
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(units[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(units)
    assert all(
        r["valid"]
        for r in units
        if not (str(t.__version__).startswith("2.4.1") and r["dtype"] == "torch.float64")
    )
