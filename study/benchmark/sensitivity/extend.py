"""Post hoc sensitivity to a wider learning-rate grid, using identical partitions.

The input directory supplies study-specific upstream activation caches. If available,
it can also provide the original inner validation logs. Only per-rate inner logs
are reusable. Every final model is fitted again.
"""

from __future__ import annotations
from pathlib import Path
import hashlib, argparse, shutil, subprocess, os, json, sys

PROJECTION = ["PR", "LDM", "DIC"]
BRANCHES = ["Tune" + x for x in PROJECTION] + ["LoRA"]
HOOK = "    best = int(np.argmin(perf))"
ADDITION = """    # Additional upper rates specified in sensitivity/protocol.md.
    if name in ("TunePR", "TuneLDM", "TuneDIC", "LoRA"):
        upper = [1e-4, 2e-4, 4e-4] if name == "LoRA" else [0.0027, 0.0081, 0.0243]
        for value in upper:
            if any(abs(value - prev) <= 1.0e-12 for prev in rates):
                continue
            rates.append(value)
            cv(value, len(rates) - 1)
"""


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def setup(root, work, assets, previous):
    assert not work.exists()
    work.mkdir(parents=True)
    manifest = {
        key: sha
        for line in (root / "SHA256SUMS").read_text().splitlines()
        for sha, key in [line.split("  ", 1)]
    }
    for d in ("src", "study"):
        shutil.copytree(root / d, work / d, ignore=shutil.ignore_patterns("__pycache__"))
        for f in (work / d).rglob("*"):
            if f.is_file():
                assert digest(f) == manifest[f.relative_to(work).as_posix()]
    for d in ("matrix", "qfit"):
        (work / d).symlink_to(root / d, target_is_directory=True)
    for d in (
        "validation",
        "rna/main",
        "profiles/cell",
        "profiles/native_ft",
        "logs",
        "outofsample",
        "scores",
        "stats",
    ):
        (work / d).mkdir(parents=True)
    inputs = ["profiles/cell/collated.npz", "profiles/cell/frozen_suffix.safetensors"]
    inputs += [
        "profiles/native_ft/" + c + "_" + m + ".npz"
        for c in ("HepaRG", "MCF7")
        for m in ("PRnet", "Perturbed-GE-LDM", "DeepICER")
    ]
    fixed = {}
    for rel in inputs:
        origin = (assets / rel).resolve(strict=True)
        fixed[rel] = digest(origin)
        (work / rel).symlink_to(origin)
    # No response output from any update is available to this job.
    cg = assets / "rna/main/CellGemma"
    if cg.is_dir():
        (work / "rna/main/CellGemma").symlink_to(cg.resolve(), target_is_directory=True)
    h = {}
    if previous:
        for branch in BRANCHES:
            directory = previous / "rna/main" / branch
            for f in directory.glob("*/x*/cv_*_*_*.json"):
                rel = f.relative_to(previous)
                g = work / rel
                g.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, g)
                h[rel.as_posix()] = digest(g)
            assert len(list((work / "rna/main" / branch).glob("*/x*/selection.json"))) == 0
        assert len(h) == 1680 + 1680 + 1671 + 1638, len(h)
    code = work / "src/rna_train.py"
    old = code.read_text()
    assert old.count(HOOK) == 1
    code.write_text(old.replace(HOOK, ADDITION + HOOK))
    meta = dict(
        protocol_sha256=digest(Path(__file__).with_name("protocol.md")),
        old_sha256=manifest["src/rna_train.py"],
        new_sha256=digest(code),
        fixed_inputs=fixed,
        previous_inner_records=h,
    )
    (work / "setup.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    print("Fresh setup.", len(h), "original inner validation histories reused.", flush=True)


def execute(work, mode, part, n_parts, compute):
    assert mode in ["CellGemma", *BRANCHES] and 0 <= part < n_parts
    meta = json.loads((work / "setup.json").read_text())
    assert meta["new_sha256"] == digest(work / "src/rna_train.py")
    assert meta["protocol_sha256"] == digest(Path(__file__).with_name("protocol.md"))
    env = os.environ.copy()
    for k in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONOPTIMIZE",
        "A",
        "DD",
        "PB",
        "PT",
        "PD",
        "DM",
        "PY",
    ):
        env.pop(k, None)
    env.update(
        MS=str(work / "study"),
        PR=str(work / "upstream"),
        W=str(work),
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if mode == "CellGemma":
        assert not (work / "rna/main/CellGemma").is_symlink()
    if mode == "LoRA":
        assert len(list((work / "rna/main/CellGemma").glob("*/x*/selection.json"))) == 55
    args = (
        ["src/rna_train.py", mode]
        if mode in ("CellGemma", "LoRA")
        else ["src/native_ft.py", mode.removeprefix("Tune")]
    )
    subprocess.run(
        [compute, "-u", *args, "--slice", str(part), str(n_parts)], env=env, cwd=work, check=True
    )
    outputs = list((work / "rna/main" / mode).glob("*/x*/selection.json"))
    print(mode, part, n_parts, "completed.", len(outputs), "selections written so far.", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization.")
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="operation", required=True)
    a = subs.add_parser("setup")
    for key in ("archive", "work", "features"):
        a.add_argument(key, type=Path)
    a.add_argument("--prior", type=Path)
    b = subs.add_parser("fit")
    b.add_argument("work", type=Path)
    b.add_argument("branch", choices=[*BRANCHES, "CellGemma"])
    b.add_argument("--slice", nargs=2, type=int, default=[0, 1], metavar=("INDEX", "PARTS"))
    b.add_argument("--python", default=sys.executable)
    p = parser.parse_args()
    if p.operation == "setup":
        setup(
            p.archive.resolve(),
            p.work.resolve(),
            p.features.resolve(),
            p.prior.resolve() if p.prior else None,
        )
    else:
        execute(p.work.resolve(), p.branch, *p.slice, p.python)
