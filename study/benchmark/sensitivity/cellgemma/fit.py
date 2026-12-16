"""Nested training for the CellGemma sensitivity. Requires a completed six-rate work tree."""

import argparse
import json
import shutil
import sys
from pathlib import Path

RATES = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3, 3.2e-3, 6.4e-3]
PROTOCOL = Path(__file__).with_name("protocol.md")


def prepare(root, work, previous, base):
    # The parent workflow obtains decoder states and the same activation inputs.
    base.setup(root, work, previous, None)
    path = work / "src/rna_train.py"
    old = path.read_text()
    needle = "[1e-4, 2e-4, 4e-4]"
    assert old.count(needle) == 1
    path.write_text(old.replace(needle, repr(RATES[3:])))
    directory = previous / "rna/main/LoRA"
    records = {}
    prior = list(directory.glob("*/x*/selection.json"))
    assert len(prior) == 55
    for source in prior:
        assert json.loads(source.read_text())["rates"] == RATES[:6]
        for f in sorted(source.parent.glob("cv_*_*_*.json")):
            item = f.relative_to(previous)
            g = work / item
            g.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, g)
            records[item.as_posix()] = base.digest(g)
        assert all(p.name.startswith("cv_") for p in g.parent.iterdir())
    assert len(records) == 2520
    m = work / "setup.json"
    meta = json.loads(m.read_text())
    meta.update(
        new_sha256=base.digest(path),
        followup_protocol=base.digest(PROTOCOL),
        previous_inner_records=records,
        ten_rates=RATES,
    )
    m.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print("Retained 2,520 inner validation histories. No LoRA refits or predictions copied.")


def run():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    init = commands.add_parser("setup")
    fit = commands.add_parser("fit")
    for k in (init, fit):
        k.add_argument("root", type=Path)
        k.add_argument("work", type=Path)
    init.add_argument("previous", type=Path)
    fit.add_argument("--slice", nargs=2, type=int, default=[0, 1])
    args = parser.parse_args()
    root = args.root.resolve()
    work = args.work.resolve()
    sys.path.insert(0, str(root / "sensitivity"))
    import extend as base

    if args.cmd == "setup":
        prepare(root, work, args.previous.resolve(), base)
    else:
        meta = json.loads((work / "setup.json").read_text())
        assert meta["followup_protocol"] == base.digest(PROTOCOL) and meta["ten_rates"] == RATES
        assert len(meta["previous_inner_records"]) == 2520
        for k, h in meta["previous_inner_records"].items():
            assert base.digest(work / k) == h
        base.execute(work, "LoRA", *args.slice, sys.executable)


if __name__ == "__main__":
    run()
