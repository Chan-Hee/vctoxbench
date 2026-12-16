"""Recover the training trajectories before running a fixed assay readout."""

import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from fit import RATES


def load(path):
    return json.loads(path.read_text())


def export_training(root, work, dest):
    from extend import digest

    setup = load(work / "setup.json")
    prior = setup["previous_inner_records"]
    assert len(prior) == 2520
    assert setup["followup_protocol"] == digest(Path(__file__).with_name("protocol.md"))
    settings = load(root / "src/protocol.json")["fit"]
    traces = []
    offset = [0]
    losses = []
    new_losses = 0
    paths = sorted((work / "rna/main/LoRA").glob("*/x*/selection.json"))
    assert len(paths) == 55
    for path in paths:
        meta = load(path)
        assert meta["name"] == "LoRA" and not meta["perm"] and meta["rates"] == RATES
        assert len(meta["refits"]) == 3 and not meta["n_capped"]
        key = path.parent.name
        assert (
            key == "x" + "".join(map(str, meta["ex"]))
            and str(meta["outer"]) == path.parent.parent.name
        )
        selected = meta["selected"]
        for f in sorted(path.parent.glob("cv_*.json")) + [path]:
            if f == path:
                batch = meta["refits"]
                idx, j = selected, 0
                assert [r["seed"] for r in batch] == [101, 202, 303]
            else:
                _, idx, j, seed = f.stem.split("_")
                idx, j = int(idx), int(j)
                batch = [load(f)]
                assert batch[0]["seed"] == int(seed)
                rel = f.relative_to(work).as_posix()
                assert (rel in prior) == (idx < 6)
                if rel in prior:
                    assert digest(f) == prior[rel]
            for r in batch:
                assert RATES[idx] == r["lr"]
                e = dict(
                    family="response",
                    model="LoRA",
                    cohort="paired",
                    endpoint="RNA",
                    outer=meta["outer"],
                    partition=key,
                    validation=j,
                    seed=r["seed"],
                    lr=r["lr"],
                    rate_index=idx,
                    selected_rate_index=selected,
                    selected_rate=int(idx == selected),
                    n=r["train_n"],
                    n_val=r["val_n"],
                    status=r["mode"],
                    epochs_completed=r["actual"],
                    best_epoch=r["epoch"],
                    last_reset=None,
                    loss=r["best_loss"],
                    restored=r["restored"],
                    restore_error=None,
                )
                if j == 0:
                    assert r["mode"] == "refit" and r["tr_hash"] == meta["tr_hash"]
                else:
                    assert r["mode"] == "patience"
                    vals = [z[2] for z in r["history"]]
                    assert len(vals) == r["actual"] + 1 and np.isfinite(vals).all()
                    e.update(
                        last_reset=r["actual"] - settings["patience"],
                        restore_error=abs(min(vals) - r["restored"]),
                    )
                    losses.extend(vals)
                    if idx >= 6:
                        new_losses += len(vals)
                offset.append(len(losses))
                traces.append(e)
    t = pd.DataFrame(traces)
    assert int(t.validation.gt(0).sum()) == 4200 and t.validation.eq(0).sum() == 165
    out = dest / "validation"
    (out / "curves").mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "curves/response.npz", validation=np.asarray(losses), offset=np.asarray(offset)
    )
    t.to_csv(
        out / "training_response.tsv.gz",
        index=False,
        sep="\t",
        compression=dict(method="gzip", compresslevel=7, mtime=1),
    )
    print("55 partitions, 4,200 validation fits, 165 refits.", new_losses, "new validation losses.")
    sys.path.insert(0, str(root))
    import verify_training as vt

    vt.ROOT = dest
    print(vt.inspect("response", settings), flush=True)


def score(root, work, dest, jobs, control):
    import rescore

    rescore.UPDATE = {"LoRA": "CG"}
    rescore.configure(work)
    import readout as rd

    assert len(list((work / "rna/main/LoRA").glob("*/x*/selection.json"))) == 55
    cases = list(itertools.product(rd.cells, rd.eps, range(1, 6)))
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=9) as pool:
        probabilities = pd.concat(
            pool.map(rescore.fit, [(e, root, False) for e in cases]), ignore_index=True
        )
        profiles = pd.concat(
            pool.map(rescore.profiles, [(c, "LoRA", root, False) for c in rd.cells]),
            ignore_index=True,
        )
    for fn, d, n, columns in [
        ("test_probabilities", probabilities, 11097, ["parent_key", "cell", "endpoint"]),
        ("profile_agreement", profiles, 2780, ["parent_key", "cell"]),
    ]:
        assert len(d) == n and not d.duplicated(columns).any()
        file = fn + ".tsv.gz"
        if control:
            initial = pd.read_table(root / "sensitivity" / file, float_precision="round_trip")
            if fn == "profile_agreement":
                initial = initial[initial.branch == "LoRA"]
            pd.testing.assert_frame_equal(
                d, initial[d.columns].reset_index(drop=True), check_exact=True
            )
        rescore.export(d, dest / file)
    print(
        "Matched structure and decoder controls for 60 tasks. Scored 11,097 test records and 2,780 profiles."
    )
    if control:
        print("All six-rate scores matched exactly.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "records"):
        p.add_argument(key, type=Path)
    p.add_argument("--six-rate-control", action="store_true")
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    root, work, dest = a.root.resolve(), a.work.resolve(), a.records.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    assert (work / "src").is_dir() and (root / "sensitivity").is_dir()
    sys.path.insert(0, str(root / "sensitivity"))
    if not a.six_rate_control:
        export_training(root, work, dest)
    score(root, work, dest, a.j, a.six_rate_control)
