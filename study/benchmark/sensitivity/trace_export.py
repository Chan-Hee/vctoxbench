"""Export the expanded learning-rate comparison for a portable independent check."""

import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from extend import BRANCHES


def export(root, work, out):
    out.mkdir(parents=True, exist_ok=True)
    base = root / "validation"
    experiment = json.loads((work / "setup.json").read_text())
    prior = experiment["previous_inner_records"]
    settings = json.loads((root / "src/protocol.json").read_text())["fit"]
    study = pd.read_table(base / "training_response.tsv.gz", float_precision="round_trip")
    key = ["model", "outer", "partition", "rate_index", "validation", "seed"]
    reference = (
        study.loc[study.model.isin(BRANCHES) & (study.validation > 0)].reset_index().set_index(key)
    )
    assert len(reference) == 6669 and reference.index.is_unique
    with np.load(base / "curves/response.npz") as curves:
        off, loss = curves["offset"], curves["validation"]
    rows = []
    offsets = [0]
    losses = []
    selections = []
    for name in BRANCHES:
        paths = sorted((work / "rna/main" / name).glob("*/x*/selection.json"))
        assert len(paths) == 55, (name, len(paths))
        for path in paths:
            meta = json.loads(path.read_text())
            o = meta["outer"]
            partition = path.parent.name
            assert partition == "x" + "".join(map(str, meta["ex"]))
            assert not meta["n_capped"] and not meta["perm"] and meta["name"] == name
            rates = meta["rates"]
            selected = meta["selected"]
            selections.append(
                {
                    "model": name,
                    "outer": o,
                    "partition": partition,
                    "count": len(rates),
                    "winner": selected,
                    "winning_rate": rates[selected],
                    "minimum_loss": meta["mse"][selected],
                    "seed_101": meta["refit_epochs"][0],
                    "seed_202": meta["refit_epochs"][1],
                    "seed_303": meta["refit_epochs"][2],
                }
            )
            for v in sorted(path.parent.glob("cv_*_*.json")) + [path]:
                refit = v == path
                if refit:
                    parts = meta["refits"]
                    ri, block = selected, 0
                else:
                    parts = [json.loads(v.read_text())]
                    _, ri, block, seed = v.stem.split("_")
                    ri, block = int(ri), int(block)
                    assert int(seed) == parts[0]["seed"]
                for part in parts:
                    assert rates[ri] == part["lr"]
                    code = (name, o, partition, ri, block, part["seed"])
                    old = code in reference.index
                    row = dict(zip(key, code))
                    row.update(
                        family="response",
                        cohort="paired",
                        endpoint="RNA",
                        selected_rate_index=selected,
                        selected_rate=int(ri == selected),
                        lr=rates[ri],
                        n=part["train_n"],
                        n_val=part["val_n"],
                        status=part["mode"],
                        epochs_completed=part["actual"],
                        best_epoch=part["epoch"],
                        in_base_grid=int(old),
                        loss=part["best_loss"],
                        restored=part["restored"],
                        restore_error=None,
                        last_reset=None,
                    )
                    if refit:
                        assert part["mode"] == "refit" and part["tr_hash"] == meta["tr_hash"]
                    else:
                        vals = [a[2] for a in part["history"]]
                        assert len(vals) == part["actual"] + 1 and part["mode"] == "patience"
                        if old:
                            i = int(reference.loc[code, "index"])
                            np.testing.assert_array_equal(vals, loss[off[i] : off[i + 1]])
                            assert part["lr"] == study.loc[i, "lr"]
                            if prior:
                                assert (
                                    hashlib.sha256(v.read_bytes()).hexdigest()
                                    == prior[v.relative_to(work).as_posix()]
                                )
                        losses.extend(vals)
                        row.update(
                            restore_error=abs(part["best_loss"] - part["restored"]),
                            last_reset=part["actual"] - settings["patience"],
                        )
                    offsets.append(len(losses))
                    rows.append(row)
    d = pd.DataFrame(rows)
    assert not d.duplicated(key).any() and d.in_base_grid.sum() == 6669
    assert (d.status == "refit").sum() == 660
    k = out / "validation"
    (k / "curves").mkdir(parents=True, exist_ok=True)
    d.to_csv(
        k / "training_response.tsv.gz",
        sep="\t",
        index=False,
        compression=dict(method="gzip", compresslevel=7, mtime=1),
    )
    np.savez_compressed(
        k / "curves/response.npz", offset=np.asarray(offsets), validation=np.asarray(losses)
    )
    pd.DataFrame(selections).to_csv(k / "refits.tsv", sep="\t", index=False)
    print(
        "Model partitions, new validation fits, seed-specific refits and loss observations including original rates",
        len(selections),
        int(((d.status == "patience") & (d.in_base_grid == 0)).sum()),
        int((d.status == "refit").sum()),
        len(losses),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "work", "output"):
        parser.add_argument(k, type=Path)
    p = parser.parse_args()
    export(p.archive.resolve(), p.work.resolve(), p.output.resolve())
