"""Time-matched calibration for frozen LINCS backbones. Read control expression only."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from vehicle_sensitivity import A, OUT, calibrate, digest, require

RELEASES = {
    "PRnet": "models/PRnet/dataset/Lincs_L1000.h5ad",
    "LDM": "models/Perturbed-GE-LDM/Lincs_L1000.h5ad",
}
N_CONTROLS = {6: 12231, 24: 33125}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def categories(obs, key, idx):
    field = obs[key]
    if isinstance(field, h5py.Group):
        names, codes = field["categories"], field["codes"][:][idx]
    else:
        names, codes = obs["__categories"][key], field[:][idx]
    values, n = np.unique(codes, return_counts=True)
    require(values.min() >= 0, "Missing vehicle metadata")
    return {names.asstr()[int(v)]: int(count) for v, count in zip(values, n)}


def read_controls(source, gene_order, hours):
    """Group contiguous DMSO rows. No mixed expression block enters memory."""
    obs = source["obs"]
    require(list(source["var/_index"].asstr()[:]) == gene_order, "Release gene order changed")
    ix = np.flatnonzero((obs["control"][:] == 1) & (obs["pert_time"][:] == hours))
    require(len(ix) == N_CONTROLS[hours], "LINCS control roster changed")
    checks = dict(
        pert_type="ctl_vehicle",
        pert_iname="DMSO",
        pert_id="DMSO",
        pert_time_unit="h",
        SMILES="CS(=O)C",
    )
    require(
        all(categories(obs, k, ix) == {s: len(ix)} for k, s in checks.items()), "Nonvehicle record"
    )
    require((obs["dose"][:][ix] == 0).all(), "Nonzero normalized dose")
    cells = categories(obs, "cell_id", ix)
    source_x = source["X"]
    require(source_x.shape == (len(obs["control"]), 978), "Unexpected LINCS dimensions")
    x = np.empty((len(ix), 978), dtype=source_x.dtype)
    offset = 0
    for run in np.split(ix, np.flatnonzero(np.diff(ix) != 1) + 1):
        lo, hi = int(run[0]), int(run[-1]) + 1
        require(hi - lo == len(run), "Nonconsecutive vehicle block")
        x[offset : offset + len(run)] = source_x[lo:hi, :]
        offset += len(run)
    require(offset == len(ix) and np.isfinite(x).all(), "Bad control array")
    stats = dict(
        n_vehicle=len(ix),
        hours=hours,
        n_cell_lines=len(cells),
        mcf7_reference_count=cells.get("MCF7", 0),
        heparg_reference_count=cells.get("HepaRG", 0),
        n_selected_nonvehicle=0,
        selection=checks,
        control_rows_sha256=digest(ix.astype("<i8")),
        control_expression_sha256=digest(x),
    )
    return x, stats


def reference(project, order, hours):
    releases = {}
    for k, path in RELEASES.items():
        with h5py.File(project / path, "r") as source:
            controls, stats = read_controls(
                source, order[k.lower() + "_gene_symbol"].to_list(), hours
            )
        del source
        releases[k] = stats
    require(releases["PRnet"] == releases["LDM"], "Reference controls differ across releases")
    qref = np.median(np.sort(controls, axis=1), axis=0)
    prior = np.median(controls, axis=0)
    total = float(np.median(controls.sum(axis=1, dtype=np.float64)))
    require(total > 0 and qref.min() > 0 and prior.min() > 0, "Invalid reference")
    return (
        qref,
        prior,
        total,
        dict(
            **stats,
            prnet_control_target_sum=total,
            separate_models_agree=True,
            quantiles_sha256=digest(qref),
            gene_medians_sha256=digest(prior),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=A.parents[2])
    opt = p.parse_args()
    metadata = json.loads((OUT / "vehicle_sensitivity.json").read_text())
    vehicle = OUT / "vehicle_sensitivity.tsv"
    require(
        sha(vehicle) == metadata["output_sha256"]
        and sha(OUT / "vehicle_sensitivity.py") == metadata["script_sha256"],
        "Rerun vehicle_sensitivity.py",
    )
    require(
        metadata["screening_parents_in_exposure_table"] == 0,
        "Screening parent found in exposure data",
    )
    vehicle_inputs = pd.read_table(vehicle, float_precision="round_trip")
    order = pd.read_table(OUT / "landmark_order.tsv")
    require(
        order.prnet_gene_symbol.equals(vehicle_inputs.gene_symbol)
        and order.same_hgnc_identity.all()
        and order.both_observed.equals(vehicle_inputs.both_observed),
        "Landmark order mismatch",
    )
    settings = json.loads((A / "protocol.json").read_text())["settings"]
    output = vehicle_inputs[["model_gene_index", "gene_symbol", "hgnc_id", "both_observed"]].copy()
    report = dict(
        scope="Duration-matched LINCS controls pooled across cell lines within duration",
        sources=RELEASES,
        script_sha256=sha(Path(__file__)),
        vehicle_input_sha256=sha(vehicle),
        protocol_sha256=sha(A / "protocol.json"),
        h5py=h5py.__version__,
        numpy=np.__version__,
        treated_expression_used=False,
        screening_parents_in_exposure_table=0,
    )
    for cell in ("HepaRG", "MCF7"):
        hours = settings[cell]["hours"]
        values = vehicle_inputs[cell + "_vehicle_linear"].to_numpy()
        mask = order[cell + "_observed"].to_numpy(bool)
        require(
            metadata[cell]["overlapping_exposure_wells"] == 0
            and digest(values[mask]) == metadata[cell]["median_vehicle_sha256"]
            and np.array_equal(np.isfinite(values), mask),
            "Vehicle-only median mismatch",
        )
        qref, prior, total, stats = reference(opt.project, order, hours)
        output[cell + "_vehicle_linear"] = values
        output[cell + "_LINCS_control_gene_median"] = prior.astype(float)
        output[cell + "_LDM"], output[cell + "_PRnet"] = calibrate(values, qref, prior, total)
        if hours == 24:
            require(
                stats["control_expression_sha256"] == metadata["control24_sha256"]["PRnet"]
                and all(
                    np.allclose(
                        output[cell + "_" + model], vehicle_inputs[cell + "_" + model], rtol=1e-12
                    )
                    for model in RELEASES
                ),
                "24 h vehicle reference mismatch",
            )
        report[cell] = dict(
            **stats,
            n_input_fill=int((~mask).sum()),
            n_experimental_controls=metadata[cell]["n_controls"],
        )
        print(cell, hours, stats["n_vehicle"], stats["n_cell_lines"], total)
    path = OUT / "vehicle_primary.tsv"
    output.to_csv(path, sep="\t", index=False, lineterminator="\n")
    report["output_sha256"] = sha(path)
    (OUT / "vehicle_primary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
