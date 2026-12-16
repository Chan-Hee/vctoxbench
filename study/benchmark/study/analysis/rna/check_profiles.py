"""Verify prepared profiles and independently re-calculate one condition per cell directly from GEO."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--cache", type=Path, default=ROOT.parent / "cache_rna")
p.add_argument("--project", type=Path, default=ROOT.parents[2])
p.add_argument("--out", type=Path, default=ROOT / "rna")
p.add_argument("--samples", type=Path, default=ROOT / "panel/samples.tsv")
args = p.parse_args()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


hashes = json.loads((args.out / "source_hashes.json").read_text())
require(hashes["panel_samples"] == digest(args.samples), "Panel sample map changed")
mapping = pd.read_table(args.out / "landmark_map.tsv")
genes = pd.read_table(args.out / "common_genes.tsv")
links = pd.read_table(args.samples)
parents = []
for cell, series, short in [("HepaRG", "GSE284321", "heparg"), ("MCF7", "GSE272548", "mcf7")]:
    folder = args.cache / cell
    df = pd.read_table(folder / "profiles.tsv")
    lib = pd.read_table(folder / "libraries.tsv").set_index("sample_id")
    require(np.array_equal(df.row_id, np.arange(len(df))), "Missing or reordered profiles")
    require(df.cell.eq(cell).all(), "Mismatched cell labels")
    key = ["parent_key", "cell", "epa_sample_id", "dtxsid", "dose_level", "dose_uM", "exposure_h"]
    require(not df.duplicated(key).any(), "Duplicated condition")
    valid = lib[lib.used & lib.in_panel]
    require(
        not valid.vehicle.any() and valid.qc.all() and valid.n_controls.ge(2).all(),
        "Treated QC failure",
    )
    panel = links[links.cell.eq(cell)].set_index("sample_id").loc[valid.index]
    grouped = panel.groupby(key).size().sort_index()
    require(
        df.set_index(key).n_replicates.sort_index().equals(grouped.rename("n_replicates")),
        "Replicate group mismatches",
    )
    treated = df.sample_ids.str.split(";").explode()
    require(
        treated.is_unique and set(treated) == set(valid.index), "Duplicate or missing treated wells"
    )
    controls = lib.loc[df.control_ids.str.split(";").explode().unique()]
    require(
        controls.vehicle.all() and controls.qc.all() and not controls.in_panel.any(),
        "Control QC error",
    )
    require(
        set(controls.index) == set(lib.index[lib.vehicle & lib.used]), "Unaccounted vehicle wells"
    )
    accepted = lib[lib.used]
    require(
        accepted.total_counts.ge(100000).all()
        and accepted.detected_probes.ge(5000).all()
        and accepted.size_factor.gt(0).all(),
        "Depth or size factor failure",
    )
    if cell == "MCF7":
        require(accepted.qc_flag.eq("OK").all(), "EPA source flag failure")
    plate = lib.plate_id.to_dict()
    dmsos = {key: set(group.index) for key, group in controls.groupby("plate_id")}
    for row in df.itertuples(index=False):
        plates = row.plate_ids.split(";")
        treated_ids = row.sample_ids.split(";")
        require(
            [plate[s] for s in treated_ids] == plates
            and len(plates) == len(set(plates))
            and len(plates) == row.n_replicates,
            "Incorrect replicate plate map",
        )
        expect = set().union(*(dmsos[p] for p in plates))
        require(
            len(expect) == row.n_control_wells and expect == set(row.control_ids.split(";")),
            "Incorrect matched controls",
        )
    direct = genes.reset_index().set_index("hgnc_id")["index"]
    mask = mapping.both_observed.to_numpy()
    ref = direct.loc[mapping.loc[mask, "hgnc_id"]].to_numpy()
    with np.load(folder / "landmarks.npz", allow_pickle=False) as x:
        require(np.array_equal(df.row_id, x["row_id"]), "Mismatched row indices")
        require(np.array_equal(mapping.gene_symbol, x["genes"]), "Mismatched landmark order")
        require(np.array_equal(mask, x["both_observed"]), "Mismatched gene set")
        observed = x["observed_mask"]
        require(
            (observed == mapping[cell + "_observed"].to_numpy()[None, :]).all(),
            "Mismatched observed masks",
        )
        for var in ["delta", "basal", "basal_linear"]:
            values = x[var]
            require(np.array_equal(np.isfinite(values), observed), "Mask not respected")
            if var == "basal_linear":
                require((values[observed] >= 0).all(), "Negative counts")
                continue
            whole = np.load(folder / f"common_{var}.npy", mmap_mode="r")
            require(whole.shape == (len(df), len(genes)), "Invalid whole-profile shape")
            for start in range(0, len(df), 256):
                part = whole[start : start + 256, :]
                require(np.isfinite(part).all(), "Bad shared profile")
                require(
                    np.array_equal(part[:, ref], values[start : start + 256, mask]),
                    "Landmark mismatch",
                )
    # Check the first condition independently from the raw count archive using float64 operations.
    row = df.iloc[0]
    tr = row.sample_ids.split(";")
    ctrl = row.control_ids.split(";")
    path = args.cache / series / f"{series}_{short}_pg{row.pg_id}_count_data.csv.gz"
    if not path.exists() and cell == "HepaRG":
        path = args.project / "data/finetuning_v13" / series / path.name
    a = pd.read_csv(path, usecols=["probe_id"] + tr + ctrl, index_col="probe_id")
    a = a.groupby(a.index.str.replace(r"_\d+$", "", regex=True)).sum()
    gm = pd.read_table(args.out / f"{cell}_reference.tsv").set_index("symbol").geomean.dropna()
    sf = a.loc[gm.index].div(gm, axis=0).median(axis=0)
    y = np.log2(a.div(sf, axis=1) + 0.5)
    diffs = []
    bs = []
    linear = []
    for sample in tr:
        c = [v for v in ctrl if lib.loc[v, "plate_id"] == lib.loc[sample, "plate_id"]]
        require(len(c) >= 2, "Unmatched controls")
        bs.append(y[c].mean(axis=1))
        linear.append(a[c].div(sf[c], axis=1).mean(axis=1))
        diffs.append(y[sample] - bs[-1])
    real = np.mean(diffs, axis=0)[genes[cell + "_index"]]
    arr = np.load(folder / "common_delta.npy", mmap_mode="r")
    err = np.max(np.abs(real - arr[0]))
    require(err < 1e-5, "Raw-count recomputation mismatch")
    arr = np.load(folder / "common_basal.npy", mmap_mode="r")
    require(
        np.max(abs(arr[0] - np.mean(bs, axis=0)[genes[cell + "_index"]])) < 1e-5,
        "Basal log mismatch",
    )
    with np.load(folder / "landmarks.npz", allow_pickle=False) as x:
        idx = mapping.loc[mapping[cell + "_observed"], cell + "_index"].to_numpy(dtype=int)
        expected = np.mean(linear, axis=0)[idx]
        require(
            np.allclose(x["basal_linear"][0, x["observed_mask"][0]], expected, rtol=1e-5),
            "Basal counts mismatch",
        )
    print(
        f"{cell}: PASS; profiles={len(df)}, structured parents={df.parent_key.nunique()}, max raw reconstruction error={err:.3g}"
    )
    parents.append(set(df.parent_key))
print("Shared parent structures after technical QC:", len(parents[0] & parents[1]))
