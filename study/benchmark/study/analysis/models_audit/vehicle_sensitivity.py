"""Control-only sensitivity inputs. No predictor execution, outcome access or fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
A = OUT.parent


def require(test, description):
    if not test:
        raise ValueError(description)


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def controls_reference(project):
    """Read only control24, never treatment-based archive fields or normalization constants."""
    hashes = {}
    for model in ["LDM", "PRnet"]:
        with np.load(project / f"outputs/models/{model}_reference.npz", allow_pickle=False) as arch:
            controls = arch["control24"]
        require(
            controls.shape == (33125, 978) and np.isfinite(controls).all(), "LINCS controls changed"
        )
        hashes[model] = digest(controls)
    require(len(set(hashes.values())) == 1, "Different control references for the two models")
    qref = np.median(np.sort(controls, axis=1), axis=0)
    prior = np.median(controls, axis=0)
    total = float(np.median(controls.sum(axis=1, dtype=np.float64)))
    require(total > 0 and qref.min() > 0 and prior.min() > 0, "Invalid LINCS reference")
    return (
        qref,
        prior,
        total,
        dict(
            n_controls=len(controls),
            hours=24,
            control24_sha256=hashes,
            prnet_control_target_sum=total,
        ),
    )


def vehicle_vector(cell, cache, mapping, samples):
    """Median per-gene linear abundance over distinct QC-passing vehicle wells."""
    table = pd.read_csv(
        cache / cell / "libraries.tsv",
        sep="\t",
        usecols=["sample_id", "pg_id", "vehicle", "in_panel", "qc", "size_factor", "used"],
    )
    require(table.sample_id.is_unique, "Duplicate well identifier")
    ok = table.vehicle.eq(True) & table.qc.eq(True) & table.used.eq(True)
    v = table.loc[ok].set_index("sample_id")
    require(
        len(v) and v.in_panel.eq(False).all() and v.size_factor.gt(0).all(), "Invalid vehicle QC"
    )
    require(
        set(v.index).isdisjoint(samples.loc[samples.cell.eq(cell), "sample_id"]),
        "Exposure well included",
    )
    observed = mapping[cell + "_observed"].to_numpy(bool)
    gene_index = mapping.loc[observed, cell + "_index"].to_numpy(int)
    roster = pd.read_table(A / f"rna/{cell}_files.tsv")
    genes = pd.read_table(A / f"rna/{cell}_reference.tsv", usecols=["symbol"]).symbol.to_numpy()
    require(len(np.unique(gene_index)) == observed.sum(), "Duplicated landmark")
    ids, matrices = [], []
    for f in roster.itertuples():
        file = cache / "_stage" / cell / f"v1-{f.pg_id:02}-{f.md5}.npz"
        with np.load(file, allow_pickle=False) as raw:
            labels = raw["sample_id"]
            require(np.array_equal(raw["symbols"], genes), "Gene order mismatch")
            eligible = v.loc[v.pg_id.eq(f.pg_id)]
            ix = np.flatnonzero(np.isin(labels, eligible.index))
            require(len(ix) == len(eligible), "Vehicle count mismatch")
            # The source is a mixed GEO count archive. Only vehicle columns enter this matrix.
            counts = raw["counts"][np.ix_(gene_index, ix)].astype(float)
        ids.extend(labels[ix].tolist())
        factors = eligible.loc[labels[ix], "size_factor"].to_numpy()
        matrices.append(counts / factors[None, :])
    require(
        len(ids) == len(set(ids)) == len(v) and set(ids) == set(v.index),
        "Controls missing or repeated",
    )
    signal = np.median(np.concatenate(matrices, axis=1), axis=1)
    require((signal >= 0).all() and np.isfinite(signal).all(), "Invalid control expression")
    result = np.full(len(mapping), np.nan)
    result[observed] = signal
    info = dict(
        n_controls=len(ids),
        control_ids_sha256=hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        n_measured=int(observed.sum()),
        n_input_fill=int((~observed).sum()),
        overlapping_exposure_wells=0,
        median_vehicle_sha256=digest(signal),
    )
    return result, info


def calibrate(raw, qref, prior, total):
    valid = np.isfinite(raw)
    require(valid.sum() >= 969 and len(raw) == len(prior) == len(qref) == 978, "Invalid input mask")
    positions = (rankdata(raw[valid], method="average") - 0.5) / valid.sum()
    grid = (np.arange(len(qref)) + 0.5) / len(qref)
    ldm = prior.astype(float, copy=True)
    ldm[valid] = np.interp(positions, grid, qref)
    prnet = np.log1p(ldm * (total / ldm.sum()))
    require(
        np.isfinite(prnet).all() and np.isclose(np.expm1(prnet).sum(), total),
        "Control scaling failed",
    )
    return ldm, prnet


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=A.parents[2])
    p.add_argument("--cache-rna", type=Path, default=A.parent / "cache_rna")
    opt = p.parse_args()
    samples = pd.read_table(A / "panel/samples.tsv", usecols=["parent_key", "cell", "sample_id"])
    tiers = pd.read_table(A / "checks/tier_eligibility.tsv", usecols=["parent_key", "screening"])
    require(
        set(samples.parent_key).issubset(set(tiers.loc[tiers.screening.eq(0), "parent_key"])),
        "A screening or unidentified parent appears in exposure metadata",
    )
    mapping = pd.read_table(A / "rna/landmark_map.tsv").sort_values("model_gene_index")
    order = pd.read_table(OUT / "landmark_order.tsv")
    require(
        order.prnet_gene_symbol.equals(mapping.gene_symbol) and order.same_hgnc_identity.all(),
        "Landmark mismatch",
    )
    qref, prior, total, stats = controls_reference(opt.project)
    stats.update(
        scope="vehicle-only sensitivity",
        screening_parents_in_exposure_table=0,
        note="LINCS reference is 24 h for both contexts. MCF7 is 6 h. Input normalization is control-only.",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    table = mapping[["model_gene_index", "gene_symbol", "hgnc_id", "both_observed"]].copy()
    table["LINCS_24h_control_gene_median"] = prior
    for cell in ("HepaRG", "MCF7"):
        values, stats[cell] = vehicle_vector(cell, opt.cache_rna, mapping, samples)
        table[cell + "_vehicle_linear"] = values
        table[cell + "_LDM"], table[cell + "_PRnet"] = calibrate(values, qref, prior, total)
    path = OUT / "vehicle_sensitivity.tsv"
    table.to_csv(path, sep="\t", index=False, lineterminator="\n")
    stats["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "vehicle_sensitivity.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(
        {k: stats[k]["n_controls"] for k in ["HepaRG", "MCF7"]}, stats["prnet_control_target_sum"]
    )


if __name__ == "__main__":
    main()
