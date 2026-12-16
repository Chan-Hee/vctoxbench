"""Auditable full GSE296254 paired RNA preparation; no outcome labels or calibration.

Run with models/.venv/bin/python. Raw means uncalibrated count space: single-symbol
probe sums, divided by sample median ratios against a vehicle-only reference.
Unmeasured landmarks remain NaN and are never training targets.
"""

from __future__ import annotations
import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/panel24"
OUT = ROOT / "outputs/finetuning_v13/GSE296254"
CACHE = ROOT / "data/finetuning_v13/GSE296254_pubchem"
RDLogger.DisableLog("rdApp.warning")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def mol_identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("unparseable authoritative SMILES")
    parent = rdMolStandardize.FragmentParent(mol)
    parent_smiles = Chem.MolToSmiles(parent, isomericSmiles=True, canonical=True)
    full = Chem.MolToInchiKey(parent)
    return dict(
        smiles=parent_smiles,
        full_inchikey=full,
        compound_structure_key=full.split("-")[0],
        source_rdkit_inchikey=Chem.MolToInchiKey(mol),
        fragment_parent_changed=Chem.MolToSmiles(mol, isomericSmiles=True) != parent_smiles,
    )


def resolve_structure(item):
    cid, names = item
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + cid
        + "/property/InChIKey,IsomericSMILES/JSON"
    )
    old = SOURCE / "pubchem" / (cid + ".json")
    path = old if old.exists() else CACHE / (cid + ".json")
    if not path.exists():
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=35)
                if response.status_code in (200, 404):
                    path.write_text(response.text)
                    break
            except requests.RequestException:
                pass
            time.sleep(1 + attempt)
        time.sleep(0.3)
    row = dict(
        compound_id=cid,
        compound_name="; ".join(sorted(set(names))),
        structure_source_url=url,
        structure_status="unresolved_exact_DTXSID",
        source_file=str(path.relative_to(ROOT)) if path.exists() else "",
        source_sha256=sha(path) if path.exists() else "",
    )
    if not path.exists():
        return row
    data = json.loads(path.read_text()).get("PropertyTable", {}).get("Properties", [])
    keys = set(x.get("InChIKey") for x in data)
    if len(keys) > 1:
        row["structure_status"] = "ambiguous_multiple_authoritative_structures"
        row["ambiguous_inchikeys"] = ";".join(sorted(keys))
        return row
    if len(keys) != 1 or not data:
        return row
    d = data[0]
    smiles = d.get("SMILES", d.get("IsomericSMILES"))
    row.update(source_inchikey=d["InChIKey"], source_smiles=smiles, pubchem_CID=d["CID"])
    try:
        row.update(mol_identity(smiles))
        if row["source_rdkit_inchikey"] != row["source_inchikey"]:
            row["structure_status"] = "source_inchikey_RDKit_mismatch"
        else:
            row["structure_status"] = "exact_DTXSID_unique_structure"
    except Exception as e:
        row["structure_status"] = "structure_parse_failure_" + type(e).__name__
    return row


def evaluation_identities():
    rows = []
    for cohort, rel in [
        ("reference12", "outputs/reference_predictions_v10/inputs/conditions.tsv"),
        ("FDA16", "outputs/fda_predictions_v12/inputs/conditions.tsv"),
    ]:
        df = pd.read_csv(ROOT / rel, sep="\t")
        if "structure_variant" in df:
            df = df[df.structure_variant.eq("primary")]
        for r in df.drop_duplicates("chemical").to_dict("records"):
            ident = mol_identity(r["smiles"])
            rows.append(
                dict(
                    evaluation_cohort=cohort,
                    evaluation_compound=r["chemical"],
                    evaluation_name=r["compound_name"],
                    evaluation_time_h=r["time_h"],
                    **ident,
                )
            )
    return pd.DataFrame(rows)


def prepare_structures(meta):
    chems = meta[meta.treatment.isin(["test sample", "reference chemical"])]
    items = [(cid, c.compound_name.tolist()) for cid, c in chems.groupby("compound_id")]
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(resolve_structure, items))
    structures = pd.DataFrame(rows)
    evals = evaluation_identities()
    evals.to_csv(OUT / "evaluation_structure_identities.tsv", sep="\t", index=False)
    fullmap = evals.groupby("full_inchikey").evaluation_compound.agg(";".join).to_dict()
    connmap = evals.groupby("compound_structure_key").evaluation_compound.agg(";".join).to_dict()
    structures["evaluation_full_structure_matches"] = structures.full_inchikey.map(fullmap).fillna(
        ""
    )
    structures["evaluation_connectivity_matches"] = structures.compound_structure_key.map(
        connmap
    ).fillna("")
    structures["evaluation_overlap_protocol_note"] = np.where(
        structures.evaluation_connectivity_matches.ne(""),
        "Chemical identity overlap only; GSE296254 is 24h single exposure. Reference12 RNA is 52h repeated dosing; FDA has no measured RNA.",
        "",
    )
    structures.to_csv(OUT / "compound_structure_audit.tsv", sep="\t", index=False)
    print("Structures:", structures.structure_status.value_counts().to_dict(), flush=True)
    print(
        "Evaluation identity overlaps:",
        structures[structures.evaluation_connectivity_matches.ne("")][
            ["compound_id", "compound_name", "evaluation_connectivity_matches"]
        ].to_dict("records"),
        flush=True,
    )
    return structures


def audit_evaluation_identity_aliases(meta, structures):
    """CAS/authoritative identifier audit complements representation-dependent keys."""
    master = ROOT / "outputs/finetuning_v13/evaluation28_structures_only.tsv"
    if not master.exists():
        return
    ev = pd.read_csv(master, sep="\t").fillna("")
    cache = CACHE / "evaluation_identity_aliases"
    cache.mkdir(exist_ok=True)
    queries = []
    for r in ev.to_dict("records"):
        if r["CAS"]:
            queries.append(
                (
                    r["chemical"],
                    r["CAS"],
                    "CAS",
                    f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{r['CAS']}/synonyms/JSON",
                )
            )
        elif "/compound/" in r["source"]:
            cid = r["source"].rsplit("/", 1)[-1]
            queries.append(
                (
                    r["chemical"],
                    cid,
                    "source_PubChem_CID",
                    f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON",
                )
            )
        if r["chemical"] == "CP":
            # The study reagent is monohydrate; comparison uses the parent molecule.
            queries.append(
                (
                    "CP",
                    "50-18-0",
                    "known_anhydrous_CAS_counterpart",
                    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/50-18-0/synonyms/JSON",
                )
            )
    metadata_ids = set(meta.compound_id)

    def fetch(item):
        chemical, identifier, basis, url = item
        path = cache / f"{chemical}__{identifier}.json"
        if not path.exists():
            for attempt in range(3):
                try:
                    response = requests.get(url, timeout=25)
                    if response.status_code in (200, 404):
                        path.write_text(response.text)
                        break
                except requests.RequestException:
                    pass
                time.sleep(1 + attempt)
        records = (
            json.loads(path.read_text()).get("InformationList", {}).get("Information", [])
            if path.exists()
            else []
        )
        syn = set(s for d in records for s in d.get("Synonym", []))
        dtx = sorted(s for s in syn if re.fullmatch(r"DTXSID\d+", s))
        matches = sorted(metadata_ids & set(dtx))
        return dict(
            evaluation_compound=chemical,
            queried_identifier=identifier,
            query_basis=basis,
            source_url=url,
            source_file=str(path.relative_to(ROOT)) if path.exists() else "",
            source_sha256=sha(path) if path.exists() else "",
            response_available=bool(records),
            authoritative_DTXSIDs=";".join(dtx),
            matched_GSE296254_DTXSIDs=";".join(matches),
            PubChem_CIDs=";".join(str(d["CID"]) for d in records),
        )

    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(fetch, queries))
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / "evaluation_CAS_identifier_overlap_audit.tsv", sep="\t", index=False)
    aliases = {}
    for r in rows:
        for cid in r["matched_GSE296254_DTXSIDs"].split(";"):
            if cid:
                aliases.setdefault(cid, set()).add(r["evaluation_compound"])
    structures["evaluation_authoritative_identifier_matches"] = structures.compound_id.map(
        {k: ";".join(sorted(v)) for k, v in aliases.items()}
    ).fillna("")
    structures["evaluation_any_verified_matches"] = structures.apply(
        lambda r: ";".join(
            sorted(
                set(filter(None, str(r["evaluation_connectivity_matches"]).split(";")))
                | set(filter(None, r["evaluation_authoritative_identifier_matches"].split(";")))
            )
        ),
        axis=1,
    )
    structures.to_csv(OUT / "compound_structure_audit.tsv", sep="\t", index=False)
    return structures


def prepare_arrays(meta, structures):
    mapping = pd.read_csv(SOURCE / "gene_map.tsv", sep="\t")
    lm = pd.read_csv(SOURCE / "landmark_mapping.tsv", sep="\t")
    mapping = mapping[mapping.mapping_unique_symbol].copy()
    genes = sorted(mapping.gene.unique())
    gidx = {g: i for i, g in enumerate(genes)}
    p2g = mapping.set_index("probe_id").gene.to_dict()
    source = SOURCE / "GSE296254_tox21-counts-1.tsv.gz"
    with gzip.open(source, "rt") as f:
        sample_ids = next(f).rstrip().split("\t")[3:]
        assert len(set(sample_ids)) == len(sample_ids) == len(meta)
        assert set(sample_ids) == set(meta.sample_id)
        counts = np.zeros((len(genes), len(sample_ids)), dtype=np.int32)
        total = np.zeros(len(sample_ids), dtype=np.int64)
        detected = np.zeros(len(sample_ids), dtype=np.int32)
        probes_ge10 = np.zeros(len(sample_ids), dtype=np.int32)
        nprobes = 0
        for line in f:
            entrez, probe, gene, values = line.rstrip().split("\t", 3)
            vals = np.fromstring(values, sep="\t", dtype=np.int32)
            assert len(vals) == len(sample_ids) and (vals >= 0).all()
            total += vals
            detected += vals > 0
            probes_ge10 += vals >= 10
            if probe in p2g:
                assert p2g[probe] == gene
                counts[gidx[gene]] += vals
            nprobes += 1
    print("Read probe matrix:", nprobes, len(sample_ids), flush=True)
    meta = meta.set_index("sample_id").loc[sample_ids].reset_index()
    qc = pd.read_csv(SOURCE / "sample_qc_all.tsv", sep="\t").set_index("sample_id").loc[sample_ids]
    assert np.array_equal(total, qc.total_counts.to_numpy())
    assert np.array_equal(detected, qc.detected_probes.to_numpy())
    assert np.array_equal(probes_ge10, qc.probes_ge10.to_numpy())
    meta["technical_qc_pass"] = (total >= 100000) & (detected >= 5000)
    meta["total_probe_counts"] = total
    meta["detected_probes"] = detected
    meta["QCstatus"] = np.where(meta.technical_qc_pass, "pass_technical_QC", "fail_technical_QC")
    control_mask = (meta.treatment.eq("vehicle control") & meta.technical_qc_pass).to_numpy()
    control_counts = counts[:, control_mask]
    positive = (control_counts > 0).all(axis=1)
    # Exact formula used in the pre-existing panel input construction. No treated values.
    ref = np.exp(np.log(control_counts[positive].astype(np.float64)).mean(axis=1))
    old_ref = pd.read_csv(SOURCE / "model_C0_reference_geomeans.tsv", sep="\t", index_col=0).iloc[
        :, 0
    ]
    assert old_ref.index.tolist() == np.asarray(genes)[positive].tolist()
    assert np.allclose(ref, old_ref.to_numpy(), rtol=1e-13, atol=1e-10)
    pd.DataFrame({"gene": np.asarray(genes)[positive], "C0_geomean": ref}).to_csv(
        OUT / "control_only_reference_geomeans.tsv", sep="\t", index=False
    )
    factors = np.empty(len(sample_ids), dtype=np.float64)
    for start in range(0, len(sample_ids), 256):
        stop = min(start + 256, len(sample_ids))
        # Preserve the predeclared ratio-median convention, including zero sample
        # ratios. This is a frozen custom control-referenced normalization, not
        # asserted numerical identity with a DESeq2 implementation.
        factors[start:stop] = np.median(counts[positive, start:stop] / ref[:, None], axis=0)
    assert np.isfinite(factors).all() and (factors > 0).all()
    meta["size_factor_C0_reference_only"] = factors
    pd.DataFrame(
        {
            "sample_id": sample_ids,
            "size_factor_C0_reference_only": factors,
            "is_reference_vehicle": control_mask,
        }
    ).to_csv(OUT / "sample_size_factors.tsv", sep="\t", index=False)
    present = lm.present.to_numpy(dtype=bool)
    measured_indices = [gidx[g] for g in lm.loc[present, "observed_gene_symbol"]]
    raw_lm = counts[measured_indices].T.copy()
    normalized = raw_lm.astype(np.float64) / factors[:, None]
    lm["observed_target"] = present
    lm["missing_target_policy"] = np.where(
        present, "observed; eligible target", "NaN; excluded from target loss"
    )
    lm.to_csv(OUT / "gene_mapping.tsv", sep="\t", index=False)
    # Content fingerprints permit exact duplicate checks even if library identifiers change.
    fingerprints = pd.DataFrame(
        {
            "dataset": "GSE296254",
            "sample_id": sample_ids,
            "n_genes": len(genes),
            "sorted_gene_counts_sha256": [
                hashlib.sha256(np.asarray(counts[:, j], dtype="<i4").tobytes()).hexdigest()
                for j in range(len(sample_ids))
            ],
            "observed_LM842_counts_sha256": [
                hashlib.sha256(np.asarray(v, dtype="<i4").tobytes()).hexdigest() for v in raw_lm
            ],
            "total_probe_counts": total,
            "detected_probes": detected,
        }
    )
    fingerprints.to_csv(OUT / "library_fingerprints.tsv", sep="\t", index=False)
    # Save modest raw observed gene matrix specifically for cross-series deduplication.
    np.savez_compressed(
        OUT / "dedup_observed_landmark_counts.npz",
        counts=raw_lm,
        genes=lm.loc[present, "gene_symbol"].to_numpy(dtype=str),
        sample_id=np.asarray(sample_ids),
    )
    basal_by_stratum, control_ids = {}, {}
    for key, grp in meta[control_mask].groupby(["culture", "plate_group"]):
        idx = grp.index.to_numpy()
        basal_by_stratum[key] = normalized[idx].mean(axis=0)
        control_ids[key] = ";".join(grp.sample_id)
    meta = meta.merge(
        structures, on="compound_id", how="left", suffixes=("", "_resolved"), validate="many_to_one"
    )
    reasons = []
    for r in meta.to_dict("records"):
        why = []
        if r["treatment"] not in ("test sample", "reference chemical"):
            why.append(
                "vehicle_control" if r["treatment"] == "vehicle control" else "viability_control"
            )
        if not r["technical_qc_pass"]:
            why.append("technical_QC_failure")
        if not np.isfinite(r["concentration_uM"]) or r["concentration_uM"] <= 0:
            why.append("nonpositive_or_missing_dose")
        if r.get("structure_status") != "exact_DTXSID_unique_structure":
            why.append("structure_not_uniquely_resolved")
        if (r["culture"], r["plate_group"]) not in basal_by_stratum:
            why.append("no_matched_vehicle")
        reasons.append(";".join(why))
    meta["exclusion_reason"] = reasons
    meta["included_pair"] = meta.exclusion_reason.eq("")
    meta["raw_column_index"] = np.arange(len(meta))
    meta.to_csv(OUT / "all_samples_audit.tsv", sep="\t", index=False)
    pairmeta = meta[meta.included_pair].copy().reset_index(drop=True)
    target = np.full((len(pairmeta), len(lm)), np.nan, dtype=np.float32)
    basal = target.copy()
    target[:, present] = normalized[pairmeta.raw_column_index]
    rows = []
    for i, r in enumerate(pairmeta.to_dict("records")):
        key = (r["culture"], r["plate_group"])
        basal[i, present] = basal_by_stratum[key]
        ids = control_ids[key]
        rows.append(
            dict(
                dataset="GSE296254",
                row_key="GSE296254__" + r["sample_id"],
                compound_id=r["compound_id"],
                compound_name=r["compound_name"],
                compound_structure_key=r["compound_structure_key"],
                full_inchikey=r["full_inchikey"],
                smiles=r["smiles"],
                source_smiles=r["source_smiles"],
                source_inchikey=r["source_inchikey"],
                dose_uM=r["concentration_uM"],
                time_h=r["total_h"],
                culture=r["culture"],
                plate_group=r["plate_group"],
                treated_sample_id=r["sample_id"],
                control_ids=ids,
                ncontrols=len(ids.split(";")),
                QCstatus=r["QCstatus"],
                treatment_role=r["treatment"],
                size_factor_C0_reference_only=r["size_factor_C0_reference_only"],
                n_observed_landmarks=int(present.sum()),
                n_unmeasured_landmarks=int((~present).sum()),
                structure_status=r["structure_status"],
                structure_source_url=r["structure_source_url"],
                structure_source_sha256=r["source_sha256"],
                evaluation_full_structure_matches=r["evaluation_full_structure_matches"],
                evaluation_connectivity_matches=r["evaluation_connectivity_matches"],
                protocol="24h single exposure; differentiated HepaRG",
                control_matching="same metadata culture and plate_group; mean normalized DMSO C0 wells",
                vehicle_basis=r["vehicle_basis"],
            )
        )
    pairs = pd.DataFrame(rows)
    assert pairs.row_key.is_unique and pairs.treated_sample_id.is_unique
    mask = np.isfinite(target)
    assert np.array_equal(mask, np.broadcast_to(present, mask.shape))
    assert np.isfinite(basal[:, present]).all() and np.isfinite(target[:, present]).all()
    np.savez_compressed(
        OUT / "paired_raw.npz",
        raw_basal=basal,
        raw_target=target,
        target_observed_mask=mask,
        genes=lm.gene_symbol.to_numpy(dtype=str),
        row_key=pairs.row_key.to_numpy(dtype=str),
    )
    pairs.to_csv(OUT / "pairs.tsv", sep="\t", index=False)
    # Validate old selected input basals on the exact shared normalization contract.
    oldbasal = pd.read_csv(SOURCE / "model_basal_978.tsv", sep="\t", index_col=0)
    oldci = pd.read_csv(SOURCE / "model_input_conditions.tsv", sep="\t").set_index("row_key")
    basal_diff = []
    id_to_index = {s: i for i, s in enumerate(sample_ids)}
    for key, r in oldci.iterrows():
        idx = [id_to_index[x] for x in r.vehicle_ids.split(";")]
        got = normalized[idx].mean(axis=0)
        basal_diff.append(np.max(np.abs(got - oldbasal.loc[key].to_numpy()[present])))
    assert max(basal_diff) < 1e-7
    dupfile = ROOT / "data/finetuning_v13/GSE284321/samples_metadata.tsv"
    shared_ids = []
    if dupfile.exists():
        other = pd.read_csv(dupfile, sep="\t", usecols=["*library name"])
        shared_ids = sorted(set(sample_ids) & set(other.iloc[:, 0]))
    summary = dict(
        dataset="GSE296254",
        n_total_libraries=len(meta),
        n_probe_rows=nprobes,
        n_summed_single_symbol_genes=len(genes),
        sample_roles=meta.treatment.value_counts().to_dict(),
        n_test_compounds=int(meta.loc[meta.treatment.eq("test sample"), "compound_id"].nunique()),
        n_test_reference_compounds=int(
            meta.loc[
                meta.treatment.isin(["test sample", "reference chemical"]), "compound_id"
            ].nunique()
        ),
        n_included_pairs=len(pairs),
        n_included_DTXSIDs=int(pairs.compound_id.nunique()),
        n_included_connectivity_structures=int(pairs.compound_structure_key.nunique()),
        n_vehicle_libraries=int(control_mask.sum()),
        n_reference_genes=int(positive.sum()),
        n_control_strata=len(basal_by_stratum),
        n_cultures=int(meta.culture.nunique()),
        n_landmarks_observed=int(present.sum()),
        n_landmarks_unmeasured=int((~present).sum()),
        included_dose_range_uM=[float(pairs.dose_uM.min()), float(pairs.dose_uM.max())],
        n_included_dose_levels=int(pairs.dose_uM.nunique()),
        n_reference_chemical_pairs=int(pairs.treatment_role.eq("reference chemical").sum()),
        excluded_reasons=meta.loc[~meta.included_pair, "exclusion_reason"].value_counts().to_dict(),
        n_technical_QC_failures=int((~meta.technical_qc_pass).sum()),
        same_dataset_sorted_gene_hash_duplicates=int(
            fingerprints.sorted_gene_counts_sha256.duplicated().sum()
        ),
        cross_GSE284321_shared_library_IDs=shared_ids,
        cross_GSE284321_count_content_check="Fingerprints and raw842-landmark counts supplied; full cross-series comparison by combined preparation.",
        max_abs_difference_vs_existing_C0_input_basals=float(max(basal_diff)),
        frozen_normalization="Single-symbol probe sums; geometric reference and positive-gene set from all118 DMSO controls only; frozen per-sample median count/reference ratio including zero sample ratios; paired basal is matched culture×plate normalized C0 mean. Custom frozen normalization, not asserted exact DESeq2 size factors.",
        structure_policy="Exact metadata DTXSID→PubChem unique source InChIKey; RDKit identity validated; FragmentParent canonical SMILES and InChIKey define modeling structure. No name guesses.",
        target_mask_policy="842 physically measured landmark genes, including observed zeros, are targets;136 unmeasured remain NaN and excluded from target loss.",
        limitations=[
            "No deposited viability measurements; technical QC alone does not establish noncytotoxic exposure.",
            "Only available vehicle is DMSO; individual treatment solvent is not explicitly annotated.",
            "Metadata culture labels are retained verbatim; independence does not imply different donors.",
            "Original metadata filename pfas-counts-1.tsv disagrees with deposited tox21-counts-1.tsv.gz, but all8598 library identifiers match.",
            "Biological controls can be shared with FDA prediction background; no treated FDA RNA or endpoint labels are used.",
            "Chemical overlap flags do not establish matched RNA protocol, dose, or transcriptomic condition.",
        ],
    )
    write_json(OUT / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structures-only", action="store_true")
    parser.add_argument("--reuse-structures", action="store_true")
    parser.add_argument("--identity-audit-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(SOURCE / "samples.tsv", sep="\t", dtype={"plate_group": str})
    if args.reuse_structures:
        structures = pd.read_csv(OUT / "compound_structure_audit.tsv", sep="\t").fillna("")
    else:
        structures = prepare_structures(meta)
    if args.identity_audit_only:
        audit_evaluation_identity_aliases(meta, structures)
        return
    if args.structures_only:
        return
    audited = audit_evaluation_identity_aliases(meta, structures)
    if audited is not None:
        structures = audited
    summary = prepare_arrays(meta, structures)
    sources = [
        SOURCE / x
        for x in [
            "samples.tsv",
            "sample_qc_all.tsv",
            "gene_map.tsv",
            "landmark_mapping.tsv",
            "GSE296254_tox21-counts-1.tsv.gz",
            "GSE296254_metadata_original.xlsx",
            "GSE296254.soft.txt",
            "model_C0_reference_geomeans.tsv",
        ]
    ]
    sources += [Path(__file__)]
    write_json(
        OUT / "provenance.json",
        {
            "sources": {str(p.relative_to(ROOT)): sha(p) for p in sources},
            "structure_sources": structures[
                ["compound_id", "source_file", "source_sha256"]
            ].to_dict("records"),
            "outputs": {
                str(p.relative_to(ROOT)): sha(p)
                for p in sorted(OUT.glob("*"))
                if p.name != "provenance.json"
            },
            "outcomes_accessed": False,
            "calibration_or_model_fitting_performed": False,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
