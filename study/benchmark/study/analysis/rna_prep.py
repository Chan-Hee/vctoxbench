#!/usr/bin/env python3
"""Prepare public TempO-Seq counts for the two-condition benchmark. No outcomes or model weights."""

from __future__ import annotations

import argparse
import collections
import gzip
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CELLS = {"HepaRG": ("GSE284321", "heparg", 29), "MCF7": ("GSE272548", "mcf7", 41)}
MCF_QC_URL = "https://clowder.edap-cluster.com/api/files/668d3c9ee4b0a7c65d17ff40/blob"
MCF_QC_SHA = "6db5a3377de1e572ec84fb9c4702d02fff106901f3894bbf47d2983589fcf09e"
MCF_BOOK = "GSE272548_httr_mcf7_ph1_geo_metadata.xlsx"
MIN_TOTAL, MIN_PROBES, MIN_CONTROLS = 100_000, 5_000, 2
PSEUDOCOUNT = 0.5
STAGE_VERSION = 1


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path, alg="sha256"):
    h = hashlib.new(alg)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(file, url, enabled):
    if file.exists():
        return
    if not enabled:
        raise FileNotFoundError(f"Missing {file}. Use --fetch to retrieve from {url}")
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as stream:
        tmp = Path(stream.name)
        with urllib.request.urlopen(url, timeout=180) as r:
            for block in iter(lambda: r.read(1 << 20), b""):
                stream.write(block)
    tmp.replace(file)


def prepare_sources(args, cell):
    acc, short, groups = CELLS[cell]
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/suppl/"
    source = args.cache / acc
    qa = args.cache / "mcf5.csv"
    if cell == "MCF7":
        fetch(qa, MCF_QC_URL, args.fetch)
        check(checksum(qa) == MCF_QC_SHA, f"EPA MCF-7 QC source changed: {qa}")
        fetch(source / MCF_BOOK, url + MCF_BOOK, args.fetch)
        hashes = pd.read_excel(source / MCF_BOOK, sheet_name="MD5 Checksums", header=None)
        meta = pd.read_csv(qa, low_memory=False)
        meta["vehicle"] = meta.stype.eq("vehicle control") & meta.trt_name.eq("DMSO")
        meta["source_ok"] = meta.qc_flag.eq("OK")
        meta["dose_uM"] = meta.conc
        meta["exposure_h"] = meta.timeh
        meta["epa_treated"] = meta.stype.eq("test sample")
    else:
        project_data = args.project / "data/finetuning_v13" / acc
        hashes = pd.read_table(project_data / "MD5 Checksums.tsv", header=None)
        meta = pd.read_table(project_data / "samples_metadata.tsv", low_memory=False)
        meta = meta.rename(
            columns={
                "*library name": "sample_id",
                "chemical sample ID": "epa_sample_id",
                "assay plate": "plate_id",
                "assay plate well": "well_id",
                "dose level": "dose_level",
            }
        )
        meta["pg_id"] = meta["processed data file"].str.extract(r"_pg(\d+)_")[0].astype(int)
        meta["vehicle"] = (
            meta["**cell line"].eq("HepaRG-2D")
            & meta["chemical name"].eq("DMSO")
            & meta["*title"].str.startswith("DMSO_")
        )
        meta["source_ok"] = True
        meta["dose_uM"] = pd.to_numeric(
            meta["chemical concentration"].str.split().str[0], errors="coerce"
        )
        meta["exposure_h"] = pd.to_numeric(
            meta["exposure time"].str.removesuffix("h"), errors="coerce"
        )
        meta["epa_treated"] = (
            meta["**cell line"].eq("HepaRG-2D") & ~meta.vehicle & meta.dose_uM.gt(0)
        )
        meta["culture_id"] = "plate:" + meta.plate_id
        meta["qc_flag"] = "not_provided"
    check(meta.sample_id.is_unique, "Duplicate library identifiers")
    meta = meta.set_index("sample_id", drop=False)
    md5 = {
        str(k).strip(): str(v).strip().lower() for k, v in hashes.itertuples(index=False, name=None)
    }
    files = {}
    for pg in range(1, groups + 1):
        fname = f"{short}_pg{pg}_count_data.csv.gz"
        name = f"{acc}_{fname}"
        file = source / name
        if cell == "HepaRG" and (project_data / name).is_file():
            file = project_data / name
        fetch(file, url + name, args.fetch)
        check(checksum(file, "md5") == md5[fname], f"GEO MD5 mismatch: {file}")
        files[pg] = (file, md5[fname])
    return meta, files


def stage_file(file, target, libraries):
    """Stage symbol-level counts once. No study-wide estimates in the temporary cache."""
    if target.exists():
        return
    tb = pd.read_csv(
        file,
        index_col=0,
        low_memory=False,
        usecols=["probe_id", *libraries],
        dtype={x: np.int32 for x in libraries},
    )
    ids = list(tb.columns)
    check(
        tb.index.name == "probe_id" and len(ids) == len(libraries) and set(ids) == set(libraries),
        f"Unexpected sample set in {file}",
    )
    probes = pd.Series(tb.index)
    check(probes.is_unique, f"Duplicate probes in {file}")
    symbols = probes.str.replace(r"_\d+$", "", regex=True)
    check(~symbols.str.contains(r"[|;,/]").any(), f"Ambiguous probe symbols in {file}")
    counts = tb.to_numpy()
    check(counts.dtype == np.int32 and counts.min() >= 0, f"Invalid count matrix in {file}")
    del tb
    total = counts.sum(axis=0)
    detected = (counts > 0).sum(axis=0)
    symbols, lookup = np.unique(symbols.to_numpy(str), return_inverse=True)
    # Rows are probes. Sum those with the same exact symbol, leaving alias resolution for later.
    order = np.argsort(lookup)
    starts = np.r_[0, np.flatnonzero(np.diff(lookup[order])) + 1]
    values = np.add.reduceat(counts[order], starts, axis=0, dtype=np.int32)
    check((values.sum(axis=0) == total).all(), "Gene aggregation mismatch")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as dest:
        np.savez(
            dest,
            sample_id=np.array(ids),
            symbols=symbols,
            counts=values,
            detected=detected,
            total=total,
            n_probes=len(probes),
        )
        tmp = Path(dest.name)
    tmp.replace(target)


def stage(args, cell):
    meta, files = prepare_sources(args, cell)
    target = args.cache / "_stage" / cell
    target.mkdir(exist_ok=True, parents=True)
    paths = {}
    records, ignored = [], []
    for pg, (file, md5) in files.items():
        paths[pg] = target / f"v{STAGE_VERSION}-{pg:02}-{md5}.npz"
        libraries = meta.index[meta.pg_id.eq(pg)]
        with gzip.open(file, "rt") as src:
            ids = next(csv.reader(src))[1:]
        check(
            len(ids) == len(set(ids)) and set(libraries) <= set(ids),
            f"GEO file contains duplicate IDs or lacks annotated libraries: {file}",
        )
        for extra in sorted(set(ids) - set(libraries)):
            check(cell == "MCF7" and extra not in meta.index, f"Unexpected GEO sample {extra}")
            ignored.append((file.name, extra, "not_in_EPA_QC"))
        stage_file(file, paths[pg], libraries)
        records.append(dict(cell=cell, pg_id=pg, file=file.name, libraries=len(libraries), md5=md5))
        print(f"{cell}: {pg}/{len(files)} GEO counts read and verified", flush=True)
    pd.DataFrame(records).to_csv(args.out / f"{cell}_files.tsv", sep="\t", index=False)
    if cell == "MCF7":
        pd.DataFrame(ignored, columns=["file", "sample_id", "reason"]).to_csv(
            args.out / "MCF7_unannotated.tsv", sep="\t", index=False
        )
    return meta, paths


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=ROOT.parents[2])
    p.add_argument("--cache", type=Path, default=ROOT.parent / "cache_rna")
    p.add_argument("--out", type=Path, default=ROOT / "rna")
    p.add_argument("--samples", type=Path, default=ROOT / "panel/samples.tsv")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing public count archives and MCF-7 QC files",
    )
    p.add_argument(
        "--stage-only",
        action="store_true",
        help="Verify and stage counts before the sample map is ready",
    )
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def harmonize(args, paths):
    """Keep one-to-one HGNC matches. Unresolved genes are excluded, never imputed."""
    ann = pd.read_table(
        args.project / "data/ndma/hgnc_complete_set_google.tsv",
        usecols=["symbol", "hgnc_id", "prev_symbol", "alias_symbol", "status"],
        dtype=str,
    ).fillna("")
    ann = ann.loc[ann.status.eq("Approved")]
    approved = dict(zip(ann.symbol.str.upper(), ann.hgnc_id))
    aliases = collections.defaultdict(set)
    for a in ann.itertuples():
        for alt in (a.prev_symbol + "|" + a.alias_symbol).upper().split("|"):
            if alt:
                aliases[alt].add(a.hgnc_id)

    def resolve(symbol):
        names = {symbol.upper(), symbol.upper().replace(".", "-")}
        ids = {approved[key] for key in names if key in approved}
        if not ids:
            ids = set.union(*(aliases[key] for key in names))
        return ids.pop() if len(ids) == 1 else None

    available = {}
    mapping = ann.set_index("hgnc_id")[["symbol"]].copy()
    for cell in CELLS:
        with np.load(paths[cell][1], allow_pickle=False) as source:
            genes = pd.Series(source["symbols"])
        gene_map = pd.DataFrame({"original_symbol": genes, "hgnc_id": genes.map(resolve)})
        gene_map["keep"] = gene_map.hgnc_id.notna() & ~gene_map.hgnc_id.duplicated(keep=False)
        gene_map.to_csv(args.out / f"{cell}_symbol_map.tsv", sep="\t", index=False)
        idx = gene_map[gene_map.keep].reset_index().set_index("hgnc_id")
        mapping[cell + "_index"] = idx["index"]
        available[cell] = genes
    mapping = mapping.dropna().sort_values("symbol")
    for cell in CELLS:
        mapping[cell + "_index"] = mapping[cell + "_index"].astype(int)
    mapping.reset_index().to_csv(args.out / "common_genes.tsv", sep="\t", index=False)
    lm = pd.read_table(args.project / "outputs/models/landmark_gene_order_PRnet_demo.tsv")
    lm["hgnc_id"] = lm.gene_symbol.map(resolve)
    check(
        len(lm) == 978 and lm.hgnc_id.notna().all() and lm.hgnc_id.is_unique,
        "Ambiguous or missing landmark cross-reference",
    )
    for cell, genes in available.items():
        hgnc = genes.map(resolve)
        retained = hgnc[hgnc.notna() & ~hgnc.duplicated(keep=False)]
        lookup = pd.Series(retained.index, index=retained.to_numpy())
        lm[cell + "_index"] = lm.hgnc_id.map(lookup).astype("Int64")
        lm[cell + "_observed"] = lm[cell + "_index"].notna()
    lm["both_observed"] = lm.hgnc_id.isin(mapping.index)
    lm.to_csv(args.out / "landmark_map.tsv", sep="\t", index=False)
    return available, mapping, lm


def reference(cell, meta, paths, genes):
    """Reference uses only QC-passing vehicle controls within this series, never any treated wells."""
    controls, records = [], []
    for pg, path in paths.items():
        with np.load(path, allow_pickle=False) as raw:
            samples = raw["sample_id"]
            m = meta.loc[samples].copy()
            check(
                np.array_equal(genes.values, raw["symbols"]), f"Gene set mismatch in {cell} pg{pg}"
            )
            check(m.pg_id.eq(pg).all(), f"Library group mismatch in {cell} pg{pg}")
            m["total_counts"] = raw["total"]
            m["detected_probes"] = raw["detected"]
            m["qc"] = m.source_ok & m.total_counts.ge(MIN_TOTAL) & m.detected_probes.ge(MIN_PROBES)
            ctrl = m.vehicle & m.qc
            check(ctrl.any(), f"No reference wells in {cell} pg{pg}")
            controls.append(raw["counts"][:, ctrl.to_numpy()])
            records.append(m)
    c = np.concatenate(controls, axis=1)
    ref = np.zeros(c.shape[0])
    take = np.all(c > 0, axis=1)
    check(take.any(), f"No consistent vehicle counts for {cell}")
    ref[take] = np.exp(np.log(c[take].astype(float)).mean(axis=1))
    return pd.concat(records), ref


def normalize(args, cell, meta, paths, genes, common, lm):
    target = args.cache / cell
    target.mkdir(parents=True, exist_ok=True)
    samples = pd.read_table(args.samples)
    samples = samples[samples.cell.eq(cell)].set_index("sample_id", drop=False)
    check(samples.index.is_unique and not samples.empty, f"Invalid {cell} samples")
    source = meta.loc[samples.index]
    check(
        source.epa_treated.all() and source.source_ok.all(), f"{cell} non-test or source-QC failure"
    )
    for key in ["epa_sample_id", "plate_id", "well_id", "dose_level", "dose_uM", "exposure_h"]:
        a, b = source[key], samples[key]
        if pd.api.types.is_numeric_dtype(a):
            ok = np.allclose(a, b, rtol=1e-6, atol=1e-9)
        else:
            ok = a.eq(b).all()
        check(ok, f"Panel metadata mismatch: {cell}, {key}")
    if cell == "MCF7":
        check(source.dtxsid.eq(samples.dtxsid).all(), "EPA substance identifier mismatch")
    qc, ref = reference(cell, meta, paths, genes)
    has_ref = ref > 0
    pd.DataFrame({"symbol": genes, "geomean": np.where(has_ref, ref, np.nan)}).to_csv(
        args.out / f"{cell}_reference.tsv", sep="\t", index=False
    )
    qc["in_panel"] = qc.index.isin(samples.index)
    qc["size_factor"] = np.nan
    qc["n_controls"] = 0
    qc["used"] = False
    by_pg = []
    # One compact profile per stock, concentration and exposure. Preserve stock and DTXSID.
    key = ["parent_key", "cell", "epa_sample_id", "dtxsid", "dose_level", "dose_uM", "exposure_h"]
    samples["pg_id"] = source.pg_id
    check(samples.groupby(key).pg_id.nunique().eq(1).all(), "Replicate group spans count archives")
    index = common[cell + "_index"].to_numpy()
    obs = lm[cell + "_observed"].to_numpy()
    lm_index = lm.loc[obs, cell + "_index"].to_numpy(dtype=int)
    n_lm = len(lm)
    qccols = [
        "sample_id",
        "pg_id",
        "culture_id",
        "plate_id",
        "qc_flag",
        "vehicle",
        "in_panel",
        "total_counts",
        "detected_probes",
        "qc",
        "size_factor",
        "n_controls",
        "used",
    ]
    profiles, raw_batches = [], []
    for pg, path in paths.items():
        with np.load(path, allow_pickle=False) as raw:
            col = raw["sample_id"]
            x = raw["counts"]
        q = qc.loc[col]
        sf = np.median(x[has_ref, :] / ref[has_ref, None], axis=0)
        ok = np.isfinite(sf) & (sf > 0)
        ctrl = q.vehicle.to_numpy() & q.qc.to_numpy()
        check(ok[ctrl].all(), f"Undefined control size factor, {cell} pg{pg}")
        qc.loc[col, "size_factor"] = np.where(ok, sf, np.nan)
        controls = {p: list(c.index) for p, c in q.loc[ctrl].groupby("plate_id")}
        ncontrol = q.plate_id.map(lambda p: len(controls.get(p, [])))
        qc.loc[col, "n_controls"] = ncontrol.values
        use = q.in_panel & q.qc & ok & ncontrol.ge(MIN_CONTROLS)
        qc.loc[col, "used"] = use.values
        qc.loc[col[ctrl], "used"] = ncontrol.loc[ctrl].ge(MIN_CONTROLS).values
        # Quantities on the count scale are reserved for input adapters.
        z = x.T.astype(np.float32, order="C")
        np.divide(z, sf[:, None], out=z, where=ok[:, None])
        del x
        pos = pd.Series(np.arange(len(col)), index=col)
        linear = {p: z[pos.loc[c]].mean(axis=0) for p, c in controls.items()}
        np.log2(z + PSEUDOCOUNT, out=z)
        basal = {p: z[pos.loc[c]].mean(axis=0) for p, c in controls.items()}
        groups = samples.loc[q.index[use]].groupby(key, sort=True)
        rows = []
        batches = {
            k: np.zeros((groups.ngroups, len(index)), np.float32) for k in ("delta", "basal")
        }
        for k in ("delta", "basal", "basal_linear"):
            batches["lm_" + k] = np.full((groups.ngroups, n_lm), np.nan, np.float32)
        for row, (keys, g) in enumerate(groups):
            plates = list(g.plate_id)
            check(len(plates) == len(set(plates)), f"Multiple wells from one plate in {keys}")
            ids = list(g.index)
            cs = [s for p in plates for s in controls[p]]
            b = np.mean([basal[p] for p in plates], axis=0)
            b_lin = np.mean([linear[p] for p in plates], axis=0)
            delta = z[pos.loc[ids]].mean(axis=0) - b
            batches["delta"][row] = delta[index]
            batches["basal"][row] = b[index]
            batches["lm_delta"][row, obs] = delta[lm_index]
            batches["lm_basal"][row, obs] = b[lm_index]
            batches["lm_basal_linear"][row, obs] = b_lin[lm_index]
            rows.append(
                dict(
                    zip(key, keys),
                    pg_id=pg,
                    n_replicates=len(g),
                    n_control_wells=len(cs),
                    sample_ids=";".join(ids),
                    plate_ids=";".join(plates),
                    culture_ids=";".join(str(q.loc[t, "culture_id"]) for t in ids),
                    control_ids=";".join(cs),
                )
            )
        del z
        profiles.extend(rows)
        raw_batches.append({k: v for k, v in batches.items() if k.startswith("lm_")})
        # Persist slices temporarily to avoid holding both full matrices in memory.
        temp = args.cache / "_stage" / cell / f"matrix_{pg}.npz"
        np.savez(temp, delta=batches["delta"], basal=batches["basal"])
        by_pg.append(temp)
    tab = pd.DataFrame(profiles)
    tab.insert(0, "row_id", np.arange(len(tab)))
    check(
        not tab.duplicated(key).any() and tab.n_replicates.sum() == (qc.in_panel & qc.used).sum(),
        "Missing or duplicated profiles",
    )
    tab.to_csv(target / "profiles.tsv", sep="\t", index=False)
    qc[qccols].to_csv(target / "libraries.tsv", sep="\t", index=False)
    arrays = {}
    for k in ["basal", "delta", "basal_linear"]:
        arrays[k] = np.concatenate([block["lm_" + k] for block in raw_batches])
    mask = np.isfinite(arrays["delta"])
    for arr in arrays.values():
        check(
            np.array_equal(np.isfinite(arr), mask) and np.all(mask == obs[None, :]),
            "Observed-mask mismatch",
        )
    np.savez(
        target / "landmarks.npz",
        **arrays,
        observed_mask=mask,
        row_id=tab.row_id.values,
        genes=lm.gene_symbol.to_numpy(str),
        both_observed=lm.both_observed.to_numpy(),
    )
    for k in ["basal", "delta"]:
        whole = np.lib.format.open_memmap(
            target / f"common_{k}.npy", mode="w+", dtype=np.float32, shape=(len(tab), len(index))
        )
        offset = 0
        for temp in by_pg:
            with np.load(temp, allow_pickle=False) as f:
                v = f[k]
            check(np.isfinite(v).all(), f"Non-finite {k} profile")
            whole[offset : offset + len(v)] = v
            offset += len(v)
        check(offset == len(tab), "Bad profile offset")
        whole.flush()
        del whole
    for temp in by_pg:
        temp.unlink()
    meta_qc = qc[qc.in_panel]
    excluded = meta_qc[~meta_qc.used][qccols]
    excluded.to_csv(args.out / f"{cell}_excluded.tsv", sep="\t", index=False)
    return dict(
        cell=cell,
        series=CELLS[cell][0],
        n_files=len(paths),
        vehicle_input=int(qc.vehicle.sum()),
        vehicle_pass=int((qc.vehicle & qc.used).sum()),
        min_vehicle=int(meta_qc.loc[meta_qc.used, "n_controls"].min()),
        positive_reference_genes=int(has_ref.sum()),
        unique_symbols=len(genes),
        common_genes=len(index),
        observed_landmarks=int(obs.sum()),
        common_landmarks=int(lm.both_observed.sum()),
        panel_libraries=len(samples),
        pass_libraries=int(tab.n_replicates.sum()),
        failures_counts=int((~meta_qc.qc).sum()),
        failures_scale=int((meta_qc.qc & meta_qc.size_factor.isna()).sum()),
        failures_control=int(
            (meta_qc.qc & meta_qc.size_factor.notna() & meta_qc.n_controls.lt(MIN_CONTROLS)).sum()
        ),
        profiles=len(tab),
        n_one=int(tab.n_replicates.eq(1).sum()),
        n_two=int(tab.n_replicates.eq(2).sum()),
        n_three=int(tab.n_replicates.eq(3).sum()),
        n_parents=tab.parent_key.nunique(),
        parents_all_8_levels=int(tab.groupby("parent_key").dose_level.nunique().eq(8).sum()),
    )


def main():
    args = parse()
    staged = {c: stage(args, c) for c in CELLS}
    if args.stage_only:
        return
    avail, mapping, lm = harmonize(args, {c: staged[c][1] for c in CELLS})
    results = []
    for cell in CELLS:
        result = normalize(args, cell, *staged[cell], avail[cell], mapping, lm)
        print(json.dumps(result), flush=True)
        results.append(result)
    pd.DataFrame(results).to_csv(args.out / "qc_summary.tsv", sep="\t", index=False)
    inputs = {
        "panel_samples": args.samples,
        "gene_order": args.project / "outputs/models/landmark_gene_order_PRnet_demo.tsv",
        "hgnc": args.project / "data/ndma/hgnc_complete_set_google.tsv",
        "MCF7_EPA_QC": args.cache / "mcf5.csv",
        "HepaRG_metadata": args.project / "data/finetuning_v13/GSE284321/samples_metadata.tsv",
    }
    (args.out / "source_hashes.json").write_text(
        json.dumps({k: checksum(v) for k, v in inputs.items()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
