"""Compile public-study metadata and verify the structural partitions."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

ROOT = Path(__file__).resolve().parent
SEED = 20261214
PRIMARY = ["LDH", "Ames", "ARE", "MMP", "AhR", "ERa"]
TOX = {
    "SR-ARE": "ARE",
    "SR-MMP": "MMP",
    "NR-AhR": "AhR",
    "NR-ER": "ERa",
    "SR-p53": "p53",
    "SR-HSE": "HSE",
    "SR-ATAD5": "ATAD5",
    "NR-AR": "AR",
    "NR-AR-LBD": "AR_LBD",
    "NR-ER-LBD": "ER_LBD",
    "NR-Aromatase": "Aromatase",
    "NR-PPAR-gamma": "PPARg",
}
ASSAYS = ["LDH", "Ames", *TOX.values()]
CONTEXTS = ["HepaRG", "MCF7", "both", "either", "screening"]
HASH = {
    "samples_metadata.tsv": "f2515a26d8ed51930d90d068a57c0fabe9074ae8b23e73e7984b59c39cdc0da0",
    "chemical_name_to_dtxsid.tsv": "d80542f4d68f8585e48d43550465fcf6e75c18b37ad13913bc88c6553b183a3b",
    "joined_keys.tsv": "229f0264487b8fa34a257da0b4aa9bcc1e3de840d159e444644b31fce1fa61ef",
    "mcf5.csv": "6db5a3377de1e572ec84fb9c4702d02fff106901f3894bbf47d2983589fcf09e",
    "ldh_structure.tsv": "6c770e31b344374720caeb9aa1fd08769d376bc66b818a6e5cf2fe122e4c2eac",
    "ldh.tsv": "f46133dcdac9809d8a60c5c17a56386029773c41a020e18fd580dc74107733f7",
    "tox21.csv.gz": "45d09792492ce049039dd24aa27b07fc79ce20c573187d4d90bcd178c0c0d360",
    "Ames_train_valid.tsv": "ea68388eadafbe082dd59fdfffc046995a391d1ad9e70577d67bf6bc22124ae7",
    "41540_2020_166_MOESM2_ESM.xlsx": "f9ab88992d590c485fdcd61a0eef317c181e4d7c145f6073694256be53c5c3db",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    check(digest(f) == HASH[f.name], f"Input version mismatch: {f}")
    return pd.read_csv(f, sep="\t" if f.suffix == ".tsv" else ",")


def sample_map(project, cache):
    src = project / "data/finetuning_v13/GSE284321"
    r = read(cache / "joined_keys.tsv").dropna(subset=["parent_key"])
    ids = ["epa_sample_id", "dtxsid"]
    h = read(src / "samples_metadata.tsv").rename(
        columns={
            "*library name": "sample_id",
            "chemical name": "compound_name",
            "assay plate": "plate_id",
            "assay plate well": "well_id",
            "chemical sample ID": "epa_sample_id",
            "dose level": "dose_level",
        }
    )
    h = h.merge(
        read(src / "chemical_name_to_dtxsid.tsv"), on="compound_name", validate="many_to_one"
    )
    h = r[r.cell_type == "HepRG"].merge(h, on=ids, how="left", validate="one_to_many")
    missing = h.sample_id.isna()
    check(
        set(h.loc[missing, "epa_sample_id"]) == {"EPAPLT0208B03", "EPAPLT0208B05"},
        "HepaRG ID mismatch",
    )
    h = h.loc[~missing].copy()
    check(
        h["chemical concentration"].str.endswith(" uM").all()
        and h["exposure time"].eq("24h").all(),
        "Unexpected HepaRG units or time",
    )
    h["dose_uM"] = h["chemical concentration"].str.split().str[0].astype(float)
    h["cell"], h["exposure_h"] = "HepaRG", 24
    m = read(cache / "mcf5.csv").query("qc_flag == 'OK' and stype == 'test sample'")
    m = r[r.cell_type == "MCF7"].merge(m, on=ids, how="left", validate="one_to_many")
    check(m.conc_unit.eq("uM").all() and m.timeh.eq(6).all(), "MCF-7 ID, unit or time mismatch")
    m["cell"], m["dose_uM"], m["exposure_h"] = "MCF7", m.conc, 6
    cols = [
        "parent_key",
        "cell",
        "sample_id",
        *ids,
        "plate_id",
        "well_id",
        "dose_level",
        "dose_uM",
        "exposure_h",
    ]
    samples = pd.concat([h[cols], m[cols]], ignore_index=True)
    check(not samples.isna().any().any() and samples.dose_uM.gt(0).all(), "Invalid sample")
    check(not samples.duplicated(["cell", "sample_id"]).any(), "Duplicate sample")
    samples["dose_level"] = samples.dose_level.astype(int)
    check(
        samples.groupby("cell").size().to_dict() == {"HepaRG": 28704, "MCF7": 41505},
        "Linkage drift",
    )
    structures = pd.concat([x[["parent_key", "dtxsid", "SMILES"]] for x in (h, m)])
    structures = structures.drop_duplicates().sort_values(["dtxsid", "SMILES"])
    return samples.sort_values(["cell", "sample_id"]), structures[["parent_key", "SMILES"]].rename(
        columns={"SMILES": "smiles"}
    )


def molecule(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is not None and "." in smi:
        mol = rdMolStandardize.FragmentParent(mol)
    return mol


def identity(smi):
    mol = molecule(smi)
    key = Chem.MolToInchiKey(mol) if mol is not None else None
    return (key[:14], Chem.MolToSmiles(mol)) if key else (None, None)


def scaffold(smi, key):
    mol = molecule(smi)
    Chem.GetSymmSSSR(mol)
    return MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "ACYCLIC_" + key


def collapse(df, names, source, audit, conflicts):
    z = df.groupby("parent_key")[names]
    n = z.nunique()
    for name in names:
        check(df[name].dropna().isin([0, 1]).all(), f"Nonbinary label {name}")
        nbad = n.index[n[name].gt(1)]
        conflicts.extend((key, name) for key in nbad)
        audit.append(
            dict(
                source=source,
                endpoint=name,
                rows=len(df),
                unkeyed_rows=int(df.parent_key.isna().sum()),
                parents=len(n),
                all_missing=int(n[name].eq(0).sum()),
                conflict=len(nbad),
                retained=int(n[name].eq(1).sum()),
            )
        )
    return z.max().where(n.eq(1))


def roster(project, cache, samples, rna):
    # No general dataset discovery. Only the pinned development-only Ames file is read.
    a = read(cache / "Ames_train_valid.tsv")
    check(
        a.parent_key.is_unique
        and len(a) == 5365
        and set(a.split.str.upper()) == {"TRAIN", "VALID"},
        "Unexpected Ames partition",
    )
    a = a.rename(columns={"y": "Ames"})
    t = read(cache / "tox21.csv.gz").rename(columns=TOX)
    ld = read(cache / "ldh.tsv")
    # Recover source SMILES for LDH-only compounds from the original public supplement.
    smiles = read(cache / "ldh_structure.tsv")
    ld = ld.merge(
        smiles.rename(columns={"QSAR_READY_SMILES": "smiles"}),
        how="left",
        on="DTXSID",
        validate="many_to_one",
    ).rename(columns={"hitc": "LDH"})
    structures = []
    for x, source in [(rna, "HTTr"), (a, "Ames"), (t, "Tox21"), (ld, "LDH")]:
        valid = x if source == "Tox21" else x.dropna(subset=["parent_key"])
        canonical = {s: identity(s) for s in valid.smiles.unique()}
        keys = valid.smiles.map(lambda s: canonical[s][0])
        if source == "Tox21":
            x["parent_key"] = keys
        else:
            check(keys.eq(valid.parent_key).all(), "Crosswalk discrepancy in " + source)
        structures.append(
            pd.DataFrame(
                {
                    "parent_key": keys,
                    "smiles": valid.smiles.map(lambda s: canonical[s][1]),
                    "smiles_source": source,
                }
            )
        )
    audit, conflicts = [], []
    labels = pd.concat(
        [
            collapse(a, ["Ames"], "Hansen development", audit, conflicts),
            collapse(t, list(TOX.values()), "DeepChem", audit, conflicts),
            collapse(ld, ["LDH"], "LTEA", audit, conflicts),
        ],
        axis=1,
    )
    s = pd.concat(structures, ignore_index=True).dropna().drop_duplicates()
    s["scaffold_key"] = [scaffold(sm, k) for sm, k in zip(s.smiles, s.parent_key)]
    s["smiles_count"] = s.groupby("parent_key").smiles.transform("nunique")
    s["scaffold_count"] = s.groupby("parent_key").scaffold_key.transform("nunique")
    s["split_group"] = linked_groups(s)
    out = s.drop_duplicates("parent_key").set_index("parent_key").sort_index().join(labels[ASSAYS])
    masks = samples[["parent_key", "cell", "dtxsid"]].drop_duplicates()
    for line in ["HepaRG", "MCF7"]:
        out[line] = out.index.isin(masks.loc[masks.cell.eq(line), "parent_key"])
    shared = masks.groupby(["parent_key", "dtxsid"]).cell.nunique()
    out["same_DTXSID"] = out.index.isin(shared[shared == 2].index.get_level_values(0))
    out["both"] = out.HepaRG & out.MCF7
    out["either"] = out.HepaRG | out.MCF7
    out["screening"] = ~out.either
    out["any_primary"] = out[PRIMARY].notna().any(axis=1)
    out["complete"] = out[PRIMARY].notna().all(axis=1)
    out = out[out.either | out[ASSAYS].notna().any(axis=1)].copy()
    out = out.astype({k: "int8" for k in out.select_dtypes("bool")})
    out[ASSAYS] = out[ASSAYS].astype("Int8")
    check(out.index.is_unique and out.index.str.fullmatch("[A-Z]{14}").all(), "Invalid identities")
    ambiguity = s[s.parent_key.isin(out.index) & s.smiles_count.gt(1)]
    return (
        out,
        pd.DataFrame(audit),
        pd.DataFrame(conflicts, columns=["parent_key", "endpoint"]),
        ambiguity,
    )


def linked_groups(s):
    # Different stereochemical / tautomeric records may share a connectivity key.
    # Keep their entire scaffold component together, including alternate forms.
    root = {key: key for key in s.scaffold_key.unique()}

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    for _, variants in s.loc[s.scaffold_count > 1].groupby("parent_key"):
        linked = sorted({find(v) for v in variants.scaffold_key})
        for v in linked:
            root[v] = linked[0]
    groups = s.scaffold_key.map(find)
    check(groups.groupby(s.parent_key).nunique().max() == 1, "Split scaffold component")
    return groups


def split_weights(d):
    # Put similar weight on each endpoint/class/setting using counts divided
    # by the stratum size. Keep auxiliary profiles in the overall balance.
    strata = [np.ones(len(d))]
    for name in CONTEXTS:
        mask = d[name].to_numpy()
        strata.append(mask)
        for y in (0, 1):
            pos = d[PRIMARY].eq(y).fillna(False).to_numpy(dtype=int)
            strata.extend((pos * mask[:, None]).T)
    return pd.DataFrame(np.stack(strata, axis=1)).groupby(d.split_group.to_numpy()).sum()


def assign(counts, k, seed):
    # Greedy minimization of the incremental squared deviation of fold shares.
    # Largest groups first. Fold and group ties are broken by a fixed seed.
    rng = np.random.default_rng(seed)
    mtx = counts.to_numpy(float)
    mtx /= np.maximum(mtx.sum(axis=0), 1)
    ix = np.lexsort([rng.random(len(mtx)), -np.square(mtx).sum(axis=1)])
    loads = np.zeros((k, mtx.shape[1]))
    result = np.zeros(len(mtx), dtype=int)
    for i in ix:
        scores = (loads * mtx[i]).sum(axis=1)
        j = rng.choice(np.flatnonzero(scores == scores.min()))
        result[i] = j + 1
        loads[j] += mtx[i]
    return pd.Series(result, index=counts.index)


def split_panel(d):
    counts = split_weights(d)
    outer = assign(counts, 5, SEED)
    folds = d[["scaffold_key", "split_group"]].copy()
    folds["outer_fold"] = d.split_group.map(outer)
    for k in range(1, 6):
        inner = assign(counts.loc[outer != k], 4, SEED + k)
        f = folds[f"inner_{k}"] = d.split_group.map(inner).fillna(0).astype(int)
        check(
            set(f) == set(range(5)) and f.eq(0).equals(folds.outer_fold.eq(k)),
            "Outer/inner collision",
        )
    check(folds.groupby("scaffold_key").nunique().le(1).all().all(), "Scaffold collision")
    check(
        folds.groupby("split_group")[folds.columns[2:]].nunique().eq(1).all().all(),
        "Linked scaffold collision",
    )
    return folds


def summaries(d, folds):
    def records(x):
        for context in CONTEXTS:
            q = x.loc[x[context].eq(1), ASSAYS]
            n, p = q.count(), q.sum()
            for a in ASSAYS:
                yield dict(
                    context=context,
                    endpoint=a,
                    parent_n=len(q),
                    n=int(n[a]),
                    positive=int(p[a]),
                    negative=int(n[a] - p[a]),
                )

    coverage = pd.DataFrame(records(d))
    split_rows = []
    for col in folds.columns[2:]:
        for k, x in d.groupby(folds[col]):
            if k == 0:
                continue
            split_rows.extend(dict(split=col, fold=k, **q) for q in records(x))
    balance = pd.DataFrame(split_rows)
    full = (
        balance[balance.split == "outer_fold"]
        .groupby(["context", "endpoint"])[["n", "positive", "negative"]]
        .sum()
    )
    check(
        full.equals(coverage.set_index(["context", "endpoint"])[full.columns].sort_index()),
        "Outer totals",
    )
    balance["both_classes"] = (balance.positive.gt(0) & balance.negative.gt(0)).astype(int)
    return coverage, balance


def verify(out):
    # Offline, and without touching the project inputs. Rebuild folds solely
    # from the frozen panel, then check them against both split exports.
    manifest = json.loads((out / "manifest.json").read_text())
    check(manifest["script_sha256"] == digest(Path(__file__)), "Preparation code changed")
    for fn, expected in manifest["files_sha256"].items():
        check(digest(out / fn) == expected, f"Checksum mismatch: {fn}")
    d = pd.read_table(out / "compounds.tsv", index_col="parent_key")
    check(d.index.is_unique and not d.index.hasnans, "Duplicate or missing identity")
    check((d[ASSAYS].isin([0, 1]) | d[ASSAYS].isna()).all().all(), "Nonbinary label")
    folds = split_panel(d)
    check(folds.equals(d[folds.columns]), "Frozen roster mismatch")
    check(
        folds.equals(pd.read_table(out / "folds.tsv", index_col="parent_key")),
        "Fold reproducibility",
    )
    samples = pd.read_table(out / "samples.tsv")
    check(not samples.duplicated(["cell", "sample_id"]).any(), "Duplicate sample")
    for c in ("HepaRG", "MCF7"):
        check(
            set(samples.loc[samples.cell.eq(c), "parent_key"]) == set(d.index[d[c].eq(1)]),
            f"Linkage drift: {c}",
        )
    coverage, balance = summaries(d, folds)
    for key, tab in [("coverage", coverage), ("balance", balance)]:
        check(tab.equals(pd.read_table(out / (key + ".tsv"))), key + " mismatch")
    print("Checksums, parent identities, samples, all folds and class totals verified.")
    print("Final expression eligibility is recorded separately in checks/tier_eligibility.tsv.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=ROOT.parents[1] / "upstream")
    p.add_argument("--cache", type=Path, default=ROOT.parent / "input_metadata")
    p.add_argument("--out", type=Path, default=ROOT / "panel")
    p.add_argument(
        "--verify-only", action="store_true", help="Verify the existing frozen panel offline"
    )
    args = p.parse_args()
    if args.verify_only:
        return verify(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    samples, rna = sample_map(args.project, args.cache)
    with rdBase.BlockLogs():
        d, audit, conflicts, ambiguity = roster(args.project, args.cache, samples, rna)
    masks = {c: int(d[c].sum()) for c in CONTEXTS + ["same_DTXSID", "any_primary"]}
    check(
        (masks["HepaRG"], masks["MCF7"], masks["both"], masks["either"], masks["same_DTXSID"])
        == (1159, 1653, 827, 1985, 821),
        "RNA cohort drift",
    )
    check(int((d.both * d.complete).sum()) == 115, "Incomplete intersection")
    check(int((d.any_primary * d.screening).sum()) == 9361, "Screening drift")
    check(set(samples.parent_key) == set(d.index[d.either.eq(1)]), "Sample crosswalk drift")
    folds = split_panel(d)
    coverage, balance = summaries(d, folds)
    comp = d.join(folds.iloc[:, 2:])
    outputs = {
        "compounds": comp.reset_index(),
        "folds": folds.reset_index(),
        "samples": samples,
        "coverage": coverage,
        "balance": balance,
        "label_audit": audit,
        "conflicts": conflicts,
        "structural_variants": ambiguity,
    }
    hashes = {}
    for key, frame in outputs.items():
        filename = args.out / (key + ".tsv")
        data = frame.to_csv(index=False, sep="\t", lineterminator="\n").encode()
        hashes[filename.name] = hashlib.sha256(data).hexdigest()
        if not filename.exists() or digest(filename) != hashes[filename.name]:
            filename.write_bytes(data)
    manifest = dict(
        status="Mapped inventory before exposure eligibility",
        seed=SEED,
        outer_folds=5,
        inner_folds=4,
        notes="Use checks/tier_eligibility.tsv for the final analysis populations.",
        n_parents=len(d),
        n_groups=d.split_group.nunique(),
        n_scaffolds=d.scaffold_key.nunique(),
        chemical_masks=masks,
        n_exposure_records=samples.groupby("cell").size().to_dict(),
        primary=PRIMARY,
        tox21_variables=TOX,
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        rdkit=rdBase.rdkitVersion,
        inputs_sha256=HASH,
        files_sha256=hashes,
        script_sha256=digest(Path(__file__)),
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(len(d), "parents,", len(samples), "records,", d.split_group.nunique(), "scaffold groups")
    print("folds.tsv SHA256", hashes["folds.tsv"])
    print("Outer positive counts by fold")
    print(
        balance[(balance.split == "outer_fold") & balance.endpoint.isin(PRIMARY)].pivot(
            index=["context", "endpoint"], columns="fold", values="positive"
        )
    )
    print(
        "Primary strata missing a class:",
        balance[balance.endpoint.isin(PRIMARY) & balance.both_classes.eq(0)].shape[0],
    )


if __name__ == "__main__":
    main()
