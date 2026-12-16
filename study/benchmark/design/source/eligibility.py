#!/usr/bin/env python3
"""Read-only cohort diagnostics. Run with PROJECT/.venv/bin/python -B eligibility.py PROJECT."""

import argparse
import hashlib
import json
import pickletools
from pathlib import Path
import sys
import os

# The project pins RDKit and the other analysis dependencies in its own venv.
if __name__ == "__main__" and len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
    env = Path(sys.argv[1]).resolve() / ".venv"
    if (env / "bin/python").is_file() and Path(sys.prefix).resolve() != env:
        os.execv(env / "bin/python", [str(env / "bin/python"), "-B", *sys.argv])

import numpy as np
import pandas as pd


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def xpert(root, x, masks, endpoints, lm):
    # Inspect the pinned vocabulary as text literals, without executing a pickle.
    path = root / "models/additional_20261201/XPert/processed_data/all_drugs_idx2smi_8981.npy"
    genes = root / "outputs/model_reassessment_20261201/XPert/gene_crosswalk.tsv"
    if not (path.is_file() and genes.is_file()):
        return {"status": "assets absent"}
    from rdkit import Chem, rdBase

    digest = sha(path)
    check(
        digest == "88daac73b220ac47bc093c163e5bcfd4b928c6d454568a8be2ae63b98ca6ebfb",
        "XPert vocabulary version",
    )
    with path.open("rb") as f:
        check(np.lib.format.read_magic(f) == (1, 0), "XPert format")
        np.lib.format.read_array_header_1_0(f)
        rows = [v for op, v, _ in pickletools.genops(f.read()) if op.name == "BINUNICODE"][2:]
    check(len(rows) == 8981, "XPert vocabulary length")

    def canonical(s):
        mol = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else None

    vocab = set(map(canonical, rows))
    vocab.discard(None)
    matches = x.smiles.map(canonical).isin(vocab)
    cross = pd.read_table(genes).sort_values("canonical_index")
    check(cross.canonical_symbol.tolist() == lm.gene_symbol.tolist(), "XPert symbol order")
    return dict(
        vocabulary_sha256=digest,
        rdkit=rdBase.rdkitVersion,
        rows=len(rows),
        rule="Exact RDKit isomeric SMILES of the panel representative vs XPert vocabulary. Coverage only, not execution or checkpoint membership.",
        aligned_genes=len(cross),
        shared_measured_genes=int(lm.both_observed.sum()),
        pools={
            name: dict(
                total=int(m.sum()),
                exact=int((m & matches).sum()),
                exact_with_label={e: int((m & matches & x[e].notna()).sum()) for e in endpoints},
                exact_positive={e: int(x.loc[m & matches, e].sum()) for e in endpoints},
            )
            for name, m in masks.items()
        },
    )


def audit(root):
    base = root / "deliverables/VC_QSAR_AoT_20261214"
    a = base / "analysis"
    table = lambda path: pd.read_table(a / path).set_index("parent_key", verify_integrity=True)
    x = table("panel/compounds.tsv")
    t = table("checks/tier_eligibility.tsv")
    p = table("models_audit/pretraining.tsv")
    eps = json.loads((a / "protocol.json").read_text())["primary"]
    check(
        t.index.equals(x.index) and x.index.equals(p.index) and x.outer_fold.equals(t.outer_fold),
        "parent/fold axes",
    )
    check(x[eps].isin([0, 1]).eq(x[eps].notna()).all().all(), "label coding")
    anylabel = x[eps].notna().any(axis=1)
    check(anylabel.eq(x.any_primary).all() and t.screening.eq(x.screening).all(), "cohort flags")
    check(x.groupby("split_group").outer_fold.nunique().max() == 1, "scaffold crosses folds")
    for i in range(1, 6):
        inner = x["inner_" + str(i)]
        check(
            inner.eq(0).equals(x.outer_fold.eq(i))
            and inner.groupby(x.split_group).nunique().max() == 1,
            "inner overlap",
        )
    masks = {k: t[k].eq(1) for k in ("HepaRG", "MCF7", "both", "either")}
    masks.update(
        both_same_DTXSID=masks["both"] & x.same_DTXSID.eq(1),
        all_primary=anylabel,
        screening=x.screening.eq(1) & anylabel,
    )

    def labels(mask):
        return {
            e: {"n": int(x.loc[mask, e].count()), "positive": int(x.loc[mask, e].sum())}
            for e in eps
        }

    pools = {
        k: dict(
            n=int(m.sum()),
            any_primary=int((m & anylabel).sum()),
            all_six=int(x.loc[m, eps].notna().all(axis=1).sum()),
            multismiles=int((m & x.smiles_count.gt(1)).sum()),
            labels=labels(m),
        )
        for k, m in masks.items()
    }
    conflicts = pd.read_table(a / "panel/conflicts.tsv")
    for e in eps:
        check(
            x.loc[conflicts.loc[conflicts.endpoint.eq(e), "parent_key"], e].isna().all(),
            "conflict retained",
        )
    # DMSO sharing is a batch-dependence diagnostic, not evidence of treatment leakage.
    controls = {}
    for cell in ("HepaRG", "MCF7"):
        r = pd.read_table(base / "cache_inputs" / f"{cell}_records.tsv").join(
            x.outer_fold, on="parent_key"
        )
        c = (
            r.assign(cid=r.control_ids.str.split(";"))
            .explode("cid")
            .groupby("cid")
            .outer_fold.nunique()
        )
        controls[cell] = dict(distinct=len(c), shared_all_five=int(c.eq(5).sum()))
    profiles = pd.read_table(base / "cache_rna/MCF7/profiles.tsv")

    def complete(levels):
        q = (
            profiles[profiles.dose_level.isin(levels)]
            .groupby(["parent_key", "epa_sample_id"])
            .dose_level.nunique()
        )
        return x.index.isin(q[q.eq(len(levels))].index.get_level_values(0))

    check(np.array_equal(complete([4, 6, 8]), masks["MCF7"]), "MCF7 roster mismatch")
    low = complete([4, 6])
    lost = x.MCF7.eq(1) & ~masks["MCF7"]
    key = ["epa_sample_id", "dtxsid"]
    source = base / "cache_rna/mcf5.csv"
    check(
        sha(source) == "6db5a3377de1e572ec84fb9c4702d02fff106901f3894bbf47d2983589fcf09e",
        "MCF QC version",
    )
    raw = pd.read_csv(source, usecols=key + ["dose_level", "stype", "qc_flag"])
    rosters = profiles.loc[
        profiles.parent_key.isin(x.index[lost]), key + ["parent_key"]
    ].drop_duplicates()
    high = raw[raw.stype.eq("test sample") & raw.dose_level.eq(8)].merge(
        rosters, on=key, validate="many_to_one"
    )
    flags = high.groupby("parent_key").qc_flag.apply(lambda v: ",".join(sorted(set(v))))
    check(set(flags.index) == set(x.index[lost]), "unmapped high-dose stock")
    mcf = dict(
        initial_any_profile=int(x.MCF7.sum()),
        at_levels_4_6=int(low.sum()),
        at_levels_4_6_8=int(masks["MCF7"].sum()),
        lost=int(lost.sum()),
        lost_labels=labels(lost),
        lost_high_dose_flags_by_parent=flags.value_counts().to_dict(),
        regained_at_levels_4_6=int((low & lost).sum()),
        regained_labels=labels(low & lost),
    )
    with np.load(base / "cache_inputs/chemical.npz", allow_pickle=False) as ar:
        check(
            np.array_equal(ar["ids"], x.index) and ar["morgan"].shape == (len(x), 2048),
            "fingerprint axes",
        )
        fp = pd.Series([r.tobytes() for r in np.packbits(ar["morgan"], axis=1)], index=x.index)

    def crossing(mask, query):
        shared = x.loc[mask].groupby(fp.loc[mask]).outer_fold.transform("nunique").gt(1)
        return int((shared & query.loc[mask]).sum())

    by_assay = {e: crossing(x[e].notna(), masks["screening"]) for e in eps}
    folds = {}
    for e in eps:
        z = x[masks["both"] & x[e].notna()]
        folds[e] = {
            int(j): dict(
                n=len(v),
                positive=int(v[e].sum()),
                groups=v.split_group.nunique(),
                largest=v.split_group.value_counts().index[0],
                largest_n=int(v.split_group.value_counts().iloc[0]),
            )
            for j, v in z.groupby("outer_fold")
        }
    return dict(
        scope="Eligibility diagnostics only. No training, inference or prediction files used.",
        pools=pools,
        label_conflicts=conflicts.endpoint.value_counts().reindex(eps, fill_value=0).to_dict(),
        control_wells=controls,
        MCF7=mcf,
        common_cohort_by_outer_fold=folds,
        identical_2048bit_morgan_in_other_folds=dict(
            any_label_parents=crossing(anylabel, anylabel),
            screening_parents_with_identical_same_assay_training_fingerprint=by_assay,
        ),
        screening_no_public_parent_or_scaffold_match=int(
            (masks["screening"] & p.union_parent_or_scaffold.eq(0)).sum()
        ),
        XPert=xpert(root, x, masks, eps, pd.read_table(a / "rna/landmark_map.tsv")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    print(json.dumps(audit(cli.parse_args().project.resolve()), indent=2, allow_nan=False))
