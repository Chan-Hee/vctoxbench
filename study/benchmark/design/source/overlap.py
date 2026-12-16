"""Read-only compound overlap audit. Run python -B overlap.py [--project ROOT] [--out DIR]."""

import argparse
import csv
import hashlib
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2] / "upstream")
args.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
opt = args.parse_args()
root = opt.project.resolve()
ana = root / "deliverables/VC_QSAR_AoT_20261214/analysis"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ana))
from prep_panel import identity, scaffold, rdBase

dest = opt.out.resolve()
dest.mkdir(exist_ok=True, parents=True)
files = {
    "panel": ana / "panel/compounds.tsv",
    "tier": ana / "checks/tier_eligibility.tsv",
    "GSE296254": root / "outputs/finetuning_v13/GSE296254/pairs.tsv",
    "PRnet": root / "outputs/models/PRnet_training_structures.tsv",
    "LDM": root / "outputs/models/LDM_training_structures.tsv",
    "DeepICER": root / "models/additional_v4/DeepICER/data/cp_cc05_filter_cell_splited.csv",
    "chemistry": ana / "prep_panel.py",
}


def read(name):
    p = files[name]
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="," if p.suffix == ".csv" else "\t")


def save(name, rows):
    with (dest / (name + ".tsv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@lru_cache(None)
def standardize(smi):
    k, s = identity(smi)
    return (k, scaffold(s, k)) if k else (None, None)


panel = {r["parent_key"]: r for r in read("panel")}
tier = {r["parent_key"]: r for r in read("tier")}
assert set(tier) == set(panel)
groups = {
    c: {
        k
        for k, v in tier.items()
        if v[c] == "1" and (c != "screening" or panel[k]["any_primary"] == "1")
    }
    for c in ["HepaRG", "MCF7", "both", "either", "screening"]
}
assert list(map(len, groups.values())) == [1159, 1621, 816, 1964, 9361]
groups["all_eligible"] = groups["either"] | groups["screening"]
groups["panel_all"] = set(panel)
assert len(groups["all_eligible"]) == 11325
refs = {}
meta = {}
with rdBase.BlockLogs():
    for name in ("PRnet", "LDM", "DeepICER"):
        if name == "DeepICER":
            rows = [r["i_SMILES"] for r in read(name) if r["random_column"] == "train"]
        else:
            rows = [r["smiles"] for r in read(name) if r["in_training_split"] == "True"]
        pairs = {standardize(s) for s in sorted(set(rows))}
        parents = {k for k, s in pairs if k}
        scafs = {s for k, s in pairs if s}
        refs[name] = (parents, scafs)
        meta[name] = dict(
            listed_training_rows=len(rows),
            distinct_SMILES=len(set(rows)),
            unmapped_distinct_SMILES=sum(not standardize(s)[0] for s in set(rows)),
            parent_count=len(parents),
            scaffold_count=len(scafs),
        )
    test_rows = [r for r in read("GSE296254") if r["treatment_role"] == "test sample"]
    assert all(r["QCstatus"] == "pass_technical_QC" for r in test_rows)
    ext = {standardize(r["smiles"]) for r in test_rows}
    assert all(standardize(r["smiles"])[0] == r["compound_structure_key"] for r in test_rows)
    assert len(ext) == len(dict(ext)) == 310
    ext = dict(ext)
groups["GSE296254"] = set(ext)
all_models = list(refs)
out = []
for cohort, keys in groups.items():
    for k in sorted(keys):
        s = ext[k] if cohort == "GSE296254" else panel[k]["scaffold_key"]
        row = dict(cohort=cohort, parent_key=k, scaffold_key=s)
        for name, (p, q) in refs.items():
            row[name + "_parent"] = int(k in p)
            row[name + "_scaffold"] = int(s in q)
        row["parent_matches"] = sum(row[n + "_parent"] for n in all_models)
        row["scaffold_matches"] = sum(row[n + "_scaffold"] for n in all_models)
        out.append(row)
save("overlap_flags", [r for r in out if r["cohort"] in ("either", "screening", "GSE296254")])
summary = []
for cohort in groups:
    rows = [r for r in out if r["cohort"] == cohort]
    for size in (1, 2, 3):
        for comb in itertools.combinations(all_models, size):
            pf = [sum(r[n + "_parent"] for n in comb) for r in rows]
            sf = [sum(r[n + "_scaffold"] for n in comb) for r in rows]
            summary.append(
                dict(
                    cohort=cohort,
                    model_set="+".join(comb),
                    n=len(rows),
                    any_parent_overlap=sum(x > 0 for x in pf),
                    all_parent_overlap=sum(x == size for x in pf),
                    parent_overlap_exactly_2=pf.count(2),
                    parent_overlap_exactly_3=pf.count(3),
                    any_scaffold_overlap=sum(x > 0 for x in sf),
                    unseen_parent=pf.count(0),
                    unseen_parent_and_scaffold=sum(x == y == 0 for x, y in zip(pf, sf)),
                )
            )
save("overlap_counts", summary)
strict = []
strict_flags = []
for base in ["none", "either", "screening", "all_eligible", "panel_all"]:
    for models in [[], ["PRnet", "LDM"], all_models]:
        p = set(groups.get(base, set()))
        s = {panel[k]["scaffold_key"] for k in p}
        for m in models:
            p |= refs[m][0]
            s |= refs[m][1]
        unseen = [k for k in sorted(ext) if k not in p]
        different = [k for k in unseen if ext[k] not in s]
        strict.append(
            dict(
                excluded_panel=base,
                excluded_models="+".join(models) or "none",
                n=len(ext),
                parent_overlap=len(ext) - len(unseen),
                unseen_parent=len(unseen),
                unseen_parent_and_scaffold=len(different),
                distinct_scaffolds=len({ext[k] for k in different}),
            )
        )
        if base in ("either", "all_eligible", "panel_all") and models == all_models:
            strict_flags.extend(
                dict(
                    excluded_panel=base,
                    parent_key=k,
                    unseen_parent=int(k in unseen),
                    unseen_parent_and_scaffold=int(k in different),
                )
                for k in sorted(ext)
            )
save("external_counts", strict)
save("external_flags_three_models", strict_flags)
info = dict(
    rdkit=rdBase.rdkitVersion,
    model_metadata=meta,
    input_sha256={
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()
    },
    cohort_note="either is three-dose eligible RNA. screening uses any primary label. all_eligible combines these. panel_all uses all registered parents, even if ineligible. The GSE296254 test subset excludes control and reference records and uses prior structure and technical QC only.",
    caveat="These are listed training splits. Exact membership of public checkpoints is unverified. Scaffold matches use representative panel scaffold_key and all listed training scaffolds. No RNA values, model predictions or toxicity outcomes are used. Counts concern parent structures unless labeled otherwise.",
    external_test_records=len(test_rows),
    external_parent_count=len(ext),
)
(dest / "overlap_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(meta, indent=2))
for r in summary:
    if r["model_set"] == "+".join(all_models):
        print(r)
print(strict[-6:])
