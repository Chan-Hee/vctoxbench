"""Reconcile bundled DeepICER Entrez IDs and output symbols with shared observed genes."""

from pathlib import Path
from collections import Counter
import argparse, csv, json

p = argparse.ArgumentParser()
p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2] / "upstream")
p.add_argument("--out", type=Path, default=Path("."))
a = p.parse_args()
root = a.project.resolve()


def rows(p, d=","):
    with p.open() as f:
        return list(csv.DictReader(f, delimiter=d))


repo = root / "models/additional_v4/DeepICER/data"
lm = rows(repo / "lm_info.csv")
splits = rows(repo / "cp_cc05_filter_cell_splited.csv")
axis = rows(
    root / "deliverables/VC_QSAR_AoT_20261214/analysis/models_audit/landmark_order.tsv", "\t"
)
with (repo / "gene_feature_revised.csv").open() as f:
    order = sorted(row[0] for row in csv.reader(f))
assert (
    len(lm)
    == len(axis)
    == len(order)
    == len(set(order))
    == len(set(r["pr_gene_id"] for r in lm))
    == 978
)
assert [x["pr_gene_symbol"] for x in lm] == [y["prnet_gene_symbol"] for y in axis]
out = []
for r, s in zip(lm, axis):
    if s["both_observed"] == "True":
        out.append(
            dict(
                common_index=len(out),
                deepicer_output_index=order.index(r["pr_gene_symbol"]),
                prnet_index=s["model_gene_index"],
                symbol=r["pr_gene_symbol"],
                entrez_id=r["pr_gene_id"],
                hgnc_id=s["hgnc_id"],
            )
        )
assert len(out) == len(set(x["hgnc_id"] for x in out)) == 969
a.out.mkdir(parents=True, exist_ok=True)
with (a.out / "deepicer_axis969.tsv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter="\t")
    w.writeheader()
    w.writerows(out)
d = dict(
    entrez_unique=len(lm),
    shared_hgnc=len(out),
    index_base=0,
    public_split_rows=Counter(r["random_column"] for r in splits),
    MCF7_split_rows=Counter(r["random_column"] for r in splits if r["cell_iname"] == "MCF7"),
    train_distinct_smiles=len({r["i_SMILES"] for r in splits if r["random_column"] == "train"}),
    caveat="Public split counts are exposure records. No confirmed checkpoint membership. Distinct SMILES are not canonical parent counts.",
)
print(d)
(a.out / "deepicer_axes.json").write_text(json.dumps(d, indent=2) + "\n")
