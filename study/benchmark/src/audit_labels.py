"""Reconcile the official challenge SDF and prepared calls by standardized parent."""

import numpy as np, pandas as pd, zipfile, sys, os, re, json, hashlib
from pathlib import Path
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

w = Path(__file__).resolve().parents[1]
ms = Path(os.environ["MS"])
sys.path.insert(0, str(ms / "analysis"))
from prep_panel import TOX, collapse, identity, read

keys = list(TOX.values())[:4]
o = ms / "analysis/panel"
df = pd.read_table(o / "compounds.tsv").set_index("parent_key")
p = w / "raw/ncats_original"
with zipfile.ZipFile(p) as z:
    s = z.read("tox21_10k_data_all.sdf").decode("latin1")
blocks = s.strip().split("$$$$")
rows = []
with rdBase.BlockLogs():
    for b in blocks:
        if not b.strip():
            continue
        # Keep the final SDF property even when its value ends the block.
        b = b.strip("\n\r") + "\n"
        m = Chem.MolFromMolBlock(
            b.split("M  END")[0] + "M  END\n", removeHs=True, sanitize=True, strictParsing=False
        )
        if m is not None:
            smiles = Chem.MolToSmiles(m)
            pk = identity(smiles)[0]
        else:
            pk = None
        row = {TOX[k]: int(v) for k, v in re.findall("> +<([^>]+)>.*?\n([01])\r?\n", b) if k in TOX}
        rows.append(dict(parent_key=pk, **row))
a = pd.DataFrame(rows)
audit = []
bad = []
official = collapse(a, keys, "NCATS", audit, bad)
dist = read(w / "raw/tox21.csv.gz").rename(columns=TOX)
with rdBase.BlockLogs():
    dist["parent_key"] = dist.smiles.map(lambda s: identity(s)[0])
d = collapse(dist, keys, "DeepChem", audit, bad)
pd.testing.assert_frame_equal(d.reindex(df.index), df[keys], check_dtype=False)
r = official.reindex(df.index)
match = df[keys].eq(r) & df[keys].notna()
dis = df[keys].ne(r) & df[keys].notna() & r.notna()
result = pd.DataFrame(
    {
        "panel": df[keys].count(),
        "panel_positive": df[keys].sum().astype(int),
        "NCATS_parent_calls": official.count(),
        "agree": match.sum(),
        "opposite": dis.sum(),
        "no_NCATS_consensus": (df[keys].notna() & r.isna()).sum(),
    }
)
print(result)
out = w / "validation"
result.to_csv(out / "ncats.tsv", sep="\t")
pd.DataFrame(audit).to_csv(out / "label_sources.tsv", sep="\t", index=False)
match.astype(int).to_csv(out / "ncats_mask.tsv", sep="\t")
ldh = read(w / "raw/ldh.tsv").rename(columns={"hitc": "LDH"})
ames = read(ms / "input_metadata/Ames_train_valid.tsv").rename(columns={"y": "Ames"})
for kind, x in [("LDH", ldh), ("Ames", ames)]:
    if "parent_key" not in x:
        with rdBase.BlockLogs():
            x["parent_key"] = x.smiles.map(lambda s: identity(s)[0])
    y = collapse(x, [kind], kind, audit, bad)
    pd.testing.assert_frame_equal(y.reindex(df.index), df[[kind]], check_dtype=False)
print("PASS direct recomputation of development labels and distributed calls", len(rows))
(out / "ncats.json").write_text(
    json.dumps(
        dict(
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            source="https://tripod.nih.gov/tox21/challenge/download?id=tox21_10k_data_allsdf&sec=",
            n_sdf=len(a),
            n_dist=len(dist),
            rdkit=rdBase.rdkitVersion,
            audit=[{k: str(v) for k, v in row.items()} for row in audit],
        ),
        indent=2,
    )
)
