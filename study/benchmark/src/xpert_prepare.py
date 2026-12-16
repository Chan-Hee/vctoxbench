"""Verify the published XPert vocabulary without unpickling executable objects.
There is no prediction for off-dictionary compounds."""

from base import *
import pickletools
from rdkit import Chem, rdBase
import ast

repos = P / "models/additional_20261201/XPert"
source = repos / "processed_data/all_drugs_idx2smi_8981.npy"
assert sha(source) == "88daac73b220ac47bc093c163e5bcfd4b928c6d454568a8be2ae63b98ca6ebfb"
with source.open("rb") as g:
    assert np.lib.format.read_magic(g) == (1, 0)
    np.lib.format.read_array_header_1_0(g)
    pairs = [(a.name, v) for a, v, _ in pickletools.genops(g.read())]
    names = [(pairs[j - 1][1], s) for j, (c, s) in enumerate(pairs) if c == "BINUNICODE"][2:]
assert len(names) == 8981 and [k for k, s in names] == list(range(8981))


def key(s):
    mol = Chem.MolFromSmiles(s)
    return None if mol is None else Chem.MolToSmiles(mol, isomericSmiles=True)


lookup = {}
with rdBase.BlockLogs():
    for j, s in names:
        q = key(s)
        if q is not None:
            lookup.setdefault(q, []).append(j)
supports = []
for cell in cells:
    tab = pd.read_table(C / f"matched_{cell}.tsv")
    tab["canonical"] = tab.smiles.apply(key)
    tab = tab.loc[tab.canonical.isin(lookup)].copy()
    tab["lookup"] = tab.canonical.map(lambda q: lookup[q][0])
    tab["multiple"] = tab.canonical.map(lambda q: int(len(lookup[q]) > 1))
    tab["drug_id"] = tab["lookup"]
    supports.append(tab.drop_duplicates("parent_key"))
    d = {}
    source0 = next(
        n
        for n in ast.parse((repos / "datasets/MyDataset.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "assign_pert_dose_corrected"
    )
    exec(compile(ast.Module(body=[source0], type_ignores=[]), "MyDataset.py", "exec"), d)
    tab["dose_id"] = tab.dose_uM.astype("f4").apply(d["assign_pert_dose_corrected"])
    tab["time_id"] = tab.exposure_h.map({3: 0, 6: 1, 24: 2})
    assert tab[["time_id", "dose_id"]].notna().all().all()
    tab.to_csv(W / "raw/xpert" / f"{cell}.tsv", sep="\t", index=False)
    sel = index.isin(tab.parent_key)
    print(cell, int(sel.sum()), "multi", tab[tab.multiple == 1].parent_key.nunique(), flush=True)
    for ep in eps:
        y = f[ep].values
        use = sel & np.isfinite(y)
        ts = []
        for o in range(1, 6):
            for j in range(1, 5):
                ts.append(np.sum((folds[:, o] == j) & use & (y == 1)))
        print(ep, int(use.sum()), int(y[use].sum()), "min positive inner", min(ts), flush=True)
over = pd.concat(supports).drop_duplicates("parent_key")
assert len(over) == 311
print("ids", len(np.unique(over.drug_id)), len(over), flush=True)
