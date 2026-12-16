"""Extract public HTTr sample identities used for the HepaRG–MCF-7 feasibility analysis.

Run python extract_cattebeke.py [path_to_output_directory].
Retrieves the original 413 MB Feather archive and compound dictionary into
temporary storage unless their checksum-matching copies exist under --cache.
"""

import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen
import pandas as pd
from pyarrow import feather
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

REVISION = "4a5e510e0b9fdd639b3d2c6e337002c69978e9b1"
BASE = "https://media.githubusercontent.com/media/gcattebeke/Paper_Mechanistically_Interpretable_Toxicity_Prediction/"
FILES = {
    "combo.feather": (
        "data/chemical_httr_assay_aggregated.feather",
        "480f3aad0e84acce7b5affb54fdd9027258e93275de09cf3f21b97971d17cc8a",
    ),
    "SMILES_data.csv": (
        "data/chemical/SMILES_data.csv",
        "a9ee81439c87ba26e891faeb6326105468b4f4326654e9817626af8fa8da6620",
    ),
}


def sha(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for filename, (url, digest) in FILES.items():
        target = cache / filename
        if not target.exists():
            for ref in [REVISION, "main"]:
                try:
                    with (
                        urlopen(BASE + ref + "/" + url, timeout=240) as src,
                        tempfile.NamedTemporaryFile(dir=cache, delete=False) as dst,
                    ):
                        for chunk in iter(lambda: src.read(1048576), b""):
                            dst.write(chunk)
                    if sha(dst.name) != digest:
                        Path(dst.name).unlink()
                        raise ValueError("Input signature mismatch")
                    Path(dst.name).replace(target)
                    break
                except Exception:
                    if ref == "main":
                        raise
        if sha(target) != digest:
            raise ValueError(f"Source differs from pinned object. Inspect {target}")


def parent(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if "." in smiles:
        mol = rdMolStandardize.FragmentParent(mol)
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def main(cache, out):
    fetch(cache)
    out.mkdir(exist_ok=True, parents=True)
    a = feather.read_table(
        cache / "combo.feather", columns=["outcome_id", "cell_type", "epa_sample_id"]
    ).to_pandas()
    sm = pd.read_csv(cache / "SMILES_data.csv")
    a = a.rename(columns={"outcome_id": "dtxsid"}).merge(
        sm.rename(columns={"dsstox_substance_id": "dtxsid"}),
        on="dtxsid",
        how="left",
        validate="many_to_one",
    )
    assert len(a) == 4142 and a.dtxsid.nunique() == 2061 and a.SMILES.notna().all()
    with rdBase.BlockLogs():
        keys = {s: parent(s) for s in a.SMILES.unique()}
    a["parent_key"] = a.SMILES.map(keys)
    assert set(a.loc[a.parent_key.isna(), "dtxsid"]) == {"DTXSID5027932"}
    a.to_csv(out / "joined_keys.tsv", sep="\t", index=False)
    h = a[a.cell_type == "HepRG"].dropna(subset=["parent_key"])
    m = a[a.cell_type == "MCF7"].dropna(subset=["parent_key"])
    hc, mc = set(h.parent_key), set(m.parent_key)
    exact = h[h.dtxsid.isin(m.dtxsid)].parent_key.unique()
    assert (len(hc), len(mc), len(hc & mc), len(hc | mc), len(exact)) == (
        1161,
        1653,
        827,
        1987,
        821,
    )
    print(
        "HepaRG",
        len(hc),
        "MCF-7",
        len(mc),
        "common",
        len(hc & mc),
        "union",
        len(hc | mc),
        "shared DTXSID parent keys",
        len(exact),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path.cwd())
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        main(args.cache if args.cache else Path(work), args.output)
