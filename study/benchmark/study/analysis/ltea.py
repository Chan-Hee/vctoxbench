"""Public LTEA labels from Franzosa et al."""

from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
import hashlib
import pandas as pd
import numpy as np
from rdkit import Chem, rdBase

HERE = Path(__file__).resolve().parent

SUPP = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7840683.1/41540_2020_166_MOESM2_ESM.xlsx"
EPA = "https://gaftp.epa.gov/comptox/CCTE_Publication_Data/CCED_Publication_Data/Wambaugh/ToxCast_LTEA/LTEA_Level5_20191119.zip"


def download(url):
    if url == EPA:
        # EPA's 25 MB ZIP is served via HTTP byte ranges. Fetch 5 ranges in memory.
        def read_part(section):
            start, end = section
            req = Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req, timeout=120) as stream:
                if stream.status != 206:
                    raise ValueError("EPA source no longer accepts range requests")
                return stream.read()

        length = 25853384
        width = (length + 4) // 5
        sections = [(i, min(i + width, length) - 1) for i in range(0, length, width)]
        with ThreadPoolExecutor(5) as pool:
            data = b"".join(pool.map(read_part, sections))
    else:
        with urlopen(url, timeout=120) as stream:
            data = stream.read()
    print(url, hashlib.sha256(data).hexdigest())
    assert (
        hashlib.sha256(data).hexdigest()
        == {
            EPA: "e0fa2ab1e6a9a3d5ee41b666aaa969171bcb5f2c9b5fb9b83d03d237db8e6ab8",
            SUPP: "f9ab88992d590c485fdcd61a0eef317c181e4d7c145f6073694256be53c5c3db",
        }[url]
    )
    return ZipFile(BytesIO(data))


def load_assay():
    with download(SUPP) as wb:
        ss = [
            "".join(v.itertext())
            for v in ET.fromstring(wb.read("xl/sharedStrings.xml")).findall("{*}si")
        ]

        def read_sheet(number):
            sheet = ET.fromstring(wb.read(f"xl/worksheets/sheet{number}.xml"))
            for row in sheet.findall(".//{*}row"):
                values = []
                for cell in row.findall("{*}c"):
                    text = cell.findtext("{*}v")
                    values.append(ss[int(text)] if cell.get("t") == "s" else text)
                if any(values):
                    yield values

        rr = list(read_sheet(7))
        chemicals = pd.DataFrame(rr[3:], columns=rr[2])
        rr = list(read_sheet(8))
        assert rr[2][4] == "Cpd" and rr[2][-2] == "% Total Lysis"
        raw = []
        for row in rr[3:]:
            if row[4].startswith("TX"):
                # Some rows store an extra unit field after concentration.
                assert row[-9] == "LDH" and row[-1].endswith(".jpg")
                raw.append((row[4], float(row[5]), float(row[-2])))
        ldh = pd.DataFrame(raw, columns=["SAMPLE_ID", "ldh_uM", "lysis_pct"])
    m = ldh.merge(chemicals.dropna(subset=["SAMPLE_ID"]), on="SAMPLE_ID", validate="many_to_one")
    assert len(m) == 16960 and m.DTXSID.nunique() == 1060
    return m


def key(smiles):
    if pd.isna(smiles) or smiles in ("-", ""):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        value = Chem.MolToInchiKey(mol)
        if value:
            return value.split("-")[0]
    return None


def labelled_ldh():
    m = load_assay()
    with rdBase.BlockLogs():
        keys = {s: key(s) for s in m.QSAR_READY_SMILES.dropna().unique()}
    m["parent_key"] = m.QSAR_READY_SMILES.map(keys)
    assert m.parent_key.nunique() == 1001
    with download(EPA) as archive, archive.open("LTEA_Level5_20191119.csv") as stream:
        l5 = pd.read_csv(stream, usecols=["aenm", "spid", "hitc"])
    hit = l5.loc[l5.aenm.str.contains("LDH|cytotox", case=False)].copy()
    print(hit.groupby(["aenm", "hitc"]).size())
    if hit.aenm.nunique() != 1:
        print(l5.aenm.unique())
        raise ValueError("Expected a single LDH assay")
    hit = hit[["spid", "hitc"]].rename(columns={"spid": "SAMPLE_ID"})
    assert hit.SAMPLE_ID.is_unique
    m = m.merge(hit, on="SAMPLE_ID", how="left", validate="many_to_one")
    assert m.hitc.isin([0, 1]).all()
    return m
