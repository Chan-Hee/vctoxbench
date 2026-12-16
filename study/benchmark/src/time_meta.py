"""MCF-7 paired medium and duration diagnostic. These are companion releases of one pilot."""

from base import *
import gzip, re

D = W / "raw/time"


def parse(series):
    found = []
    with gzip.open(D / (series + "_family.soft.gz"), "rt", encoding="latin-1") as fh:
        for row in fh:
            if row.startswith("^SAMPLE"):
                q = {"study": series}
                found.append(q)
            if row.startswith("!Sample_characteristics_ch1"):
                key, name = row.strip().split(" = ", 1)[-1].split(": ", 1)
                q[key] = name
            if row.startswith("!Sample_title"):
                q["title"] = row.strip().split(" = ")[-1]
            if row.startswith("!Sample_geo_accession"):
                q["gsm"] = row.strip().split(" = ")[-1]
    t = pd.DataFrame(found)
    print(series, len(t), list(t.columns), flush=True)
    t = t.rename(
        columns={
            "cell line": "cell",
            "assay plate": "plate",
            "assay plate well": "well",
            "chemical name": "compound",
            "chemical sample id": "epa_sample_id",
            "chemical concentration": "conc",
            "dose level": "tier",
            "exposure time": "time",
        }
    )
    t["id"] = t.plate + "_" + t.well
    assert t.gsm.is_unique and t.id.is_unique
    return t


if __name__ == "__main__":
    t = pd.concat([parse(k) for k in ["GSE162855", "GSE249377"]], ignore_index=True)
    print(t.groupby(["media", "time"]).size(), t.id.duplicated().sum(), t.plate.nunique())
    print("chemical controls", t["compound"].value_counts().head(8))
    print(t["treatment"].value_counts().head(6))
    a = pd.read_table(A / "panel/samples.tsv")
    print("shared ids", t.id.isin(a.sample_id).sum(), "plates", t.plate.isin(a.plate_id).sum())
    u = t.groupby(["compound", "epa_sample_id"]).size().reset_index(name="n")
    z = a[["epa_sample_id", "parent_key", "dtxsid"]].drop_duplicates()
    v = u.merge(z, on="epa_sample_id", how="left", validate="many_to_one")
    print("chemicals matched", v.parent_key.nunique(), len(v))
    print(v[v.parent_key.isna()][["compound", "epa_sample_id", "n"]].to_string(index=False))
    t.to_csv(D / "samples.tsv", sep="\t", index=False)
    v.to_csv(D / "stock.tsv", sep="\t", index=False)
