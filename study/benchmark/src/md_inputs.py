"""Read the reference tables from the public MultiDCP release. Limit the archive reader to data tables."""

import sys, tarfile, shutil, hashlib, os, json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "raw/multidcp"
target = {"gene_vector.csv", "adjusted_ccle_tcga_ad_tpm_log2.csv", "all_drugs_l1000.csv"}


def collect():
    path = D / "data.tar.gz"
    assert path.stat().st_size == 11165071812
    dig = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**23), b""):
            dig.update(chunk)
    assert dig.hexdigest() == "4ec703d444f73a9d5138069241aa2a9f"
    seen = set()
    with (
        (D / "members.tsv").open("w") as inventory,
        tarfile.open(path, "r|gz", bufsize=4 * 1024**2) as f,
    ):
        for item in f:
            print(item.name, item.size, sep="\t", file=inventory, flush=True)
            if not item.isfile():
                continue
            name = Path(item.name).name
            if name in target:
                assert name not in seen and 0 < item.size < 1500000000
                seen.add(name)
                p = D / (name + ".part")
                with f.extractfile(item) as infile, p.open("wb") as out:
                    shutil.copyfileobj(infile, out, 2**20)
                assert p.stat().st_size == item.size
                p.replace(D / name)
                print(name, item.size, flush=True)
            elif name in [
                "signature_train_cell_1.csv",
                "signature_train_drug_1.csv",
                "signature_train_1.csv",
                "signature_dev_cell_1.csv",
            ]:
                with f.extractfile(item) as infile:
                    hdr = infile.readline(2**18)
                    assert hdr.endswith(b"\n")
                    (D / (name + ".header")).write_bytes(hdr)
                    if name == "signature_train_cell_1.csv":
                        keys = set()
                        for line in infile:
                            vals = line.split(b",", 5)
                            if len(vals) == 6:
                                keys.add(tuple(vals[:5]))
                        with (D / "training_keys.tsv").open("wb") as out:
                            for row in sorted(keys):
                                out.write(b"\t".join(row) + b"\n")
                    print("Axis", item.name, len(hdr.split(b",")), flush=True)
    assert {"gene_vector.csv", "adjusted_ccle_tcga_ad_tpm_log2.csv"} <= seen


if __name__ == "__main__":
    collect()
