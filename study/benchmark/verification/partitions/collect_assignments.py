"""Read-only extraction from the original fits. Do not import training or splitting code.

The archived validation trace identifies each fit, but does not contain every
row assignment. This optional local extractor reads the original index arrays
and saved validation digests. Verification of the exported digests needs only
the deposited code archive and check_partitions.py.
"""

from pathlib import Path
from hashlib import sha256
import argparse, csv, json, gzip, io, collections
import numpy as np

COLUMNS = (
    "level",
    "model",
    "cohort",
    "endpoint",
    "outer",
    "partition",
    "validation",
    "rate",
    "seed",
    "train_n",
    "query_n",
    "train_sha256",
    "query_sha256",
    "query_context_sha256",
    "query_parent_sha256",
)


def key(values):
    return sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def extract(source, output):
    rows = []
    count = collections.Counter()
    for subset, tag in [("main", ""), ("perm", "Perm")]:
        for file in sorted((source / "rna" / subset).glob("*/*/x*/response.npz")):
            prefix = file.parent
            model, o, part = prefix.relative_to(source / "rna" / subset).parts
            name = model + tag
            summary = json.loads((prefix / "selection.json").read_text())
            assert model == summary["name"] and o == str(summary["outer"])
            assert bool(tag) == summary["perm"]
            assert part == "x" + "".join(str(k) for k in summary["ex"])
            with np.load(file, allow_pickle=False) as fits:
                train, held = fits["tr"], fits["te"]
                trainhash, queryhash = key(train), key(held)
                assert summary["tr_hash"] == trainhash and summary["te_hash"] == queryhash
                assert all(
                    r["tr_hash"] == trainhash and r["train_n"] == len(train)
                    for r in summary["refits"]
                )
                rows.append(
                    (
                        "response",
                        name,
                        "paired",
                        "RNA",
                        o,
                        part,
                        0,
                        -1,
                        0,
                        len(train),
                        len(held),
                        trainhash,
                        queryhash,
                        key(fits["ctx"]),
                        key(fits["mol"]),
                    )
                )
                count["response"] += 1
            for record in sorted(prefix.glob("cv_*.json")):
                _, rate, v, seed = record.stem.split("_")
                cv = json.loads(record.read_text())
                assert int(seed) == cv["seed"] and cv["mode"] == "patience"
                rows.append(
                    (
                        "inner",
                        name,
                        "paired",
                        "RNA",
                        o,
                        part,
                        int(v),
                        int(rate),
                        int(seed),
                        cv["train_n"],
                        cv["val_n"],
                        cv["tr_hash"],
                        cv["va_hash"],
                        "",
                        "",
                    )
                )
                count["inner"] += 1
    print("Read response fits", dict(count), flush=True)
    for file in sorted((source / "local").glob("*/*/x*.npz")):
        branch, fold = file.parent.relative_to(source / "local").parts
        scope, endpoint, outer = fold.split("_")
        cohort = scope + "_" + branch[0]
        with np.load(file, allow_pickle=False) as fits:
            train, held = fits["train"], fits["ix"]
            rows.append(
                (
                    "assay",
                    branch[1:],
                    cohort,
                    endpoint,
                    outer,
                    file.stem,
                    0,
                    -1,
                    0,
                    len(train),
                    len(held),
                    key(train),
                    key(held),
                    "",
                    "",
                )
            )
            count["assay"] += 1
    print("Read original partitions", dict(count), flush=True)
    assert count == {"response": 935, "inner": 20391, "assay": 8460}
    data = io.StringIO()
    writer = csv.writer(data, delimiter="\t", lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)
    raw = gzip.compress(data.getvalue().encode(), mtime=0)
    output.write_bytes(raw)
    print(output.name, len(raw), "bytes", sha256(raw).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not run with -O")
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="Original workspace with rna/ and local/ arrays.")
    p.add_argument("output", type=Path, help="Destination for the gzipped table of digests.")
    args = p.parse_args()
    extract(args.source, args.output)
