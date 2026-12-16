"""Reconstruct parent, structural-group and validation assignments without any model code.

Run with a local copy of the original ESM_4.zip and the tabulated SHA-256
digests supplied here. Python 3.11 and NumPy are sufficient. No fitting is done.
"""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = {101, 202, 303}
CONTEXT = ("HepaRG", "MCF7")
ASSAYS = ("LDH", "Ames", "ARE", "MMP", "AhR", "ERa")


def key(arr):
    return sha256(np.asarray(arr, dtype="<i8").tobytes()).hexdigest()


def read_tsv(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t")


def run(archive, records_path):
    def raw(fn):
        content = archive.read("benchmark/" + fn)
        if sha256(content).hexdigest() != manifest[fn]:
            raise ValueError("Corrupt analysis file " + fn)
        return content

    def arrays(fn):
        return np.load(io.BytesIO(raw(fn)), allow_pickle=False)

    manifest = {
        f: h
        for h, f in (
            s.split("  ", 1) for s in archive.read("benchmark/SHA256SUMS").decode().splitlines()
        )
    }
    panel = list(read_tsv(raw("study/analysis/panel/compounds.tsv")))
    settings = list(read_tsv(raw("study/analysis/checks/tier_eligibility.tsv")))
    n = len(panel)
    parent = {r["parent_key"]: j for j, r in enumerate(panel)}
    assert n == 11459 == len(parent) == len(settings)
    assert list(parent) == [r["parent_key"] for r in settings]
    outer = np.array([int(r["outer_fold"]) for r in panel])
    codes = np.array([[int(r[f"inner_{o}"]) for r in panel] for o in range(1, 6)])
    # One immutable assignment for every alias connected by a structural group.
    by_group = {}
    by_scaffold = {}
    for i, r in enumerate(panel):
        group = r["split_group"]
        assignment = (outer[i], *codes[:, i])
        assert by_group.setdefault(group, assignment) == assignment
        assert by_scaffold.setdefault(r["scaffold_key"], group) == group
        assert int(settings[i]["outer_fold"]) == outer[i]
    assert len(by_group) == 5391
    groups = np.unique([r["split_group"] for r in panel], return_inverse=True)[1].ravel()
    for block in range(5):
        np.testing.assert_array_equal(codes[block] == 0, outer == block + 1)
        assert set(codes[block]) == set(range(5))
    paired = []
    for c in CONTEXT:
        with arrays("study/cache_inputs/" + c + ".npz") as m:
            ii = np.array([parent[k] for k in m["ids"]])
        expected = np.flatnonzero([r[c] == "1" for r in settings])
        np.testing.assert_array_equal(ii, expected)
        paired.append(ii)
    assay_mol = np.arange(n)
    rna_mol = np.concatenate(paired)
    rna_cell = np.repeat([0, 1], [len(v) for v in paired])
    assert len(rna_mol) == 2780 and np.unique(rna_mol).size == 1964
    both = np.flatnonzero([r["both"] == "1" for r in settings])
    np.testing.assert_array_equal(np.intersect1d(*paired), both)
    assert len(both) == 816
    print("Verified all 11,459 parent assignments in 5,391 linked structural groups.", flush=True)

    @lru_cache(None)
    def eligible(scope, endpoint):
        if scope == "paired":
            assert endpoint == "RNA"
            return np.ones(len(rna_mol), bool)
        assert scope in (*CONTEXT, "both") and endpoint in ASSAYS
        return np.asarray(
            [
                a[scope] == "1" and b[endpoint] in ("0", "1", "0.0", "1.0")
                for a, b in zip(settings, panel)
            ]
        )

    @lru_cache(None)
    def part(scope, endpoint, o, ex):
        unit = rna_mol if scope == "paired" else assay_mol
        eligible_here = eligible(scope, endpoint)
        digit = codes[o - 1, unit]
        omitted = [int(q) for q in ex[1:]]
        assert ex.startswith("x") and len(omitted) <= 2 and omitted == sorted(set(omitted))
        assert set(omitted) <= set(range(1, 5))
        is_held = np.isin(digit, omitted) if omitted else digit == 0
        a = np.flatnonzero(eligible_here & (digit != 0) & ~is_held)
        b = np.flatnonzero(eligible_here & is_held)
        assert a.size and b.size
        assert not set(groups[unit[a]]).intersection(groups[unit[b]])
        assert not np.any(outer[unit[a]] == o)
        if omitted:
            assert not np.any(outer[unit[b]] == o)
        else:
            assert np.all(outer[unit[b]] == o)
        return a, b

    @lru_cache(None)
    def identity(scope, endpoint, o, ex, v):
        unit = rna_mol if scope == "paired" else assay_mol
        a, b = part(scope, endpoint, o, ex)
        if v:
            hold = codes[o - 1, unit[a]] == v
            a, b = a[~hold], a[hold]
            assert a.size and b.size
            assert not set(groups[unit[a]]).intersection(groups[unit[b]])
        ret = (a.size, b.size, key(a), key(b))
        if scope == "paired" and v == 0:
            ret += key(rna_cell[b]), key(rna_mol[b])
        return ret

    masks = Counter()

    def identify(d):
        return (d["model"], d["cohort"], d["endpoint"], int(d["outer"]), d["partition"])

    seen = set()
    refits = {}
    for typ in ("response", "assay"):
        for row in read_tsv(gzip.decompress(raw("validation/training_" + typ + ".tsv.gz"))):
            k = identify(row)
            v = int(row["validation"])
            ntr = int(row["n"])
            nv = int(row["n_val"])
            scope = k[1].split("_")[0]
            train, query = identity(scope, *k[2:], v)[:2]
            assert ntr == train and nv == (query if v else 0), (typ, k, v, ntr, nv, train, query)
            if v:
                masks[typ + "_validation_sizes"] += 1
                if typ == "response":
                    match = ("inner", *k, v, int(row["rate_index"]), int(row["seed"]))
                    assert match not in seen
                    seen.add(match)
            else:
                seeds = refits.setdefault((typ, *k), set())
                assert int(row["seed"]) not in seeds
                seeds.add(int(row["seed"]))
    assert all(m == SEEDS for m in refits.values())
    seen.update([(*k, 0, -1, 0) for k in refits])
    for saved in read_tsv(gzip.decompress(records_path.read_bytes())):
        k = identify(saved)
        level = saved["level"]
        v = int(saved["validation"])
        match = (level, *k, v, int(saved["rate"]), int(saved["seed"]))
        if match not in seen:
            raise ValueError(f"Unexpected assignment {match}")
        seen.remove(match)
        check = identity(k[1].split("_")[0], *k[2:], v)
        result = (
            int(saved["train_n"]),
            int(saved["query_n"]),
            saved["train_sha256"],
            saved["query_sha256"],
        )
        if level == "response":
            result += saved["query_context_sha256"], saved["query_parent_sha256"]
        assert check == result, match
        masks[level + "_assignment_pairs"] += 1
    if seen:
        raise ValueError(f"{len(seen)} missing original index checks")
    print(
        "Matched all original fit and query digests and all archived validation counts for the RNA branches.",
        flush=True,
    )

    tested = set()
    for cell in CONTEXT:
        for endpoint in ASSAYS:
            eligible_set = set(np.flatnonzero(eligible(cell, endpoint)))
            folded = set()
            for outer_fold in range(1, 6):
                stem = f"{cell}_{endpoint}_{outer_fold}"
                with arrays("scores/all/" + stem + ".npz") as scores:
                    idx = scores["index"]
                    assert len(idx) == scores["pred"].shape[0] and not folded.intersection(idx)
                    np.testing.assert_array_equal(idx, part(cell, endpoint, outer_fold, "x")[1])
                    folded.update(idx.tolist())
                    masks["outer_predictions"] += len(idx)
                for branch in ["graph", "classic"]:
                    with arrays("qfit/" + stem + "_" + branch + ".npz") as model:
                        labels = [name[:-3] for name in model.files if name.endswith("_ix")]
                        assert len(labels) == (5 if branch == "graph" else 11)
                        for label in labels:
                            _, ix = part(cell, endpoint, outer_fold, label)
                            np.testing.assert_array_equal(ix, model[label + "_ix"])
                            masks[branch + "_query_assignments"] += 1
                        if branch == "graph":
                            for tag in labels:
                                for v in range(1, 5):
                                    if str(v) in tag:
                                        continue
                                    size = identity(cell, endpoint, outer_fold, tag, v)[1]
                                    assert model[tag + "v" + str(v)].shape == (3, size)
                                    masks["graph_inner_prediction_sizes"] += 1
            assert folded == eligible_set
            tested.update(folded)
    masks["tested_parents"] = len(tested)
    masks["tested_structural_groups"] = len(set(groups[list(tested)]))
    assert masks == {
        "response_validation_sizes": 20391,
        "assay_validation_sizes": 66960,
        "response_assignment_pairs": 935,
        "inner_assignment_pairs": 20391,
        "assay_assignment_pairs": 8460,
        "outer_predictions": 11097,
        "classic_query_assignments": 660,
        "graph_query_assignments": 300,
        "graph_inner_prediction_sizes": 960,
        "tested_parents": 1839,
        "tested_structural_groups": 1068,
    }
    return dict(sorted(masks.items()))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions for this audit.")
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path, help="Path to the complete ESM_4.zip file.")
    p.add_argument("--records", type=Path, default=HERE / "original_assignments.tsv.gz")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    with ZipFile(args.archive) as z:
        report = run(z, args.records)
    summary = json.dumps(report, indent=2) + "\n"
    print(summary, end="")
    if args.output:
        args.output.write_text(summary)
