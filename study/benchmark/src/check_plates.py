"""Validate the factorial summaries independently of the figure and numpy reduction."""

from pathlib import Path
import csv
import math
import json
from collections import defaultdict

W = Path(__file__).resolve().parents[1]


def check(suffix):
    with open(W / "stats" / ("plate_factorial" + suffix + ".tsv"), newline="") as f:
        reference = list(csv.DictReader(f, delimiter="\t"))
    fields = list(reference[0])[7:]
    assert len(fields) == 8
    key = lambda r: (r["model"], r["drug"], int(r["shared"]))
    actors = {"PR", "Mean", "LDM"} if suffix == "" else {"PR", "Mean"}
    expect = {
        (m, s, k)
        for m in actors
        for s in (["plate"] if m == "Mean" else ["plate", "swap"])
        for k in [0, 1]
    }
    assert set(map(key, reference)) == expect and len(reference) == len(expect)
    rows = defaultdict(dict)
    with open(W / "profiles/lincs" / ("factorial_by_parent" + suffix + ".tsv"), newline="") as f:
        for line in csv.DictReader(f, delimiter="\t"):
            ident = int(line["parent_index"])
            group = rows[key(line)]
            assert ident not in group
            group[ident] = tuple(float(line[k]) for k in fields)
    assert set(rows) == expect
    errors = []
    for r in reference:
        a = rows[key(r)]
        assert (
            len(a) == int(r["parents"]) == 4865
            and int(r["plate_pairs"]) == 6552
            and int(r["units"]) == 25179
        )
        assert set(a) == set(rows["PR", "plate", 1])
        for j, col in enumerate(fields):
            m = math.fsum(x[j] for x in a.values()) / len(a)
            errors.append(abs(float(r[col]) - m))
    assert max(errors) < 1e-12
    return {
        "file": "plate_factorial" + suffix + ".tsv",
        "n_groups": len(expect),
        "compounds": 4865,
        "total_checks": len(errors),
        "max_error": max(errors),
    }


if __name__ == "__main__":
    result = [check(x) for x in ["", "_PRscale"]]
    out = W / "validation/plates"
    out.mkdir(exist_ok=True, parents=True)
    (out / "parent_check.json").write_text(json.dumps(result, indent=2))
    print(result)
