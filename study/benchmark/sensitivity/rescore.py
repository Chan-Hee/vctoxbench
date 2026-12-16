"""Apply the unchanged assay readout to response fits from a larger search.

The comparison uses 12 assay-setting combinations, 5 test folds, and 4 updates.
No assay data enter learning-rate selection. Run with the analysis environment.
"""

from __future__ import annotations
import argparse, json, sys, os, multiprocessing
from pathlib import Path
import itertools

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd

UPDATE = {"TunePR": "PR", "TuneLDM": "LDM", "TuneDIC": "DIC", "LoRA": "CG"}


def configure(top):
    os.environ.update(
        W=str(top), PR=str(top / "upstream"), MS=str(top / "study"), VC_FROM_ARCHIVE="1"
    )
    sys.path.insert(0, str(top / "src"))
    import readout as rd

    assert top == rd.W and rd.MS == top / "study"


def fit(args):
    import readout as rd
    from combine import Stacker

    t, archive, smoke = args
    split = rd.Split(*t)
    parts = ["chemical", "core", "CG", *UPDATE]
    for part in parts:
        rd.run((*t, part))
    model = Stacker(split, parts)
    model.process()
    model.finish(rd.W / "scores/wide")
    reference = archive / "scores/all" / (split.key + ".npz")
    hh = "H" if t[0] == "HepaRG" else "F"
    pre = ["Q", "QS"] + ["Q+" + hh + m for m in UPDATE.values()]
    post = ["Q+" + hh + m for m in UPDATE]
    with np.load(reference, allow_pickle=False) as z:
        assert np.array_equal(z["index"], split.test)
        for column in pre + (post if smoke else []):
            assert column in model.scores
            ref = z["pred"][:, z["columns"].tolist().index(column)]
            np.testing.assert_allclose(
                model.scores[column], ref, rtol=0, atol=2e-11, err_msg=split.key + "/" + column
            )
    return pd.DataFrame(
        dict(
            parent_key=rd.ids[split.test],
            outer=t[2],
            cell=t[0],
            endpoint=t[1],
            **{k: model.scores[col] for k, col in zip(UPDATE, post)},
        )
    )


def profiles(args):
    import readout as rd
    from fidelity import stats

    c, model, archive, smoke = args
    out = []
    ci = rd.cells.index(c)
    actual = rd.C / (c + ".npz")
    with np.load(actual, allow_pickle=False) as z:
        i = rd.pos(z["ids"])
        measured = rd.ranked_delta(z["delta"]).mean(1)
    original = pd.read_table(
        archive / "fidelity/per_parent" / f"{c}_{model}.tsv", float_precision="round_trip"
    )
    original = original[original.level == "integrated"].set_index(
        "parent_key", verify_integrity=True
    )
    for fold in range(1, 6):
        path = rd.W / "rna/main" / model / str(fold) / "x/response.npz"
        idx, pred = rd.response_matrix(path, ci)
        use = rd.folds[i, 0] == fold
        assert np.array_equal(idx, i[use])
        v = stats(pred, measured[use], verify=True)
        g = original.loc[rd.ids[idx]]
        assert np.all(g.fold == fold)
        if smoke:
            np.testing.assert_allclose(
                v[["rho", "id"]].to_numpy(), g[["rho", "id"]].to_numpy(), atol=2e-11, rtol=0
            )
        out.append(
            pd.DataFrame(
                dict(
                    cell=c,
                    branch=model,
                    outer=fold,
                    parent_key=rd.ids[idx],
                    rho=v.rho.to_numpy(),
                    identification=v.id.to_numpy(),
                )
            )
        )
    return pd.concat(out, ignore_index=True)


def export(df, path):
    df.to_csv(
        path, index=False, sep="\t", compression=dict(method="gzip", compresslevel=7, mtime=1)
    )


def run(archive, work, dest, j, smoke):
    configure(work)
    import readout as rd

    assert not dest.exists()
    dest.mkdir(parents=True)
    assert all(
        len(list((work / "rna/main" / branch).glob("*/x*/selection.json"))) == 55
        for branch in UPDATE
    )
    cases = list(itertools.product(rd.cells, rd.eps, range(1, 6)))
    with multiprocessing.get_context("fork").Pool(j, maxtasksperchild=8) as pool:
        got = []
        for n, df in enumerate(pool.imap(fit, [(t, archive, smoke) for t in cases])):
            got.append(df)
            if (n + 1) % 5 == 0:
                print(
                    n + 1,
                    "of",
                    len(cases),
                    "score sets. Structural and unadapted references match.",
                    flush=True,
                )
        scores = pd.concat(got, ignore_index=True)
        assert (
            len(scores) == 11097 and not scores.duplicated(["cell", "endpoint", "parent_key"]).any()
        )
        key = list(itertools.product(rd.cells, UPDATE))
        measurements = pd.concat(
            pool.map(profiles, [(c, m, archive, smoke) for c, m in key]), ignore_index=True
        )
        assert (
            len(measurements) == 4 * 2780
            and not measurements.duplicated(["cell", "branch", "parent_key"]).any()
        )
    export(scores, dest / "test_probabilities.tsv.gz")
    export(measurements, dest / "profile_agreement.tsv.gz")
    print(
        len(scores),
        "test records with four paired updates and",
        len(measurements),
        "RNA profile evaluations.",
    )
    if smoke:
        print("Positive control. The original learning rates reproduced all original results.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use a Python interpreter with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "work", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("-j", type=int, default=4)
    parser.add_argument("--check-original", action="store_true")
    p = parser.parse_args()
    run(p.archive.resolve(), p.work.resolve(), p.output.resolve(), p.j, p.check_original)
