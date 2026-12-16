"""Re-evaluate every neural fit using only the logged losses.
Verify decay/patience, true minima, model restoration, split membership, learning-rate and refit choices.
"""

from base import *
import argparse, hashlib, itertools, math, csv
from collections import defaultdict

q = W / "validation"
rates = {}
patience = cfg["fit"]["patience"]
tol = cfg["fit"]["min_delta"]
field = {
    "structure": (
        "reason",
        "selected_epoch",
        "epochs_run",
        "best_loss",
        "restored_loss",
        "train_n",
        "val_n",
    ),
    "assay": ("status", "selected", "epochs", "best", "restored", "n", "nv"),
    "response": ("mode", "epoch", "actual", "best_loss", "restored", "train_n", "val_n"),
}


def token(ix):
    return hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()


def parse(family, model, pop, ep, o, key, rec, j, lr_index=0, choice=0, lr=3.0e-4):
    status, epoch, actual, loss, restored, n, nv = map(rec.get, field[family])
    flag = bool(j)
    assert n > 0 and bool(nv) == flag and rec["seed"] in seeds
    history = rec["history"]
    assert status in (["patience", "hard_cap"] if flag else ["refit"])
    assert not flag or len(history)
    assert len(history) == 0 or (
        int(history[-1][0]) == actual and len(history) == actual + (history[0][0] == 0)
    )
    anchor, best, at, last = math.inf, math.inf, -1, -1
    d = 0.0
    gap = 0.0
    if flag:
        stale = 0
        for index, row in enumerate(history):
            k, train, val = row[:3]
            assert np_isfinite(val) and k == index + int(history[0][0] != 0)
            if k:
                assert min(train, row[3]) >= 0 and np_isfinite(train) and np_isfinite(row[3])
            if val < best:
                best = val
                at = k
            if val < anchor - tol:
                last = k
                stale = 0
                anchor = val
            else:
                stale += 1
            if stale >= patience:
                assert k == actual
        assert (status == "patience") == (stale == patience)
        d = abs(best - restored)
        assert at == epoch and best == loss and d <= 1e-6, (
            family,
            model,
            o,
            key,
            best,
            loss,
            at,
            epoch,
            d,
        )
        assert actual - last == stale
    else:
        assert epoch == actual and all(z[2] is None for z in history)
        assert all(np_isfinite(z[1]) and np_isfinite(z[3]) for z in history)
    return (
        family,
        model,
        pop,
        ep,
        o,
        key,
        j,
        rec["seed"],
        lr,
        lr_index,
        choice,
        int(lr_index == choice),
        n,
        nv,
        status,
        actual,
        epoch,
        last if flag else None,
        loss,
        restored,
        d if flag else None,
    )


np_isfinite = math.isfinite
cols = [
    "family",
    "model",
    "cohort",
    "endpoint",
    "outer",
    "partition",
    "validation",
    "seed",
    "lr",
    "rate_index",
    "selected_rate_index",
    "selected_rate",
    "n",
    "n_val",
    "status",
    "epochs_completed",
    "best_epoch",
    "last_reset",
    "loss",
    "restored",
    "restore_error",
]


def lookup(values, family, folds):
    assert len(values) == len(folds) * 3
    col = field[family][1]
    assert [x["seed"] for x in values] == list(seeds) * len(folds)
    n = np.asarray([x[col] for x in values]).reshape(len(folds), 3)
    return np.ceil(np.median(n, axis=0)).astype(int)


def structure():
    for path in sorted((W / "qfit").glob("*_graph.json")):
        cohort, e, o, _ = path.stem.split("_")
        blob = json.loads(path.read_text())
        assert set(blob) == {"x", "x1", "x2", "x3", "x4"}
        for k, arr in blob.items():
            leave = int(k[1:]) if len(k) > 1 else 0
            folds = [j for j in range(1, 5) if j != leave]
            assert np.array_equal(
                lookup(arr[:-3], "structure", folds), [x["selected_epoch"] for x in arr[-3:]]
            )
            assert [r.get("validation_fold", 0) for r in arr] == [
                j for j in folds + [0] for _ in seeds
            ]
            for r in arr:
                yield parse(
                    "structure", "D-MPNN", cohort, e, int(o), k, r, r.get("validation_fold", 0)
                )


def assay():
    for path in sorted((W / "local").glob("*/*/x*.json")):
        model, spl = path.parts[-3:-1]
        z = json.loads(path.read_text())
        assert z["key"] == spl and z["branch"] == model
        c, e, o = spl.split("_")
        folds = z["inner"]
        k = path.stem
        report = z["validation"]
        assert [j for j in range(1, 5) if str(j) not in k] == folds
        assert [x["val"] for x in report] == [j for j in folds for _ in seeds]
        assert np.array_equal(lookup(report, "assay", folds), z["epochs"])
        assert z["epochs"] == [x["selected"] for x in z["refit"]]
        with np.load(path.with_suffix(".npz")) as b:
            tr, te = b["train"], b["ix"]
            assert not np.intersect1d(groups[tr], groups[te]).size
            assert np.all(np.isin(globfolds[tr, int(o)], folds))
            assert all(x["n"] == len(tr) for x in z["refit"])
            assert np.all(np.isin(globfolds[te, int(o)], z["ex"] or [0]))
        for rec in report + z["refit"]:
            yield parse(
                "assay", model[1:], c + "_" + model[0], e, int(o), k, rec, rec.get("val", 0)
            )


globfolds = folds


def rna():
    mol = np.concatenate([np.flatnonzero(cohort_mask(c)) for c in cells])
    assert len(mol) == 2780
    for b in ["main", "perm"]:
        for path in sorted((W / "rna" / b).glob("*/*/x*/selection.json")):
            z = json.loads(path.read_text())
            model, outer, key = path.parts[-4:-1]
            o = int(outer)
            assert int(z["outer"]) == o and z["name"] == model and z["perm"] == (b == "perm")
            blocks = [j for j in range(1, 5) if j not in z["ex"]]
            best = z["selected"]
            assert np.argmin(z["mse"]) == best
            folded = globfolds[mol, o]
            tr = np.flatnonzero(np.isin(folded, blocks))
            te = np.flatnonzero(np.isin(folded, z["ex"] or [0]))
            assert token(tr) == z["tr_hash"] and token(te) == z["te_hash"]
            assert not np.intersect1d(groups[mol[tr]], groups[mol[te]]).size
            with np.load(path.parent / "response.npz") as mat:
                assert np.array_equal(mat["tr"], tr) and np.array_equal(mat["te"], te)
                assert np.array_equal(mat["mol"], mol[te]) and np.isfinite(mat["mean"]).all()
            m = model + ("Perm" if b == "perm" else "")
            assert len(z["rates"]) == len(z["mse"])
            for idx, lr in enumerate(z["rates"]):
                arr = []
                for j in blocks:
                    v = tr[folded[tr] == j]
                    u = tr[folded[tr] != j]
                    th, vh = token(u), token(v)
                    for seed in seeds:
                        d = json.loads((path.parent / f"cv_{idx}_{j}_{seed}.json").read_text())
                        assert d["tr_hash"] == th and d["va_hash"] == vh and d["lr"] == lr
                        arr.append(d)
                        yield parse("response", m, "paired", "RNA", o, key, d, j, idx, best, lr)
                assert abs(np.mean([x["best_loss"] for x in arr]) - z["mse"][idx]) < 1.0e-12
                if idx == best:
                    assert np.array_equal(lookup(arr, "response", blocks), z["refit_epochs"])
            assert [x["epoch"] for x in z["refits"]] == z["refit_epochs"]
            for r in z["refits"]:
                assert r["tr_hash"] == z["tr_hash"] and r["lr"] == z["rates"][best]
                yield parse(
                    "response", m, "paired", "RNA", o, key, r, 0, best, best, z["rates"][best]
                )


def process(dest, final):
    total = []
    for tag, entry in [("structure", structure), ("assay", assay), ("response", rna)]:
        t = pd.DataFrame(entry(), columns=cols)
        print(tag, len(t), t.status.value_counts().to_dict(), flush=True)
        if t.empty:
            continue
        assert not t.duplicated(
            [
                "model",
                "cohort",
                "endpoint",
                "outer",
                "partition",
                "validation",
                "seed",
                "rate_index",
            ]
        ).any()
        t.to_csv(
            dest / f"training_{tag}.tsv.gz",
            sep="\t",
            index=False,
            compression={"method": "gzip", "mtime": 0, "compresslevel": 5},
        )
        total.append(t)
    allz = pd.concat(total, ignore_index=True)
    cv = allz[allz.validation.ne(0)]
    rows = []
    for (key, name), a in allz.groupby(["family", "model"]):
        r = a[a.validation == 0]
        t = a[a.validation != 0]
        v = t[t.selected_rate == 1]
        item = dict(
            block=key,
            model=name,
            validations=len(t),
            at_selected_rate=len(v),
            refits=len(r),
            patience=int((t.status == "patience").sum()),
            hard_caps=int((t.status == "hard_cap").sum()),
            max_error=t.restore_error.max(),
            best_at_zero=int((v.best_epoch == 0).sum()),
            n_at_zero_refit=int((r.best_epoch == 0).sum()),
            above_100=(t.epochs_completed > 100).sum(),
            above_300=(t.epochs_completed > 300).sum(),
        )
        for k, vec in [
            ("all_stop", t.epochs_completed),
            ("stop", v.epochs_completed),
            ("best", v.best_epoch),
            ("refit", r.best_epoch),
        ]:
            for l, p in zip(["min", "q1", "med", "q3", "max"], [0, 0.25, 0.50, 0.75, 1.0]):
                item[k + "_" + l] = vec.quantile(p)
        rows.append(item)
    tab = pd.DataFrame(rows)
    tab.to_csv(dest / "training_summary.tsv", sep="\t", index=False)
    print(
        tab[
            [
                "block",
                "model",
                "validations",
                "hard_caps",
                "all_stop_max",
                "best_med",
                "refit_med",
                "refit_max",
            ]
        ].to_string(index=False),
        flush=True,
    )
    if final:
        from combine import approved, tasklist
        from base import xprep, fixedrep

        graph_n = len(tasklist(approved + repeatsets + xprep + fixedrep))
        structural = allz[allz.family.eq("structure")]
        assert len(structural) == graph_n * 63
        assert (cv.status == "patience").all()
        assert sum(cv.family.eq("assay")) == 660 * 84 + 240 * 48
        assert sum(allz.family.eq("assay")) == 660 * (84 + 33) + 240 * 63
        assert (tab.loc[tab.block.eq("response"), "refits"] == 55 * 3).all()
        assert tab.block.eq("response").sum() == 17
        assert tab.hard_caps.sum() == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    dest = q if a.final else W / "tmp/audit"
    dest.mkdir(parents=True, exist_ok=True)
    process(dest, a.final)
