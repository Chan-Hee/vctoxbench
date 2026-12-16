"""Deterministic replay of any hard-capped validation fit. Prove prefix identity, reselect refit length, rebuild scores."""

from adapt import *
from pathlib import Path
import shutil
from collections import defaultdict

D = W / "validation/extensions"


def archive(path):
    target = D / "before" / path.relative_to(W)
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        assert sha(path) == sha(target), str(path)
    else:
        shutil.copy2(path, target)


def identify():
    jobs = defaultdict(list)
    for path in (W / "local").glob("*/*/x*.json"):
        branch = path.parts[-3]
        name = path.parts[-2]
        cohort, e, i = name.split("_")
        final = W / "outofsample" / branch / (name + ".npz")
        if not final.exists():
            continue
        if ("Joint" in branch or "Label" in branch) and not (
            W / "outofsample" / (branch + "head") / final.name
        ).exists():
            continue
        if "hard_cap" in path.read_text():
            jobs[branch, name].append(path)
    return [(k, sorted(v)) for k, v in jobs.items()]


def checkprefix(a, b):
    assert a["val"] == b["val"] and a["seed"] == b["seed"] and b["status"] == "patience"
    assert b["epochs"] >= a["epochs"]
    # Epoch zero stores only the baseline validation loss, so histories may have unequal row lengths.
    lhs = a["history"]
    rhs = b["history"][: len(lhs)]
    assert [len(r) for r in lhs] == [len(r) for r in rhs]
    flat = lambda h: np.asarray([v for row in h for v in row], dtype=float)
    assert np.array_equal(np.isnan(flat(lhs)), np.isnan(flat(rhs)))
    diff = float(np.nanmax(abs(flat(lhs) - flat(rhs))))
    assert diff < 1.0e-8, diff
    return diff


def replay(item):
    (branch, name), paths = item
    c, e, i = name.split("_")
    s = Split(c, e, int(i))
    mode = next(k for k, v in modes.items() if branch[1:].startswith(v))
    model = branch[len(modes[mode]) + 1 :]
    obj = Set(s, branch[0], model, mode)
    save = obj.path
    obj.path = D / "after" / branch / name
    assert obj.path != save and save == paths[0].parent
    review = []
    moves = []
    for path in paths:
        old = json.loads(path.read_text())
        assert obj.col == branch and old["key"] == s.key
        ex = tuple(old["ex"])
        obj.nest(ex)
        generated = obj.path / path.name
        new = json.loads(generated.read_text())
        assert len(old["validation"]) == len(new["validation"])
        for a, b in zip(old["validation"], new["validation"]):
            error = checkprefix(a, b)
            if a["status"] == "hard_cap":
                review.append(
                    dict(
                        branch=branch,
                        split=name,
                        exclusion=path.stem,
                        inner=a["val"],
                        seed=a["seed"],
                        budget=a["epochs"],
                        updates_to_stop=b["epochs"],
                        previous=a["selected"],
                        selected=b["selected"],
                        initial_loss=a["best"],
                        extended_loss=b["best"],
                        prefix_error=error,
                        refit_initial=old["epochs"],
                        refit_final=new["epochs"],
                    )
                )
        for p in [path, path.with_suffix(".npz")]:
            archive(p)
            moves.append((obj.path / p.name, p))
    keys = [branch]
    if mode in ["joint", "label"]:
        keys.append(branch + "head")
    for k in keys:
        archive(outpath(s, k))
    for a, b in moves:
        tmp = b.with_suffix(".replace")
        shutil.copy2(a, tmp)
        tmp.replace(b)
    obj.path = save
    for k in keys:
        outpath(s, k).unlink()  # saved in validation/extensions/before/outofsample
    obj.finish()
    for k in keys:
        with (
            np.load(outpath(s, k)) as now,
            np.load(D / "before" / outpath(s, k).relative_to(W)) as old,
        ):
            assert np.array_equal(now["index"], old["index"])
            error = np.max(abs(now["raw"] - old["raw"]))
            for row in review:
                row["max_change_" + ("head" if k.endswith("head") else "readout")] = error
    save_json(D / "audit" / branch / (s.key + ".json"), review)
    return branch, name, len(review), max(v["updates_to_stop"] for v in review)


def logs():
    rows = []
    for path in (D / "audit").glob("*/*.json"):
        rows.extend(json.loads(path.read_text()))
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(W / "validation/extensions_local.tsv", sep="\t", index=False)
        print(
            "original capped runs",
            len(df),
            "now complete",
            df.updates_to_stop.max(),
            "max error",
            df.prefix_error.max(),
            flush=True,
        )


if __name__ == "__main__":
    jobs = identify()
    print("jobs", len(jobs), flush=True)
    with mp.get_context("fork").Pool(int(sys.argv[1] if len(sys.argv) > 1 else 2)) as pool:
        for x in pool.imap_unordered(replay, jobs):
            print(x, flush=True)
    logs()
