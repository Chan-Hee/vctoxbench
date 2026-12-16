"""Expression fidelity, directional agreement and compound identification. Each comparison is within one outer fold."""

from readout import *
from controls import control_file
from scipy.stats import rankdata, spearmanr
import warnings

OUT = W / "fidelity"


def norm(a):
    r = rankdata(a, axis=-1, method="average").astype("f8")
    r -= r.mean(1, keepdims=True)
    sd = np.linalg.norm(r, axis=1, keepdims=True)
    return np.divide(r, sd, out=np.full_like(r, np.nan), where=sd > 0)


def retrieve(sim):
    # Query each predicted response (row) against its own and every other experimental response within this fold.
    n = len(sim)
    assert sim.shape == (n, n) and n >= 2
    right = np.diag(sim)
    diff = right[:, None] - sim
    diff[np.arange(n), np.arange(n)] = np.nan
    good = np.isfinite(diff)
    hit = (diff > 1e-12) + 0.5 * (abs(diff) <= 1.0e-12)
    denom = good.sum(1)

    def avg(x):
        return np.divide(
            np.where(good, x, 0.0).sum(1), denom, out=np.full(n, np.nan), where=denom > 0
        )

    return avg(hit), avg(diff)


def stats(p, y, verify=False, with_pair=False):
    assert p.ndim == 2 and p.shape == y.shape and np.isfinite(y).all() and np.isfinite(p).all()
    sim = norm(p) @ norm(y).T
    rho = np.diag(sim)
    if verify:
        for i in range(0, len(rho), max(1, len(rho) // 3)):
            if np.isfinite(rho[i]):
                assert abs(spearmanr(p[i], y[i]).statistic - rho[i]) < 1e-9
    rid, diff = retrieve(sim)
    rev, rev_diff = retrieve(sim.T)
    axis = np.argsort(-np.abs(y), axis=1, kind="stable")[:, :50]
    sgn = np.sign(p) * np.sign(y)
    direct = (np.take_along_axis(sgn, axis, axis=1) + 1).mean(1) / 2
    err = (p - y).astype("f8")
    result = pd.DataFrame(
        dict(
            rho=rho,
            id=rid,
            foil=rev,
            id_symmetric=(rid + rev) / 2,
            specific=diff,
            specific_symmetric=(diff + rev_diff) / 2,
            top50=direct,
            mae=abs(err).mean(1),
            mse=np.square(err).mean(1),
        )
    )
    return (result, sim) if with_pair else result


# A worker only collects one (context, method) at a time.
bags = {}


def pairfile(cell, model):
    return OUT / "paired" / f"{cell}_{model}.npz"


def summarize(ii, o, model, cell, p, y, level):
    d, sim = stats(p, y, verify=o == 1, with_pair=True)
    bags.setdefault(level, []).append((ii, sim))
    d["cell"] = cell
    d["model"] = model
    d["level"] = level
    d["parent_key"] = ids[ii]
    d["fold"] = o
    assert np.all(folds[ii, 0] == o)
    return d


def assess(ii, o, model, cell, p, y):
    assert np.all(folds[ii, 0] == o)
    if p.ndim == 2:
        return summarize(ii, o, model, cell, p, y.mean(1), "integrated")
    out = [
        summarize(ii, o, model, cell, p[:, k, :], y[:, k, :], l)
        for k, l in enumerate(["low", "middle", "high"])
    ]
    out.append(summarize(ii, o, model, cell, p.mean(1), y.mean(1), "integrated"))
    return pd.concat(out, ignore_index=True)


def filetag(cell, model):
    return OUT / "per_parent" / f"{cell}_{model}.tsv"


def write(res, cell, model):
    df = pd.concat(res, ignore_index=True)
    assert df.groupby(["parent_key", "level"]).size().max() == 1 and not df.mae.isna().any()
    p = filetag(cell, model)
    p.parent.mkdir(exist_ok=True, parents=True)
    from pair_rank import evaluate

    if p.exists():
        prev = pd.read_table(p)
        pd.testing.assert_frame_equal(
            prev, df, check_dtype=False, check_exact=False, rtol=1e-7, atol=1e-12
        )
    else:
        df.to_csv(p, sep="\t", index=False)
    results = {}
    for level, items in bags.items():
        sub = df[df.level.eq(level)]
        u = np.sort(pos(sub.parent_key))
        assert np.array_equal(u, np.unique(np.concatenate([ii for ii, _ in items])))
        results[level] = evaluate(
            [(local_index(u, ii), sim) for ii, sim in items],
            pd.factorize(f.split_group.values[u], sort=True)[0],
        )
        assert np.allclose(
            results[level][0],
            sub[["id", "foil", "specific"]].mean().values,
            equal_nan=True,
            atol=2e-12,
        ), (cell, model, level)
        results["keys_" + level] = ids[u]
    save_npz(pairfile(cell, model), **results)
    bags.clear()


def pass_one(cell, model, inspect=None):
    if inspect is None and filetag(cell, model).exists() and pairfile(cell, model).exists():
        return
    bags.clear()
    with np.load(C / f"{cell}.npz") as z:
        trues = z["signed_rank"] if "signed_rank" in z else ranked_delta(z["delta"])
        ix = pos(z["ids"])
    out = []
    scores = None
    if model.startswith("exact"):
        with (
            np.load(root / "exact/M.npz") as y,
            np.load(root / "exact" / (model[5:] + ".npz")) as z,
        ):
            assert np.array_equal(y["ids"], z["ids"]) and np.array_equal(y["genes"], z["genes"])
            ix = pos(z["ids"])
            trues = ranked_delta(y["delta"])
            scores = ranked_delta(z["delta"])
    elif model == "Plate":
        with np.load(root / "replicates" / (cell + ".npz")) as z:
            ix = pos(z["ids"])
            plates = z["delta"]
    elif model == "Zero":
        scores = np.zeros_like(trues)
    elif model in list(fixed):
        jj, a = gen("matched", cell, model)
        assert np.array_equal(jj, ix)
        scores = ranked_delta(a)
    elif model.startswith(("PR", "LDM")):
        genkey = "PR" if model.startswith("PR") else "LDM"
        suffix = model[len(genkey) :]
        if suffix in ("r", "b", "4"):
            folder = {"r": "repeat", "b": "basal", "4": "main"}[suffix]
            jj, a = gen("matched", cell, genkey, folder, "delta4" if suffix == "4" else "delta")
            assert np.array_equal(jj, ix)
        else:
            sec = "shared" if suffix.startswith("c") else "independent"
            fn = root / "montecarlo" / (sec + "_matched_" + cell + "_" + fixed[genkey] + ".npz")
            with np.load(fn) as z:
                assert np.array_equal(pos(z["ids"]), ix)
                a = z["d" + suffix.lstrip("c")]
        scores = ranked_delta(a)
    elif model == "DICn":
        jj, a = gen("matched", cell, "DIC", "native")
        assert np.array_equal(jj, ix)
        scores = ranked_delta(a)
    for o in range(1, 6):
        use = folds[ix, 0] == o
        ii = ix[use]
        if model == "Plate":
            rows = plates[use]
            # All three individual plates act as query in turn. Average metrics per parent before any statistics.
            parts = []
            for s in range(3):
                a = ranked_delta(rows[:, :, [i for i in range(3) if i != s]].mean(2))
                b = ranked_delta(rows[:, :, s])
                parts.append(assess(ii, o, model, cell, a, b))
            meta = ["cell", "model", "level", "parent_key", "fold"]
            data = (
                pd.concat(parts, ignore_index=True).groupby(meta, as_index=False, sort=False).mean()
            )
            out.append(data)
            continue
        if model.startswith("exact"):
            out.append(summarize(ii, o, model, cell, scores[use], trues[use], "exact10"))
            continue
        if scores is not None:
            pred = scores[use]
        elif model in ["Mean", "kNN", "Ridge", "sMean", "sRidge"]:
            with np.load(control_file(cell, o, ())) as z:
                assert np.array_equal(z["mol"], ii) and np.all(folds[z["train"], 0] != o)
                field = ("s" if model.startswith("s") else "r") + {
                    "Mean": "mean",
                    "kNN": "nn",
                    "Ridge": "ridge",
                }[model.lstrip("s")]
                pred = z[field]
                if pred.ndim == 2:
                    pred = np.broadcast_to(pred, (len(ii), *pred.shape))
                if field.startswith("r"):
                    pred = ranked_delta(pred)
        elif model.removesuffix("Perm") in trained:
            name0 = trained[model.removesuffix("Perm")]
            pth = (
                W
                / "rna"
                / ("perm" if model.endswith("Perm") else "main")
                / name0
                / str(o)
                / "x"
                / "response.npz"
            )
            with np.load(pth) as z:
                v = z["ctx"] == cells.index(cell)
                assert np.array_equal(z["mol"][v], ii)
                pred = z["mean"][v]
        else:
            raise ValueError(model)
        out.append(assess(ii, o, model, cell, pred, trues[use]))
    if inspect is None:
        write(out, cell, model)
    else:
        inspect(cell, model, out, bags)
        bags.clear()


def go(arg):
    cell, model = arg
    tic = time.time()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        pass_one(cell, model)
    return (cell, model, round(time.time() - tic, 1))


starter = [
    "Plate",
    "Zero",
    "Mean",
    "kNN",
    "Ridge",
    "sMean",
    "sRidge",
    "PR",
    "LDM",
    "DIC",
    "RPR",
    "PRr",
    "LDMr",
    "PRb",
    "LDMb",
    "PR4",
    "LDM4",
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("-j", type=int, default=2)
    a = parser.parse_args()
    args = [
        (c, m)
        for m in (a.models or starter + ["DICn"])
        for c in (["HepaRG"] if m.startswith("exact") else ["MCF7"] if m == "DICn" else cells)
    ]
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=12) as pool:
        for row in pool.imap_unordered(go, args):
            print(row, flush=True)
