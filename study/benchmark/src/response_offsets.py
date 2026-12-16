"""Exploratory audit of specificity and cross-fitted supervised model offsets.
Only the mean of training targets enters the readout control. Outer-test dispersion is descriptive.
"""

from readout import *

methods = list(trained)


def parts():
    return ["Prior"] + ["Offset" + m for m in methods]


@lru_cache(maxsize=2)
def data0(cell):
    with np.load(C / (cell + ".npz")) as z:
        return pos(z["ids"]), z["signed_rank"]


@lru_cache(maxsize=26)
def load(path, ci):
    with np.load(path) as z:
        y = z["mean"]
        mean = z["prior"][ci].astype("f8")
        train = z["tr"]
        te = z["te"]
        mol = z["mol"]
        context = z["ctx"]
    subset = context == ci
    tm, resp = data0(cells[ci])
    offset = 0 if ci == 0 else len(data0(cells[0])[0])
    tr = train[(train >= offset) & (train < offset + len(tm))] - offset
    assert np.array_equal(tm[te[subset] - offset], mol[subset])
    assert np.intersect1d(groups[tm[tr]], groups[mol]).size == 0
    if mean.ndim == 2:
        train_resp = resp[tr].astype("f8")
        if path.parts[-4].startswith("Tune"):
            # The prediction target of native terminal updates is the RMS-scaled signed rank.
            ng = train_resp.shape[-1]
            factor = np.sqrt((ng + 1) * (2 * ng + 1) / (6.0 * ng**2))
            train_resp = (
                train_resp
                * factor
                / np.sqrt(np.maximum(np.mean(train_resp**2, axis=2, keepdims=True), 1e-16))
            )
        expected = train_resp.mean(0)
        mean_vec = mean.mean(0)
    else:
        expected = resp[tr].astype("f8").mean((0, 1))
        mean_vec = mean
    err = np.max(abs(mean - expected))
    assert err < 2.0e-6, (path, ci, err)
    y = y[subset]
    integrated = y.mean(axis=1) if y.ndim == 3 else y
    return mol[subset], integrated, mean_vec.astype("f4"), err


def reader(spl, col, ex):
    tag = col[1:]
    model = trained["LPM"] if tag == "Prior" else trained[tag.removeprefix("Offset")]
    ci = int(col[0] == "F")
    path = W / "rna/main" / model / str(spl.i) / key(ex) / "response.npz"
    ix, y, m, _ = load(path, ci)
    assert set(spl.fold[ix]) == (set(ex) or {0})
    z = np.broadcast_to(m, y.shape) if tag == "Prior" else y - m[None, :]
    return ix, z


def report(part):
    model = trained["LPM"] if part == "Prior" else trained[part.removeprefix("Offset")]
    out = []
    for o in range(1, 6):
        for ci, c in enumerate(cells):
            p = W / "rna/main" / model / str(o) / "x/response.npz"
            ix, x, m, err = load(p, ci)
            if part == "Prior":
                x = np.broadcast_to(m, x.shape)
            with np.load(p) as z:
                a = z["mean"][z["ctx"] == ci]
                if part == "Prior":
                    a = x
            n = len(x)
            x = x.astype("f8")
            v = np.sum((x - x.mean(0)) ** 2)
            norm2 = np.sum(x * x)
            ratio = v / norm2
            assert 0 <= ratio <= 1 + 1e-12
            out.append(
                dict(
                    model=part.removeprefix("Offset"),
                    learner="Prior" if part == "Prior" else model,
                    cell=c,
                    outer=o,
                    n=n,
                    integrated_unique=len(np.unique(x, axis=0)),
                    trajectory_unique=len(np.unique(a.reshape(n, -1), axis=0)),
                    centered_ss=v,
                    ss=norm2,
                    share=ratio,
                    prior_error=err,
                    prior_deviation_rms=np.sqrt(np.mean((x - m) ** 2)),
                )
            )
    return pd.DataFrame(out)


def fit(job):
    c, e, o, part = job
    s = Split(c, e, o)
    cols = [contexts(c) + part]
    fit_fold_feature(s, reader, cols, part)
    return s.key + " " + part


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--ready", action="store_true")
    p.add_argument("-j", type=int, default=5)
    a = p.parse_args()
    todo = parts()
    if a.ready:
        todo = [
            v
            for v in todo
            if v == "Prior"
            or len(
                list((W / "rna/main" / trained[v.removeprefix("Offset")]).glob("*/x*/response.npz"))
            )
            == 55
        ]
    print("Using", todo, flush=True)
    joined = pd.concat([report(part) for part in todo], ignore_index=True)
    joined.to_csv(W / "validation/response_specificity.tsv", sep="\t", index=False)
    jobs = [
        t + (part,)
        for part in todo
        for t in tasklist(cells)
        if not outpath(Split(*t), part).exists()
    ]
    print(len(jobs), "fits", flush=True)
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=6) as pool:
        for i, v in enumerate(pool.imap_unordered(fit, jobs, chunksize=6)):
            if i % 30 == 0:
                print(i, v, flush=True)


if __name__ == "__main__":
    run()
