"""Replay original Chemprop refits for transport to the other compounds in the same held-out fold."""

from qgraph import *


def target_index(s):
    ix = np.flatnonzero((s.fold == 0) & f.screening.eq(1).to_numpy() & f[s.ep].notna().to_numpy())
    assert len(ix) > 0 and (s.y[ix] == -1).all() and not np.isin(groups[ix], groups[s.tr]).any()
    return ix


def project(run, s, ix=None, folder=W / "transfer_screen/graph"):
    target = folder / (s.key + ".npz")
    if target.exists():
        return
    tr = s.tr
    if ix is None:
        ix = target_index(s)
    assert (s.y[ix] == -1).all() and not np.isin(groups[ix], groups[tr]).any()
    run.y[:-1].copy_(torch.as_tensor(s.y, dtype=torch.float32))
    d = json.loads((W / "qfit" / (s.key + "_graph.json")).read_text())
    ref = d["x"][-3:]
    with np.load(W / "qfit" / (s.key + "_graph.npz")) as z:
        assert np.array_equal(s.test, z["x_ix"])
        original = z["x"]
    out = []
    errs = []
    for seed, q, a in zip(seeds, ref, original):
        assert q["seed"] == seed and q["reason"] == "refit"
        r = run.learn(tr, np.array([], dtype="i8"), seed, int(q["selected_epoch"]))
        g = run.predict(s.test)
        err = float(np.max(np.abs(a - g)))
        assert err <= 1e-6 and r["history"] == q["history"], (s.key, seed, err)
        errs.append(err)
        out.append(run.predict(ix))
    save_npz(target, ix=ix, pred=np.stack(out), error=errs)
    print(s.key, len(ix), max(errs), flush=True)


if __name__ == "__main__":
    run = Runner(GraphData(training.graph_table(f.smiles)))
    run.check(np.random.default_rng(1234).permutation(N))
    for c in cells:
        for e in eps:
            for i in range(1, 6):
                project(run, Split(c, e, i))
