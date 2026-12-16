"""Validation by held-out target deletion.
Replay an original validation fit and every seed of an outer refit. Do not regenerate or overwrite benchmark outputs.
"""

import sys

if sys.argv[1] == "response":
    from rna_train import *
else:
    from adapt import *
D = W / "validation/masking"


def checkval(orig, rep):
    assert len(orig) == len(rep)
    l = []
    for a, b in zip(orig, rep):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            if x is None or y is None:
                assert x == y
            else:
                l.append(abs(y - x))
    assert not l or max(l) < 1.0e-5, max(l)
    return max(l, default=0.0)


def result(tag, block, fold, valstats, delta, n, nout):
    assert np.isfinite(delta).all()
    peak = abs(delta).max().item()
    assert peak <= 1.0e-5, (tag, peak)
    record = dict(
        family=block,
        model=tag,
        outer=fold,
        masked_rows=n,
        assessed_rows=nout,
        cv_seed=101,
        maximum_trace_error=valstats,
        maximum_output_error=peak,
    )
    print(record, flush=True)
    save_json(D / (block + "_" + tag + ".json"), record)


def neural(tag):
    tic = time.time()
    outer = 1
    ex = ()
    folder = model_path(tag, outer, ex)
    z = json.loads((folder / "selection.json").read_text())
    control = None
    if tag.startswith("Tune"):
        from native_ft import Native, Control

        d = Native(tag[4:])
        control = Control(d)
    elif tag in ("DeepCE", "scLong"):
        from gene_model import GraphData, Control

        d = GraphData(tag)
        control = Control(tag)
    elif tag == "LoRA":
        from cell_weight import Controller

        d = Data("CellGemma")
        control = Controller()
    else:
        d = Data(tag)
    code, tr, te, blocks = split(d, outer, ex)
    assert anchors(tr) == z["tr_hash"] and anchors(te) == z["te_hash"]
    d.rna[te] = float("nan")
    d.response[te] = float("nan")
    assert not torch.isfinite(d.response[te]).any()
    d.target = None
    assert set(d.mol[te]).isdisjoint(set(d.mol[tr]))
    # Completely remove the outer held-out hazard labels in this process.
    forbidden = np.flatnonzero(folds[:, outer] == 0)
    f.loc[forbidden, eps] = np.nan
    best = z["selected"]
    lr = z["rates"][best]
    a = tr[code[tr] != 1]
    b = tr[code[tr] == 1]
    correct = json.loads((folder / f"cv_{best}_1_101.json").read_text())
    kw = control.kwargs(d, outer, ex, 1, 101) if control else {}
    net, trial = learn(d, a, b, 101, lr, **kw)
    sel = checkval(correct["history"], trial["history"])
    assert trial["epoch"] == correct["epoch"]
    del net
    after = []
    for seed, prop, orig in zip(seeds, z["refit_epochs"], z["refits"]):
        kw = control.kwargs(d, outer, ex, None, seed) if control else {}
        net, trial = learn(d, tr, np.array([], int), seed, lr, refit=prop, **kw)
        sel = max(sel, checkval(orig["history"], trial["history"]))
        p = d.deploy(net, te) if hasattr(d, "deploy") else infer(net, d, te).cpu().numpy()
        assert torch.isfinite(d.prior).all()
        after.append(p)
    with np.load(folder / "response.npz") as ar:
        assert np.array_equal(ar["te"], te)
        out = np.mean(after, axis=0) - ar["mean"]
    result(tag, "response", outer, sel, out, len(te), len(te))
    del d, net
    torch.cuda.empty_cache()


def assay(mode):
    direct = mode == "direct"
    m = "FP" if direct else "PR"
    s = Split("HepaRG", "ARE", 1)
    d = Set(s, "H", m, mode)
    assert (s.y[s.test] == -1).all()
    excluded = s.test
    # Forbid reading the measured target on the outer rows. Inputs remain legitimate.
    d.y[excluded] = float("nan")
    if d.t is not None:
        d.t = d.t.clone()
        d.t[excluded] = float("nan")
    prior = f.loc[excluded, eps].copy()
    f.loc[excluded, eps] = np.nan
    folder = d.path
    z = json.loads((folder / "x.json").read_text())
    j = z["inner"][0]
    v = s.blocks[j]
    u = s.tr[s.fold[s.tr] != j]
    assert not np.intersect1d(groups[excluded], groups[np.r_[u, v]]).size
    net, trial = fitone(d, u, v, 101)
    target = z["validation"][0]
    assert (j, 101, trial["selected"]) == (target["val"], target["seed"], target["selected"])
    delta = checkval(target["history"], trial["history"])
    heads = []
    vecs = []
    for seed, ep, old in zip(seeds, z["epochs"], z["refit"]):
        net, rec = fitone(d, s.tr, np.array([], int), seed, ep)
        delta = max(delta, checkval(old["history"], rec["history"]))
        with torch.no_grad():
            h, x = net(d.x[s.test])
            if mode != "rna":
                heads.append(h.sigmoid().numpy())
            if mode not in ["direct", "head"]:
                vecs.append(x.numpy())
    with np.load(folder / "x.npz") as a:
        errors = []
        if heads:
            errors.extend(abs(np.mean(heads, axis=0) - a["head"]).flatten().tolist())
        if vecs:
            errors.extend(abs(np.mean(vecs, axis=0) - a["z"]).flatten().tolist())
    result(d.col, "assay", 1, delta, np.asarray(errors), len(excluded), len(excluded))
    f.loc[excluded, eps] = prior


if __name__ == "__main__":
    if sys.argv[1] == "response":
        for name in sys.argv[2:]:
            neural(name)
    else:
        for name in ["direct", "label", "rna", "joint", "head"]:
            assay(name)
