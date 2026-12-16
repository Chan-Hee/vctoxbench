"""Transfer the RNA-only correction to the uniform screening dose grid.
Reproduce the selected RNA-only fit and verify it against the stored predictions before applying it."""

from rna_train import *
from matrices import getmat, short, fixed


def run(name, tag):
    d = Data(name)
    features = [t(getmat("S" + short[cell] + tag), d.dev) for cell in cells]
    for size in [0, 1, 2]:
        for ex in itertools.combinations(range(1, 5), size):
            for o in range(1, 6):
                base = model_path(name, o, ex)
                out = W / "rna/uniform" / tag / str(o) / (subkey(ex) + ".npz")
                if out.exists():
                    continue
                code, tr, te, blocks = split(d, o, ex)
                sel = json.loads((base / "selection.json").read_text())
                assert anchors(tr) == sel["tr_hash"] and anchors(te) == sel["te_hash"]
                ix = np.flatnonzero(cohort_mask("screening") & np.isin(folds[:, o], ex or (0,)))
                assert not np.intersect1d(groups[d.mol[tr]], groups[ix]).size
                assert np.isin(folds[ix, o], ex or (0,)).all()
                trials = []
                allpred = []
                for j, seed in enumerate(seeds):
                    rate = sel["rates"][sel["selected"]]
                    epoch = sel["refit_epochs"][j]
                    net, rec = learn(d, tr, np.array([], dtype="i8"), seed, rate, refit=epoch)
                    assert rec["tr_hash"] == sel["refits"][j]["tr_hash"]
                    trials.append(infer(net, d, te).cpu().numpy())
                    with torch.no_grad():
                        allpred.append(
                            np.stack(
                                [(mat[ix] + net.corr(mat[ix])).cpu().numpy() for mat in features]
                            )
                        )
                    del net
                with np.load(base / "response.npz") as z:
                    assert np.array_equal(z["te"], te)
                    error = float(np.max(np.abs(z["mean"] - np.mean(trials, axis=0))))
                    assert error < 2e-5, error
                v = np.mean(allpred, axis=0)
                assert np.isfinite(v).all() and v.shape == (2, len(ix), 969)
                save_npz(out, ii=ix, H=v[0], F=v[1], matched_max_abs=error)
                print(tag, o, subkey(ex), len(ix), error, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["PR", "LDM"]:
        run(fixed[tag], tag)
