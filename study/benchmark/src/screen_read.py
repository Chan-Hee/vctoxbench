from readout import *


@lru_cache(maxsize=12)
def screen(o, tag, k):
    with np.load(W / "rna/uniform" / tag / str(o) / (k + ".npz")) as z:
        assert z["matched_max_abs"].item() < 2e-5
        return z["ii"], z["H"], z["F"]


def frozen_dose(spl, col, ex):
    idx, h, m = screen(spl.i, col[4:], key(ex))
    assert np.isin(spl.fold[idx], ex or (0,)).all()
    return idx, h if col[0] == "H" else m


def process(arg):
    ep, o = arg
    spl = Split("screening", ep, o)
    cols = [c + "RNA" + tag for tag in ["PR", "LDM"] for c in "HF"]
    t0 = time.time()
    fit_fold_feature(spl, frozen_dose, cols, "screenRNA")
    return spl.key, round(time.time() - t0, 1)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(int(sys.argv[1])) as pool:
        for res in pool.imap_unordered(process, [(e, o) for e in eps for o in range(1, 6)]):
            print(res, flush=True)
