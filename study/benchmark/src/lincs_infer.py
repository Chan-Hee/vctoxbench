"""Native-platform positive and null controls. No assay labels. Unchanged released weights.
Exposure metadata have been restricted to MCF7, 10 µM and 6 h in lincs_check.py."""

from external_frozen import *

D = W / "profiles/lincs"


def run():
    rev = "reverse" in sys.argv
    u = pd.read_table(D / "parents.tsv")
    with np.load(D / "series.npz") as z:
        assert np.array_equal(z["parent_key"], u.parent_key)
        m = z["mapping"]
        baseline = z["B" if rev else "A"]
        constant = z["fixed"]
        assert np.isfinite(baseline).all()
    smi = u.smiles.to_numpy(str)
    ff, mf, valid = pair_emb(smi.tolist())
    print("token check", len(u), valid.sum(), flush=True)
    store(D / "token_check.npz", ids=u.parent_key.to_numpy(str), valid=valid)
    total = json.loads((audit / "vehicle_primary.json").read_text())["MCF7"][
        "prnet_control_target_sum"
    ]
    for model, tag, enc in [("PRnet", "PR", ff), ("Perturbed-GE-LDM", "LDM", mf)]:
        for task in ["fixed", "plate", "swap"]:
            if rev and task == "fixed":
                continue
            path = D / (tag + "_" + task + ("_rev" if rev else "") + ".npz")
            if path.exists():
                continue
            ix = np.arange(len(u)) if task == "fixed" else m
            if task == "swap":
                ix = u.permutation.to_numpy()[ix]
            b = constant if task == "fixed" else baseline
            if tag == "PR":
                b = np.log1p(b * total / b.sum(axis=-1, keepdims=True))
            tic = time.time()
            preds = []
            for j in range(0, len(ix), 256):
                sub = ix[j : j + 256]
                k = len(sub)
                x = b if task == "fixed" else b[j : j + 256]
                seeds = 1612301 + np.arange(j, j + k) * 8
                pred, _ = gen(
                    model, x, "MCF7", np.full(k, 10.0), 6, smi[sub].tolist(), enc[sub], seeds
                )
                if task == "fixed" and j == 0:
                    rep, _ = gen(
                        model,
                        np.tile(x, (k, 1)),
                        "MCF7",
                        np.full(k, 10.0),
                        6,
                        smi[sub].tolist(),
                        enc[sub],
                        seeds,
                    )
                    assert np.array_equal(rep, pred)
                preds.append(pred)
                if (j > 0 and (j // 256) % 24 == 0) or j + 256 >= len(ix):
                    print(tag, task, j + k, round(time.time() - tic, 1), flush=True)
            store(path, delta=np.concatenate(preds), ix=ix)


if __name__ == "__main__":
    run()
