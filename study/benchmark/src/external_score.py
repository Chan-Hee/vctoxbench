"""A separate HepaRG study. Train-free comparisons and sensitivity to exclusion of chemical overlap."""

from fidelity import *
from estimate import resample
from pair_rank import evaluate
from pack_profiles import reduce_rows
from sklearn.linear_model import Ridge
from prep_panel import identity, scaffold, rdBase
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from qclassical import kernel

D = root / "external"


def score():
    path = W / "raw/external_HepaRG.tsv"
    req = pd.read_table(path)
    with np.load(D / "M.npz") as z:
        keys = z["ids"]
        truth = z["delta"]
        genes = z["genes"]
    flags = pd.read_table(D / "flags.tsv").set_index("parent_key").loc[keys]
    fgs = flags.reset_index()
    models = {}
    for name in ["PR", "LDM", "DIC"]:
        with np.load(D / (name + ".npz")) as z:
            assert np.array_equal(z["ids"], req.parent_key) and z["request_sha256"].item() == sha(
                path
            )
            sel = pd.Index(z["genes"]).get_indexer(genes)
            assert min(sel) >= 0 and len(sel) == 835
            k, raw = reduce_rows(req, z["delta"][:, sel], [4, 6, 8])
            assert np.array_equal(k, keys)
            if name == "LDM":
                assert z["valid"].all()
            models[name] = raw
    with np.load(C / "HepaRG.npz") as z:
        posg = pd.Index(z["genes"]).get_indexer(genes)
        assert posg.min() >= 0
        src = z["delta"][:, :, posg]
        parent = z["ids"]
    # For the statistical references use only the 24-h discovery study, without reusing any external structure or scaffold.
    # Full connected groups are excluded if any represented scaffold or parent is in the separate study.
    hit = np.isin(f.scaffold_key, flags.scaffold_key) | np.isin(ids, keys)
    exclude = np.unique(groups[hit])
    train = ~np.isin(groups[pos(parent)], exclude)
    print("discovery references", int(train.sum()), "of", len(train), flush=True)
    assert train.sum() > 200
    xt = fp[pos(parent[train])].astype("f8")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    SMILES = req.drop_duplicates("parent_key").set_index("parent_key").loc[keys].smiles
    xv = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in SMILES]).astype("f8")
    yy = src[train]
    models["Mean"] = np.broadcast_to(yy.mean(0), truth.shape)
    models["kNN"] = yy[kernel(xv, xt).argmax(1)]
    models["Ridge"] = (
        Ridge(alpha=1.0, solver="cholesky")
        .fit(xt, yy.reshape(len(xt), -1))
        .predict(xv)
        .reshape(truth.shape)
    )
    outputs = []
    summaries = []
    for cohort, flag in [
        ("all", np.ones(len(keys), bool)),
        ("unique_parent", flags.unique_parent),
        ("unique_scaffold", flags.unique_scaffold),
        ("strict_two", flags.strict_two),
        ("strict_three", flags.strict_three),
    ]:
        keep = np.array(flag, dtype=bool)
        group = pd.factorize(flags.scaffold_key[keep], sort=True)[0]
        w = resample(group).astype("f8")
        w /= w.sum(1, keepdims=True)
        y = ranked_delta(truth[keep])
        for tag, x in models.items():
            mat = ranked_delta(x[keep])
            for j, lev in enumerate(["low", "middle", "high", "integrated"]):
                a, b = (mat[:, j], y[:, j]) if j < 3 else (mat.mean(1), y.mean(1))
                score, sims = stats(a, b, with_pair=True)
                draws = evaluate([(np.arange(len(group)), sims)], group)
                assert np.allclose(draws[0], score[["id", "foil", "specific"]].mean())
                score["parent_key"] = keys[keep]
                score["level"] = lev
                score["model"] = tag
                score["cohort"] = cohort
                outputs.append(score)
                rec = dict(
                    cohort=cohort, level=lev, model=tag, n=len(score), n_groups=group.max() + 1
                )
                for col in ["rho", "id", "specific", "top50"]:
                    v = score[col].values
                    assert np.isfinite(v).all()
                    rec[col] = v.mean()
                    boot = (
                        draws[1:, 0]
                        if col == "id"
                        else draws[1:, 2]
                        if col == "specific"
                        else w @ v
                    )
                    rec[col + "_lo"], rec[col + "_hi"] = np.quantile(boot, [0.025, 0.975])
                summaries.append(rec)
    pd.concat(outputs).to_csv(D / "per_parent.tsv", sep="\t", index=False)
    table = pd.DataFrame(summaries)
    table.to_csv(W / "stats/external.tsv", sep="\t", index=False)
    print(
        table.query('cohort=="unique_parent" and level=="integrated"')[
            ["model", "n", "rho", "id", "specific"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    score()
