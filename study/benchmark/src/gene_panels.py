"""Expression panel controls. The same genes are chosen in both contexts, using no treated fold or assay labels."""

from dose_controls import fixed_score
from readout import *
from scipy.stats import rankdata


def make_panels():
    g = pd.read_table(A / "rna/common_genes.tsv")
    lm = pd.read_table(A / "rna/landmark_map.tsv").query("both_observed")
    mask = g.hgnc_id.isin(lm.hgnc_id).values
    assert mask.sum() == 969 and len(g) == 18917
    u = []
    for c in cells:
        p = MS / "cache_rna" / c
        arr = np.load(p / "common_basal.npy", mmap_mode="r")
        records = pd.read_table(p / "profiles.tsv")
        ix = records.drop_duplicates("plate_ids").row_id
        baseline = arr[ix].mean(0)
        assert baseline.shape == (len(g),) and np.isfinite(baseline).all()
        u.append(np.floor(rankdata(baseline) / (1 + len(g)) * 10).astype(int))
    strata = 10 * u[0] + u[1]
    rng = np.random.default_rng(20261215)
    uniform = rng.permutation(np.flatnonzero(~mask))
    panels = {}
    for j in range(18):
        panels["Uniform" + f"{j + 1:02}"] = np.sort(uniform[j * 969 : (j + 1) * 969])
    assert len(np.unique(np.concatenate(list(panels.values())))) == 18 * 969
    for j in range(20):
        selected = []
        for k in np.unique(strata[mask]):
            n = ((strata == k) & mask).sum()
            selected.extend(rng.choice(np.flatnonzero((strata == k) & ~mask), n, replace=False))
        sub = np.sort(selected)
        assert np.array_equal(
            np.bincount(strata[mask], minlength=100), np.bincount(strata[sub], minlength=100)
        )
        panels["Matched" + f"{j + 1:02}"] = sub
    for v in panels.values():
        assert not mask[v].any() and len(np.unique(v)) == len(v) == 969
    g["landmark"] = mask
    g["HepaRG_decile"] = u[0] + 1
    g["MCF7_decile"] = u[1] + 1
    for k, v in panels.items():
        g[k] = np.isin(np.arange(len(g)), v).astype(int)
    g.to_csv(W / "validation/gene_panels.tsv", sep="\t", index=False)

    def build(cell):
        h = short[cell]
        with np.load(root / "whole" / f"{cell}.npz") as z:
            assert np.array_equal(z["genes"], g.symbol)
            ar = z["delta"]
            ix = pos(z["ids"])
        target = pd.Index(g.hgnc_id).get_indexer(lm.hgnc_id)
        lookup, x = getmat(h + "M", expand=False)
        assert np.array_equal(ix, lookup) and np.array_equal(
            ranked_delta(ar[:, :, target]).mean(1), x
        )
        for j, (k, which) in enumerate(panels.items()):
            path = matpath(h + k)
            if path.exists():
                continue
            ranked = ranked_delta(ar[:, :, which]).mean(1)
            store(path, ix, ranked)
            if j % 5 == 0:
                print("materialized", cell, k, flush=True)

    for cell in cells:
        build(cell)


def gene_list():
    return ["Uniform" + f"{i + 1:02}" for i in range(18)] + [
        "Matched" + f"{i + 1:02}" for i in range(20)
    ]


def score(job):
    s = Split(*job)
    start = time.time()
    cols = [short[s.cohort] + k for k in gene_list()]
    fixed_score(s, "panels", cols)
    return s.key, round(time.time() - start, 1)


def shared(job):
    s = Split(*job)
    start = time.time()
    cols = [h + k for h in "HF" for k in ["Whole", "HighM", "Magnitude", "Log", "ConcatM"]]
    fixed_score(s, "shared", cols)
    return s.key, round(time.time() - start, 1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("-j", type=int, default=4)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--mode", default="both")
    a = cli.parse_args()
    if a.prepare:
        make_panels()
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=7) as pool:
        if a.mode in ["shared", "both"]:
            for v in pool.imap_unordered(shared, tasklist(["both"])):
                print(v, flush=True)
        if a.mode in ["panels", "both"]:
            for v in pool.imap_unordered(score, tasklist(cells)):
                print(v, flush=True)
