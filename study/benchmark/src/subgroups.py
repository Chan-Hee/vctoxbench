"""Robustness analysis on assigned assessment rows. No thresholds or fit use the assessment data."""

from estimate import *
from combine import contexts
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=1)
def load():
    audit = pd.read_table(W / "validation/parent_audit.tsv").set_index("parent_key")
    sim = (
        pd.read_table(W / "validation/similarity.tsv")
        .set_index(["cohort", "endpoint", "parent_key"])
        .sort_index()
    )
    return audit, sim


def masks(c, e, tab):
    audit, sim = load()
    aligned = audit.loc[tab.parent_key]
    assert np.array_equal(tab.outer_fold, aligned.outer_fold)
    block = sim.loc[(c, e), :].loc[tab.parent_key]
    assert np.array_equal(tab.outer_fold, block.outer_fold)
    series = [
        "no_parent2",
        "unlisted2",
        "unlisted3",
        "molformer_short",
        "outside_replication",
        "single_smiles",
        "unique_scaffold_assignment",
    ]
    if c == "both":
        series += ["same_sample"]
    splits = {k: aligned[k].values for k in series}
    linked = ["WJNRPILHGGKWCK", "VAIZTNZGPYBOGF", "YUVKUEAFAVKILW", "ZGUGWUXLJSTTMA"]
    splits["exclude_disputed"] = ~tab.parent_key.isin(linked).values
    splits["unlisted2_no_replication"] = splits["unlisted2"] & splits["outside_replication"]
    splits["unlisted3_no_replication"] = splits["unlisted3"] & splits["outside_replication"]
    for key in ["low", "middle", "high"]:
        splits[key] = block.bin.eq(key).values
    splits["fingerprint_unique"] = ~block.exact_fp.values
    splits["high_excluding_identical"] = splits["fingerprint_unique"] & splits["high"]
    splits["dominant_only"] = aligned.dominant.values
    splits["without_dominant"] = ~aligned.dominant.values
    return splits


def task(args):
    c, e, stage = args
    t0 = time.time()
    dir0 = ST / stage / "subgroups"
    dir0.mkdir(exist_ok=True, parents=True)
    output = dir0 / f"{c}_{e}.tsv"
    tab, names = read(c, e, stage)
    candidates = [
        "Q",
        "QS",
        "QB",
        "Q+OneV",
        "Q+OneM",
        "Q+OneRNAV",
        "Q+HV+FV",
        "Q+HM+FM",
        "Q+HRNAV+FRNAV",
    ]
    for h in contexts(c):
        candidates.extend(
            "Q+" + h + v
            for v in ["V", "V3", "PR", "LDM", "DIC", "M", "RV", "Seven", "RNAV", "CG", "LoRA"]
        )
        candidates.extend([h + "V", "QS+" + h + "V", "QS+" + h + "M"])
    cols = [k for k in candidates if k in names]
    subsets = masks(c, e, tab)
    recs = []
    done = {}
    for label, sel in subsets.items():
        if not np.any(sel):
            continue
        key = sel.tobytes()
        if key in done:
            r = done[key].copy()
            r["group"] = label
        else:
            r = run_est(
                tab.loc[sel], cols, dir0 / "bootstrap" / f"{c}_{e}_{label}.npz", subgroup=label
            )
            done[key] = r
        recs.append(r)
    rr = pd.concat(recs, ignore_index=True)
    rr.insert(0, "cohort", c)
    rr.insert(1, "endpoint", e)
    rr.to_csv(output, sep="\t", index=False)
    return c, e, len(rr), round(time.time() - t0, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="+", default=cells + ["both", "screening"])
    parser.add_argument("--stage", default="all")
    parser.add_argument("-j", type=int, default=4)
    a = parser.parse_args()
    jobs = [(c, e, a.stage) for c in a.cohorts for e in eps]
    with mp.get_context("fork").Pool(a.j) as p:
        for res in p.imap_unordered(task, jobs):
            print(res, flush=True)
    df = pd.concat(
        [pd.read_table(ST / a.stage / "subgroups" / f"{c}_{e}.tsv") for c, e, stage in jobs],
        ignore_index=True,
    )
    df.to_csv(ST / a.stage / "subgroups.tsv", sep="\t", index=False)
