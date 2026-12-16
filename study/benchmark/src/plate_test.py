"""Estimate recognition against decoys on the same plate vs equally large random sets.
Each query and candidate is an observed parent on one plate. No self-comparison across plates.
Swap the two independently drawn control halves and average comparisons symmetrically."""

from fidelity import *
from estimate import resample

D = root / "lincs"


def build_bags(peers, pid):
    rng = np.random.default_rng(512)
    order = np.argsort(peers, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(peers[order])) + 1, len(peers)]
    sizes = np.diff(boundaries)
    assert min(sizes) > 1
    random = rng.permutation(len(pid))
    trueb = []
    altb = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        trueb.append(order[a:b])
        altb.append(random[a:b])
    return trueb, altb


def hitmat(query, answer, ctrlid, real, free):
    # Here the original independent object is a parent-plate pair. Average over the induced pairwise comparisons.
    target = norm(answer)
    pred = norm(query)
    rho = (target * pred).sum(1)
    out = {"rho": rho}
    for k, bags in [("plate", real), ("mixed", free)]:
        hit = np.full(len(query), np.nan)
        spec = np.full(len(query), np.nan)
        for ii in bags:
            pair = pred[ii] @ target[ii].T
            correct = np.diag(pair)
            assert np.max(np.abs(correct - rho[ii])) < 2e-12
            good = ctrlid[ii, None] != ctrlid[ii][None, :]
            d = correct[:, None] - pair
            s = (d > 1e-10) + 0.5 * (np.abs(d) <= 1e-10)
            den = good.sum(1)
            assert den.min() > 0
            hit[ii] = (s * good).sum(1) / den
            spec[ii] = (d * good).sum(1) / den
        assert np.isfinite(hit).all()
        out["id_" + k] = hit
        out["diff_" + k] = spec
    return pd.DataFrame(out)


def run():
    u = pd.read_table(D / "parents.tsv")
    records = pd.read_table(D / "records.tsv")
    with np.load(D / "series.npz") as z:
        m = z["mapping"]
        assert np.array_equal(records.idx, z["rows"])
        assert np.array_equal(u.parent_key.values[m], records.parent_key)
        sel = z["keep"]
        pc = pd.DataFrame({"plate": records.plate, "mol": m})
        p = pc.groupby(["plate", "mol"], sort=True).size().reset_index(name="n")
        inv = pd.MultiIndex.from_frame(p[["plate", "mol"]]).get_indexer(
            pd.MultiIndex.from_frame(pc)
        )
        assert min(inv) == 0

        def agg(v):
            out = np.zeros((len(p), v.shape[1]), dtype=np.float64)
            np.add.at(out, inv, v)
            return (out / p.n.to_numpy()[:, None]).astype("f4")

        post = agg(z["post"][:, sel])
        A = agg(z["A"][:, sel])
        B = agg(z["B"][:, sel])
        med = z["fixed"][sel]
    yA = post - A
    yB = post - B
    pid = p.mol.to_numpy()
    q = pd.factorize(p.plate, sort=True)[0]
    real, free = build_bags(q, pid)
    print("plate units", len(p), len(np.unique(q)), len(np.unique(pid)), flush=True)
    results = []
    for tag in ["Mean", "PR", "LDM"]:
        for name in ["plate"] if tag == "Mean" else ["plate", "swap"]:
            for rev in [False, True]:
                if tag == "Mean":
                    pred = med - (B if rev else A)
                else:
                    path = D / (tag + "_" + name + ("_rev" if rev else "") + ".npz")
                    with np.load(path) as z:
                        pred = agg(z["delta"][:, sel])
                for ismatched in [True, False]:
                    target = yA if ismatched != rev else yB
                    r = hitmat(pred, target, pid, real, free)
                    r["model"] = tag
                    r["reversal"] = int(rev)
                    r["drug"] = name
                    r["shared"] = int(ismatched)
                    r["plate"] = p.plate
                    r["parent_key"] = u.parent_key.values[pid]
                    results.append(r)
                    print(tag, name, rev, ismatched, flush=True)
    allx = pd.concat(results, ignore_index=True)
    allx.to_csv(D / "plate_units.tsv", sep="\t", index=False)
    summarize(allx)


def summarize(allx):
    """Recompute plate-level uncertainty from the parent-level comparison records."""
    means = allx.groupby(["model", "drug", "shared", "plate", "parent_key"], as_index=False).mean()
    summary = []
    for (tag, name, shared), d in means.groupby(["model", "drug", "shared"]):
        row = dict(
            model=tag,
            drug=name,
            shared=shared,
            n=len(d),
            nplate=d.plate.nunique(),
            nparent=d.parent_key.nunique(),
        )
        # Plate-level cluster weights. Complementary descriptive inference only.
        ag = d.groupby("plate")
        w = resample(np.arange(len(ag)))
        wn = w @ ag.size().to_numpy()
        for c in ["rho", "id_plate", "id_mixed", "diff_plate", "diff_mixed"]:
            row[c] = d[c].mean()
            draws = (w @ ag[c].sum().to_numpy()) / wn
            row[c + "_lo"], row[c + "_hi"] = np.quantile(draws, [0.025, 0.975])
        q0 = d.id_mixed - d.id_plate
        row["context_delta"] = q0.mean()
        v = w @ q0.groupby(d.plate).sum().to_numpy() / wn
        row["context_lo"], row["context_hi"] = np.quantile(v, [0.025, 0.975])
        summary.append(row)
    out = pd.DataFrame(summary)
    out.to_csv(W / "stats/lincs_plate_summary.tsv", sep="\t", index=False)
    print(
        out[["model", "drug", "shared", "n", "rho", "id_plate", "id_mixed"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summarize", action="store_true", help="Use the existing paired query outcomes."
    )
    if parser.parse_args().summarize:
        summarize(pd.read_table(D / "plate_units.tsv", float_precision="round_trip"))
    else:
        run()
