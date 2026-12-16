"""Matched repeat check in the public L1000 archive. The two candidate axes can change independently."""

from fidelity import *
import itertools

D = W / "profiles/lincs"
columns = [
    "other_compound",
    "other_plate",
    "both_changed",
    "other_plate_identification",
    "rho_same",
    "rho_other_compound",
    "rho_other_plate",
    "rho_both_changed",
]


def index(native=False):
    x = pd.read_table(D / "records.tsv")
    lookup = pd.read_table(D / "parents.tsv")
    iid = pd.Index(lookup.parent_key).get_indexer(x.parent_key)
    assert (iid >= 0).all() and np.all(np.diff(lookup.parent_key.rank()) == 1)
    n = len(lookup)
    p = (
        pd.DataFrame(dict(plate=x.plate, mol=iid))
        .groupby(["plate", "mol"])
        .size()
        .reset_index(name="wells")
    )
    inv = pd.MultiIndex.from_frame(p[["plate", "mol"]]).get_indexer(
        pd.MultiIndex.from_arrays([x.plate, iid])
    )
    plates = pd.Index(sorted(p.plate.unique()))
    q = plates.get_indexer(p.plate)
    sel = np.full((len(plates), n), -1, dtype=np.int32)
    sel[q, p.mol] = np.arange(len(p))
    msk = sel >= 0
    co = msk.astype("i8") @ msk.T
    # largest overlap of three plates; lexicographic ties
    arg = ()
    mx = 0
    for a, b in itertools.combinations(range(len(plates) - 1), 2):
        if co[a, b] <= mx:
            continue
        both = msk[a] & msk[b]
        vals = msk[b + 1 :, both].sum(1)
        if max(vals) > mx:
            mx = max(vals)
            arg = (a, b, b + 1 + int(vals.argmax()))
    common = np.flatnonzero(msk[list(arg)].all(0))
    assert len(common) == mx and mx >= 24
    chosen = sel[np.ix_(arg, common[:24])].reshape(-1)
    print("Example", mx, list(plates[list(arg)]), flush=True)
    plan = []
    for a, b in zip(*np.where((co >= 2) & (~np.eye(len(plates), dtype=bool)))):
        use = (sel[a] >= 0) & (sel[b] >= 0)
        j = sel[a, use]
        k = sel[b, use]
        assert len(j) == co[a, b] and np.array_equal(p.mol.values[j], p.mol.values[k])
        plan.append((j, k))
    freq = np.bincount(np.concatenate([x[0] for x in plan]), minlength=len(p))
    units = freq > 0
    nobs = np.bincount(p.mol[units], minlength=n)
    print(
        "Eligible",
        len(plan),
        len(np.unique(q[units])),
        int(sum(freq)),
        sum(units),
        sum(nobs > 0),
        flush=True,
    )
    if not native:
        save_json(
            W / "validation/plate_factorial.json",
            dict(
                plate_pairs=len(plan) // 2,
                ordered_units=int(sum(freq)),
                matched_units=int(sum(units)),
                matched_parents=int(sum(nobs > 0)),
                n_sampled_per_plate=24,
                selected=plates[list(arg)].tolist(),
                n_shared=int(mx),
                plates=int(len(np.unique(q[units]))),
            ),
        )

    def agg(v):
        if v.ndim == 1:
            return v
        out = np.zeros((len(p), v.shape[1]), dtype=np.float64)
        np.add.at(out, inv, v)
        return (out / p.wells.to_numpy()[:, None]).astype("f4")

    with np.load(D / "series.npz") as z:
        assert np.array_equal(z["mapping"], iid) and np.array_equal(z["rows"], x.idx)
        ix = z["keep"]
        total = float(
            json.loads((A / "models_audit/vehicle_primary.json").read_text())["MCF7"][
                "prnet_control_target_sum"
            ]
        )

        def trans(k):
            v = z[k]
            if native:
                assert v.ndim in [1, 2] and v.shape[-1] == 978
                v = np.log1p(v * total / v.sum(axis=-1, keepdims=True))
                assert np.isfinite(v).all()
            return v[..., ix]

        post = agg(trans("post"))
        ctrl = [agg(trans(k)) for k in ("A", "B")]
        med = trans("fixed")
    met = dict(wells=len(x), parents=sum(nobs > 0), plate_pairs=len(plan) // 2, units=sum(units))
    return iid, lookup, p, agg, ix, post, ctrl, med, chosen, plan, freq, nobs, met


def hit(d):
    return (d > 1.0e-10) + 0.5 * (abs(d) <= 1.0e-10)


def evaluate(a, b):
    # a[i,j] = correlation of the query with a measured compound on the same plate
    # b[i,j] = correlation with that compound on the alternate plate.
    p = a.diagonal()
    q = b.diagonal()
    n = len(a)
    aa = (hit(p[:, None] - a).sum(1) - 0.5) / (n - 1)
    ab = hit(p - q)
    ac = (hit(p[:, None] - b).sum(1) - ab) / (n - 1)
    ad = (hit(q[:, None] - b).sum(1) - 0.5) / (n - 1)
    av = (a.sum(1) - p) / (n - 1)
    bv = (b.sum(1) - q) / (n - 1)
    return np.stack([aa, ab, ac, ad, p, av, q, bv], axis=1)


def scalar(a, b, row):
    p = a[row, row]
    q = b[row, row]
    i = np.arange(len(a)) != row
    return np.array(
        [
            np.mean(hit(p - a[row, i])),
            hit(p - q),
            np.mean(hit(p - b[row, i])),
            np.mean(hit(q - b[row, i])),
            p,
            np.mean(a[row, i]),
            q,
            np.mean(b[row, i]),
        ]
    )


def main():
    native = "--pr-scale" in sys.argv
    suffix = "_PRscale" if native else ""
    iid, lookup, p, agg, ix, post, ctrl, med, chosen, plan, freq, nobs, met = index(native)
    targets = [norm(post - c) for c in ctrl]
    summary = []
    tests = []
    matrices = []
    for tag, mode in [
        ("PR", "plate"),
        ("PR", "swap"),
        ("LDM", "plate"),
        ("LDM", "swap"),
        ("Mean", "plate"),
    ]:
        if native and tag == "LDM":
            continue
        out = {}
        for rev in [0, 1]:
            if tag == "Mean":
                model = med - ctrl[rev]
            else:
                file = D / (tag + "_" + mode + ("_rev" if rev else "") + ".npz")
                with np.load(file) as z:
                    assert np.array_equal(
                        z["ix"], iid if mode == "plate" else lookup.permutation.values[iid]
                    )
                    model = agg(z["delta"][:, ix])
            pred = norm(model)
            for share in (0, 1):
                target = targets[rev if share else 1 - rev]
                assert np.isfinite(pred).all() and np.isfinite(target).all()
                s = np.zeros((len(p), len(columns)))
                for r, (j, k) in enumerate(plan):
                    x = pred[j]
                    a = x @ target[j].T
                    b = x @ target[k].T
                    z = evaluate(a, b)
                    if r % 107 == 0:
                        for i in [0, len(j) - 1]:
                            assert max(abs(z[i] - scalar(a, b, i))) < 1e-12
                    s[j] += z
                valid = freq > 0
                arr = np.zeros((len(nobs), len(columns)))
                np.add.at(arr, p.mol[valid], s[valid] / freq[valid, None])
                v = arr[nobs > 0] / nobs[nobs > 0, None]
                assert ((v[:, :4] >= 0) & (v[:, :4] <= 1)).all() and np.isfinite(v).all()
                out[rev, share] = (v, pred[chosen] @ target[chosen].T)
        for share in (0, 1):
            pp = (out[0, share][0] + out[1, share][0]) / 2
            mat = (out[0, share][1] + out[1, share][1]) / 2
            part = pd.DataFrame(pp, columns=columns)
            part["parent_index"] = np.flatnonzero(nobs > 0)
            part["model"] = tag
            part["drug"] = mode
            part["shared"] = share
            tests.append(part)
            a, b = np.indices(mat.shape)
            d = pd.DataFrame(
                dict(
                    query_plate=1 + a.ravel() // 24,
                    query_id=1 + a.ravel() % 24,
                    candidate_plate=1 + b.ravel() // 24,
                    candidate_id=1 + b.ravel() % 24,
                    rho=mat.ravel(),
                )
            )
            d["model"] = tag
            d["drug"] = mode
            d["shared"] = share
            matrices.append(d)
            rec = dict(**met, model=tag, drug=mode, shared=share)
            for k, v in enumerate(columns):
                rec[v] = pp[:, k].mean()
            summary.append(rec)
            print(tag, mode, share, np.round(pp[:, :4].mean(0), 4), flush=True)
    pd.DataFrame(summary).to_csv(
        W / "stats" / ("plate_factorial" + suffix + ".tsv"), sep="\t", index=False
    )
    pd.concat(tests, ignore_index=True).to_csv(
        D / ("factorial_by_parent" + suffix + ".tsv"), sep="\t", index=False
    )
    pd.concat(matrices, ignore_index=True).to_csv(
        D / ("factorial_example" + suffix + ".tsv"), sep="\t", index=False
    )


if __name__ == "__main__":
    main()
