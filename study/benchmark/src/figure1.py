"""Sample coverage, dose and gene measurements, held-out comparisons at publication size.
Journal version includes generic culture plates by Ryan Kissinger, NIAID Visual & Medical Arts. See assets/NOTICE.md.
"""

from overview import *
from base import f, coverage, index
from matplotlib.patches import Patch

example = "RZVAJINKPMORJF"


def case():
    if os.environ.get("VC_FROM_ARCHIVE") == "1":
        # Only the example's plotted genes are needed to replay this panel.
        q = pd.read_table(W / "cache/acetaminophen.tsv", float_precision="round_trip")
        assert len(q) == 2 * 4 * 3 * 12 and q.compound.eq("Acetaminophen").all()
        return q
    out = []
    for c in cells:
        with np.load(C / (c + ".npz")) as ar:
            k = np.flatnonzero(ar["ids"] == example).item()
            genes = ar["genes"][:12]
            dose = ar["dose_uM"][k]
            ix = ar["ids"]
            vals = {"M": ar["signed_rank"][k, :, :12]}
        for name, real in [("PR", "PRnet"), ("LDM", "Perturbed-GE-LDM"), ("DIC", "DeepICER")]:
            with np.load(W / "profiles/main" / ("matched_" + c + "_" + real + ".npz")) as ar:
                assert np.array_equal(ar["ids"], ix) and np.array_equal(ar["genes"][:12], genes)
                vals[name] = ranked_delta(ar["delta"][k : k + 1])[0, :, :12]
        for m, vs in vals.items():
            for j, d in enumerate(dose):
                for symbol, x in zip(genes, vs[j]):
                    out.append(
                        dict(
                            cell=c,
                            compound="Acetaminophen",
                            model=m,
                            gene=symbol,
                            level=[4, 6, 8][j],
                            dose_uM=d,
                            rank=x,
                        )
                    )
    return pd.DataFrame(out)


def example_structure(p, x, y):
    """Draw the molecule represented by the two adjacent response matrices."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    smiles = f.loc[index.get_loc("RZVAJINKPMORJF"), "smiles"]
    assert smiles == "CC(=O)Nc1ccc(O)cc1"
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    pos = mol.GetConformer().GetPositions()[:, :2] * [2.56, -2.56] + [x - 0.80, y]
    center = pos[list(mol.GetRingInfo().AtomRings()[0])].mean(0)
    labels = {2: "O", 3: "N", 8: "OH"}
    bonds = []
    for b in mol.GetBonds():
        a, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p0, p1 = pos[a], pos[j]
        assert a != 8 and a != 2
        e = (p1 - p0) / np.linalg.norm(p1 - p0)
        d = np.array([e[1], -e[0]])
        if d @ (center - p0) < 0:
            d = -d
        r = p0 + e * (1.40 if a in labels else 0)
        t = p1 - e * (1.43 if j in labels else 0)
        double = b.GetBondTypeAsDouble() == 2.0
        both = double and not b.IsInRing()

        def seg(i, j):
            p.line(*i, *j, K, 0.66)

        if both:
            seg(r - d * 0.24, t - d * 0.24)
            seg(r + d * 0.24, t + d * 0.24)
        else:
            seg(r, t)
            if double:
                seg(r + d * 0.58 + e * 0.39, t + d * 0.58 - e * 0.39)
        bonds.append(
            dict(
                compound="Acetaminophen",
                smiles=smiles,
                source=a,
                target=j,
                bond_order=int(b.GetBondTypeAsDouble()),
                element_a=mol.GetAtomWithIdx(a).GetSymbol(),
                element_b=mol.GetAtomWithIdx(j).GetSymbol(),
            )
        )
    for a, label in labels.items():
        col = Q1 if a == 3 else H1
        p.txt(pos[a][0] + (1.0 if a == 8 else 0), pos[a][1], label, 6.8, col, False)
    p.txt(pos[3][0], pos[3][1] + 2.29, "H", 6.8, Q1, False)
    return pd.DataFrame(bonds)


def heading(p, x, y, l, s):
    p.panel(x, y, l)
    p.label(x + 4.15, y + 0.02, s, 7.13, b=True, ha="left")


def experiments(p):
    p.group("Chemical and exposure settings")
    heading(p, 0.67, 2.85, "a", "Chemical structure and transcriptional responses")
    p.rt(172.96, 2.85, "1,964 compounds, 816 profiled in both settings", 6.48)
    overlap = (
        coverage.loc[coverage.either.eq(1)].groupby(["HepaRG", "MCF7"]).size().reset_index(name="n")
    )
    p.data("a_overlap", overlap)
    assert overlap.set_index(["HepaRG", "MCF7"]).n.loc[[(1, 0), (1, 1), (0, 1)]].tolist() == [
        343,
        816,
        805,
    ]
    p.rect(0.95, 7.0, 65.37, 49.43, "#F3F6F8")
    p.label(13.53, 12.16, "Structure", 6.83)
    p.data("a_structure", example_structure(p, 13.67, 23.08))
    p.label(13.53, 34.12, "Acetaminophen", 6.22)
    cross(p, 27.46, 23.84, 1.32)
    for c, x, name, col in zip(cells, [38.52, 57.81], ["hep", "mcf"], ["pink", "purple"]):
        p.label(x, 12.16, cellname[c] + (" (24 h)" if c == cells[0] else " (6 h)"), 6.42)
        if not p.icon(name, x, 23.65, 18.35, 15.4, celldes[c]):
            p.raster(
                W / "assets" / ("nih_838_" + col + ".png"),
                x,
                23.47,
                15.91,
                14.9,
                "Culture, " + celldes[c],
            )
        p.label(x, 34.12, f"n = {coverage[c].sum():,}", 6.22)
        z = (
            pd.read_table(MS / "cache_rna" / c / "profiles.tsv")
            .groupby("dose_level")["dose_uM"]
            .agg(["min", "median", "max"])
            .reset_index()
        )
        z["used"] = z.dose_level.isin([4, 6, 8])
        p.data("a_levels_" + c, z)
    p.group("Three selected concentrations")
    if not p.icon("dose", 11.02, 47.61, 20.2, 14.6, "Concentration series"):
        plate(p, 11.1, 47.27, 16.8)
    xs = np.linspace(24.0, 64.0, 8)
    p.line(xs[0], 47.22, xs[-1], 47.22, "#646B72", 0.51)
    p.label(43.7, 40.77, "Exposure series (µM)", 6.39)
    for i, x in enumerate(xs):
        take = i in [3, 5, 7]
        p.pt(
            x,
            47.22,
            1.02 if take else 0.72,
            "#5360A7" if take else white,
            "#354786" if take else "#9297A5",
            0.42,
        )
        if take:
            p.label(x, 51.76, str(10 ** ((i - 3) // 2)), 6.25)
    p.group("Model and experiment")
    p.line(68.83, 18.7, 68.83, 44.72, K, 0.43)
    p.line(66.32, 31.71, 68.83, 31.71, K, 0.43)
    p.pt(68.83, 31.71, 0.53, K)
    m = case()
    prof = m[m.model.isin(["M", "PR"])].copy()
    assert len(prof) == 144
    p.data("a_profiles", prof)
    x0 = 119.81
    step = 3.37
    dy = 2.64
    genes = m.gene.unique()
    cm = mpl.colormaps["RdBu_r"]
    for j, (code, name, band, col) in enumerate(
        [("PR", "Predicted RNA", "#E9F6F1", "#006B5F"), ("M", "Measured RNA", "#EEF0FA", "#434E92")]
    ):
        top = 7.0 + 26.02 * j
        yy = top + 11.7
        p.rect(73.26, top, 89.02, 23.41, band)
        p.arrow(68.83, yy, 75.44, yy)
        p.label(86.06, top + 2.58, "Virtual cell" if not j else "TempO-Seq", 6.45, b=True)
        if not j:
            if not p.icon("vc", 86.05, yy, 13.43, 13.68, "Virtual cell model"):
                lattice(p, 86.1, yy, 2.4)
            p.label(86.06, top + 20.96, "PRnet", 6.28)
        else:
            if not p.icon("seq", 82.19, yy, 11.09, 12.32, "Expression profiling"):
                plate(p, 81.84, yy, 11.6)
            if not p.icon("rna", 93.1, yy, 8.55, 12.12, "RNA readout"):
                rna(p, 94.2, yy)
            p.label(86.06, top + 20.96, "Treated vs vehicle", 6.17)
        p.arrow(99.98, yy, 103.57, yy)
        p.label(139.82, top + 2.38, name, 6.57, col, b=True)
        yp = top + 5.06
        for k, c in enumerate(cells):
            y0 = yp + k * (dy * 3 + 0.61)
            p.label(111.46, y0 + dy * 1.5, cellname[c], 6.03, ha="right")
            t = prof[(prof.cell == c) & (prof.model == code)]
            assert np.array_equal(t.gene.values, np.tile(genes, 3))
            for i, row in enumerate(t["rank"].values.reshape(3, 12)):
                y = y0 + i * dy
                p.label(x0 - 0.97, y + dy / 2, ["1", "10", "100"][i], 5.77, ha="right")
                stripe(
                    p, x0, y, 12, [mc.to_hex(cm((v + 1) / 2)) for v in row], 12 * step, dy + 0.021
                )
    p.group("Signed response ranks")
    for i, g in enumerate(genes):
        p.label(x0 + (i + 0.49) * step, 55.97, g, 5.62, ha="right", rot=51, qa=False)
    for i in range(60):
        p.rect(164.97, 21.67 + i * 0.316, 1.84, 0.34, mc.to_hex(cm(1 - i / 59)))
    for i, s in enumerate(["1", "0", "−1"]):
        p.label(167.93, 21.67 + i * 9.48, s, 5.98, ha="left")
    p.label(167.16, 16.44, "Signed\nrank", 6.02)
    p.label(1.62, 60.11, "18,917 measured genes, including 969 landmarks", 6.34, ha="left")


def endpoints(p):
    p.group("Assay coverage")
    heading(p, 0.67, 66.87, "b", "Assays for the 816 shared compounds")
    t = (
        pd.read_table(A / "checks/tier_counts.tsv")
        .query('context=="both"')
        .set_index("endpoint")
        .loc[list(eps)]
    )
    p.data("b", t.reset_index())
    co = ["#494685", "#96CEC5", "#E7E8EB"]
    for x, c, n in zip([104.5, 126.11, 149.25], co, ["Active", "Inactive", "No label"]):
        p.rect(x, 65.94, 3.8, 1.85, c)
        p.lt(x + 5.01, 66.87, n, 6.2)
    xt = np.linspace(14.45, 159.36, 6)
    for i, (x, e) in enumerate(zip(xt, eps)):
        p.group(full[e])
        readout(p, e, x, 76.44)
        p.label(x, 85.43, full[e], 6.56)
        a = t.loc[e]
        r = 23.78
        z = x - r / 2
        for n, c in zip([a.positive, a.n - a.positive, 816 - a.n], co):
            w = r * n / 816
            p.rect(z, 89.34, w + 0.014, 2.04, c)
            z += w
        p.label(x, 94.72, f"{a.positive} / {a.n}", 6.12)


def core(p, key, x, y):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles(key)
    assert mol is not None
    rdDepictor.Compute2DCoords(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    xy = mol.GetConformer().GetPositions()[:, :2] * [1.0, -1.0]
    xy = (xy - (xy.max(0) + xy.min(0)) / 2) * min(
        1.545, 12.9 / np.ptp(xy[:, 0]), 6.4 / np.ptp(xy[:, 1])
    ) + [x, y]
    rings = mol.GetRingInfo().AtomRings()
    labs = {a.GetIdx(): a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "C"}
    for b in mol.GetBonds():
        a, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        u, v = xy[a], xy[j]
        e = (v - u) / np.linalg.norm(v - u)
        d = np.array([e[1], -e[0]])
        r = u + e * (0.99 if a in labs else 0)
        t = v - e * (0.99 if j in labs else 0)
        double = b.GetBondTypeAsDouble() == 2
        both = double and not b.IsInRing()

        def seg(i, j):
            p.line(*i, *j, "#171E2B", 0.47)

        if both:
            seg(r - d * 0.165, t - d * 0.165)
            seg(r + d * 0.165, t + d * 0.165)
        else:
            seg(r, t)
            if double:
                rc = next(g for g in rings if a in g and j in g)
                if d @ (xy[list(rc)].mean(0) - u) < 0:
                    d = -d
                seg(r + d * 0.449 + e * 0.27, t + d * 0.449 - e * 0.27)
    for i, s in labs.items():
        p.label(*xy[i], s, 5.81, "#204682" if s == "N" else "#BC3F2A")


def splits(p):
    p.group("Chemical scaffold folds")
    heading(p, 0.67, 101.84, "c", "Prediction on held-out scaffolds")
    mask = coverage.both.astype(bool)
    fold = f.loc[index.get_loc(example), "outer_fold"]
    assert fold == 3
    data = []
    for i in [1, 2, 4, 5, 3]:
        a = f.loc[mask & f.outer_fold.eq(i)]
        h = a.scaffold_key.value_counts()
        key = sorted(h[h == h.max()].index)[0]
        data.append(
            dict(
                outer_fold=i,
                role="Test" if i == fold else "Train",
                shared_n=len(a),
                scaffold=key,
                scaffold_n=int(h.max()),
            )
        )
    df = pd.DataFrame(data)
    assert df.shared_n.sum() == 816 and df.scaffold.iloc[-1] == "c1ccccc1"
    p.data("c_folds", df)
    p.label(34.45, 108.14, "Training and validation", 6.29)
    p.label(75.2, 108.14, "Test fold", 6.29)
    p.rect(1.33, 110.77, 65.82, 10.39, "#EFF2F4")
    p.rect(68.36, 110.77, 13.68, 10.39, "#DCE8FB")
    for i, u in enumerate(df.itertuples()):
        x = 9.58 + i * 16.41 if i < 4 else 75.22
        core(p, u.scaffold, x, 115.87)
        if i in [1, 2, 3]:
            p.line(x - 8.18, 111.42, x - 8.18, 120.51, white, 0.79)
    p.group("MMP prediction for the held-out fold")
    v = table("primary_probs.tsv")
    s = v[(v.endpoint == "MMP") & (v.context == "MCF7") & (v.outer_fold == fold)].copy()
    s["example"] = s.parent_key.eq(example)
    assert s.example.sum() == 1 and len(s) == 261 and s[s.example].y.item() == 0
    p.data("c_scores", s)
    p.lt(1.49, 125.29, "MMP, MCF-7 (n = 261)", 6.41)
    p.pt(54.91, 125.24, 0.875, "#B84422", white, 0.4)
    p.lt(57.13, 125.29, "Acetaminophen", 6.23)
    xl = 32.4
    xr = 81.3
    for j, (m, name, col) in enumerate(
        zip(
            ["q", "qv", "qm"],
            ["QSAR", "QSAR + predicted RNA", "QSAR + measured RNA"],
            [gcol["Q"], gcol["V"], gcol["M"]],
        )
    ):
        y0 = 133.43 + j * 6.92
        p.rt(xl - 1.87, y0 - 1.84, name, 6.26)
        vals = s[m].values
        tx = np.linspace(0, 1, 161)
        dens = gaussian_kde(vals, bw_method=0.25)
        q = dens(tx) + dens(-tx) + dens(2.0 - tx)
        y = y0 - 5.24 * q / q.max()
        x = xl + tx * (xr - xl)
        p.poly(np.r_[[[xl, y0]], np.c_[x, y], [[xr, y0]]], blend(white, col, 0.57), level=3)
        p.trace(np.c_[x, y], blend(col, K, 0.27), 0.48)
        p.line(xl, y0, xr, y0, "#333333", 0.29)
        xx = s.loc[s.example, m].item()
        p.pt(xl + xx * (xr - xl), y0 - 1.46, 0.938, "#B84422", white, 0.45, 8)
    for v in [0, 0.25, 0.50, 0.75, 1]:
        x = xl + v * (xr - xl)
        p.line(x, 147.27, x, 148.06, K, 0.3)
        p.label(x, 150.01, fmt0(v), 5.91)
    p.label((xl + xr) / 2, 154.7, "Predicted probability of activity", 6.36)


def screening(p):
    from estimate import read

    p.group("Two screening populations")
    heading(p, 88.79, 101.84, "d", "Prioritization at a fixed testing budget")
    n = int((f.screening.eq(1) & f.any_primary.eq(1)).sum())
    assert n == 9361
    v = table("triage_decisions.tsv")
    assert v.parent_key.nunique() == 1839
    p.data(
        "d_screen",
        pd.DataFrame(
            [
                dict(
                    any_primary=int(f.any_primary.sum()),
                    no_mapping=n,
                    any_mapping=int(f.any_primary.sum() - n),
                    profiled=v.parent_key.nunique(),
                )
            ]
        ),
    )
    t = (
        read("screening", "MMP", stage)[0][["parent_key", "QS", "outer_fold", "y"]]
        .rename(columns={"QS": "reference_score"})
        .copy()
    )
    t = t.sort_values("reference_score", ascending=False)
    assert len(t) == 4069
    t["rank"] = np.arange(len(t)) + 1
    t["chosen"] = t["rank"].le(407)
    assert t[t.chosen].y.sum() == 264
    p.data("d_outside", t)
    r = (
        v[
            (v.reference == "QS")
            & (v.context == "MCF7")
            & (v.endpoint == "MMP")
            & (v.outer_fold == 3)
        ]
        .sort_values("reference_rank")
        .copy()
    )
    assert len(r) == 261 and r.assay_slots.nunique() == 1 and r.assay_slots.iloc[0] == 26
    r["action"] = np.select(
        [r.reference_rank.le(13), r.reference_rank.le(39)], ["retain", "rerank"], default="outside"
    )
    p.data("d_profiled", r)
    for j, (name, df) in enumerate(
        [("Outside both studies (9,361)", t), ("Profiled compounds (1,839)", r)]
    ):
        ty = 108.14 + 23.02 * j
        p.lt(89.27, ty, name, 6.45, b=True)
        p.rt(172.95, ty, "MMP, n = 4,069" if not j else "MMP, MCF-7, n = 261", 6.07)
        p.group("Structural ranking " + str(j))
        xl = 98.84
        xr = 136.32
        w = xr - xl
        y0 = ty + 16.64
        h = 12.61
        s = df.reference_score.to_numpy()
        assert (np.diff(s) <= 0).all() and np.max(s) <= 1 and np.min(s) >= 0
        k0 = 407 if not j else 13
        k1 = 407 if not j else 39
        take = np.arange(1, len(s) + 1) <= 0.30 * len(s) + 1
        perc = np.arange(1, len(s) + 1)[take] / len(s) * 100
        x = xl + perc * w / 30
        y = y0 - s[take] * h
        pitch = w / 30.0 * 100 / len(s)

        def block(k, l, co):
            p.rect(xl + k * pitch, y0 - h, (l - k) * pitch, h, co)
            p.line(xl + l * pitch, y0 - h, xl + l * pitch, y0, "#516071", 0.39, [1.18, 1.1], 4)

        block(0, k0, "#D6E6F2")
        if j:
            block(k0, k1, "#D7F1E8")
        sel = np.unique(np.linspace(0, len(x) - 1, min(len(x), 235)).round().astype(int))
        p.trace(np.c_[x[sel], y[sel]], navy, 0.78)
        p.line(xl, y0, xl, y0 - h, K, 0.32)
        p.line(xl, y0, xr, y0, K, 0.32)
        for zz in [0, 0.5, 1]:
            zy = y0 - h * zz
            p.line(xl - 0.63, zy, xl, zy, K, 0.28)
            p.rt(xl - 1.14, zy, fmt0(zz), 5.79)
        for k in [0, 10, 20, 30]:
            xx = xl + k * w / 30
            p.line(xx, y0, xx, y0 + 0.62, K, 0.3)
            if j:
                p.label(xx, y0 + 2.64, str(k), 6.03)
        p.arrow(137.84, ty + 10.06, 142.53, ty + 10.06)
        p.label(
            158.21,
            ty + 10.06,
            "Test the top 10%\nby structural score"
            if not j
            else "Keep the top 5%\nRerank the next 10%\nwith RNA and test half",
            6.25,
            spacing=1.54,
        )
    p.label(117.58, 154.7, "Library ranked by score (%)", 6.32)
    for ty in [118.54, 141.56]:
        p.label(90.69, ty, "QSAR score", 5.96, rot=90)


def main(images=None):
    p = Overview("Fig1" if images is None else "Fig1Illustrated", 157.35, images)
    experiments(p)
    endpoints(p)
    splits(p)
    screening(p)
    p.save()


if __name__ == "__main__":
    main()
