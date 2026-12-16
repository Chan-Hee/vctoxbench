"""Supporting audit tables. Numerical counts come from the frozen cohort and validation files."""

import json
from collections import Counter
from tables import W, A, read, make_table, data_table, model_table


def fmt(x):
    return f"{int(x):,}"


def assays():
    raw = read(A / "panel/label_audit.tsv")
    lab = {r["endpoint"]: r for r in raw}
    nc = {r[""]: r for r in read(W / "validation/ncats.tsv")}
    rows = []
    for e, s in zip(
        ("LDH", "Ames", "ARE", "MMP", "AhR", "ERa"),
        (
            "ToxCast LTEA, 48 h",
            "Hansen v2, development",
            "SR-ARE, 743219",
            "SR-MMP, 720637",
            "NR-AhR, 743122",
            "NR-ER, 743079",
        ),
    ):
        r = lab[e]
        assert int(r["parents"]) == sum(int(r[k]) for k in ["all_missing", "conflict", "retained"])
        u = nc.get(e)
        vals = ["–"] * 3
        if u:
            vals = [fmt(u[k]) for k in ["agree", "opposite", "no_NCATS_consensus"]]
            assert (
                int(u["panel"]) == int(r["retained"]) == sum(int(t.replace(",", "")) for t in vals)
            )
        rows.append([e.replace("ERa", "ERα"), s, fmt(r["conflict"]), fmt(r["retained"]), *vals])
    return (
        "Parent-level label reconciliation",
        [
            make_table(
                [21, 47, 21, 20, 17, 20, 28],
                [
                    "Endpoint",
                    "Source or task and AID",
                    "Conflict",
                    "Retained",
                    "Agree",
                    "Opposite",
                    "No consensus",
                ],
                rows,
                "LLRRRRR",
                size=8.8,
            )
        ],
        [
            "Conflict counts refer to non-missing calls in the development distributions. The last three columns compare retained Tox21 labels with the original challenge file. A dash indicates a different source. AID, PubChem assay identifier."
        ],
    )


def processing():
    q = read(A / "rna/qc_summary.tsv")
    assert [x["cell"] for x in q] == ["HepaRG", "MCF7"]

    def count(keys):
        return [" / ".join(fmt(r[k]) for k in keys) for r in q]

    rows = []
    for label, k in [
        ("Verified count files", ["n_files"]),
        ("Treated libraries, mapped / retained", ["panel_libraries", "pass_libraries"]),
        ("Vehicle libraries, annotated / retained", ["vehicle_input", "vehicle_pass"]),
        ("Fewest retained vehicle wells per plate", ["min_vehicle"]),
        ("Genes in the normalization reference", ["positive_reference_genes"]),
        ("Stock–concentration profiles", ["profiles"]),
        ("Profiles with 1 / 2 / 3 independent plates", ["n_one", "n_two", "n_three"]),
        ("Parent compounds before dose alignment", ["n_parents"]),
    ]:
        rows.append([label, *count(k)])
    info = json.loads((A / "checks/assembly.json").read_text())
    sel = [read(A.parent / "cache_inputs" / f"matched_{c}.tsv") for c in ["HepaRG", "MCF7"]]
    t = []
    for a in sel:
        t.append([len({r["epa_sample_id"] for r in a}), len({r["parent_key"] for r in a})])
    rows.extend(
        [
            ["Stocks at all three selected levels", *(fmt(r[0]) for r in t)],
            ["Eligible parent compounds", *(fmt(r[1]) for r in t)],
            [
                "Parents with ≥2 replicates at each level",
                *(fmt(info[c]["parents_min_two_replicates"]) for c in ["HepaRG", "MCF7"]),
            ],
        ]
    )
    return (
        "Library retention and replicate coverage",
        [make_table([86, 42, 46], ["Measurement", "HepaRG, 24 h", "MCF-7, 6 h"], rows, "LRR")],
        [
            "Table S1 gives the concentrations at levels 4, 6 and 8. Mapped MCF-7 libraries already satisfy the source quality flag."
        ],
    )


def grouping():
    t = read(A / "checks/tier_counts.tsv")
    parents = read(A / "panel/compounds.tsv")
    eligible = read(A / "checks/tier_eligibility.tsv")
    gr = Counter(r["split_group"] for r in parents)
    dominant, n = gr.most_common(1)[0]
    assert len(gr) == 5391 and n == 1975 and dominant == "c1ccccc1"
    merged = list(zip(parents, eligible))
    for p, m in merged:
        assert p["parent_key"] == m["parent_key"] and p["outer_fold"] == m["outer_fold"]
    result = []
    for c in ["HepaRG", "MCF7", "both"]:
        for ix, e in enumerate(["LDH", "Ames", "ARE", "MMP", "AhR", "ERa"]):
            r = next(row for row in t if row["context"] == c and row["endpoint"] == e)
            pa = [p for p, m in merged if m[c] == "1" and p[e] in ["1", "0"]]
            assert len(pa) == int(r["n"])
            n = Counter(int(p["outer_fold"]) for p in pa if p[e] == "1")
            sizes = [
                len({p["split_group"] for p in pa if int(p["outer_fold"]) == fold})
                for fold in range(1, 6)
            ]
            assert all(n[j] == int(r[f"pos_f{j}"]) for j in range(1, 6)) and min(sizes) > 0
            total = len({p["split_group"] for p in pa})
            assert total == sum(sizes)
            count = sum(p["split_group"] == dominant and p[e] == "1" for p in pa)
            result.append(
                [
                    ({"both": "Both", "MCF7": "MCF-7"}.get(c, c) if ix == 0 else ""),
                    e.replace("ERa", "ERα"),
                    f"{len(pa):,} ({sum(n.values())})",
                    str(total),
                    "–".join(map(str, [min(sizes), max(sizes)])),
                    " / ".join(str(n[j]) for j in range(1, 6)),
                    str(count),
                ]
            )
    return (
        "Positive cases and scaffold groups across outer folds",
        [
            make_table(
                [20, 19, 24, 17, 23, 48, 23],
                [
                    "Setting",
                    "Assay",
                    "n (+)",
                    "Groups",
                    "Per fold",
                    "Positive cases in folds 1–5",
                    "Largest (+)",
                ],
                result,
                "LLRRRCR",
                size=8.65,
            )
        ],
        [
            "Groups are connected scaffolds, with an acyclic parent counted as one group unless linked by another representation. “Per fold” gives their range. “Largest (+)” counts positives in the largest connected group in the full panel."
        ],
    )


def catalogues():
    elig = read(A / "checks/tier_eligibility.tsv")
    auk = read(W / "validation/parent_audit.tsv")
    q = []
    for c, name in zip(
        ["HepaRG", "MCF7", "both", "either", "screening"],
        ["HepaRG", "MCF-7", "Both", "Either", "Screening"],
    ):
        tx = [u for p, u in zip(elig, auk) if p[c] == "1" and u["cohort"] != "other"]
        assert all(p["parent_key"] == u["parent_key"] for p, u in zip(elig, auk))
        vals = [len(tx)]
        for idx in [
            "PRnet_parent",
            "LDM_parent",
            "DeepICER_parent",
            "no_parent2",
            "unlisted2",
            "unlisted3",
        ]:
            assert all(z[idx] in ["1", "0", "True", "False"] for z in tx)
            vals.append(sum(r[idx] in ["1", "True"] for r in tx))
        q.append([name, *map(fmt, vals)])
    assert q[-1][-2] == "4,600"
    s = make_table(
        [23, 16, 17, 14, 20, 28, 28, 28],
        [
            "Set",
            "Total",
            "PRnet",
            "LDM",
            "DeepICER",
            "No parent in either",
            "No match in either",
            "No match in all three",
        ],
        q,
        "LRRRRRRR",
        size=8.75,
    )
    return (
        "Overlap with public model catalogues",
        [s],
        [
            "Model columns count parents present in each list. “Either” in the headers refers to PRnet and LDM. A match denotes the same parent or its representative scaffold. The last column excludes matches to any of the three lists. Counts precede filtering by individual assay."
        ],
    )


def architectures():
    meta = {r["architecture"]: r for r in read(W / "validation/architectures.tsv")}
    assert len(meta) == 14
    assert (
        meta["PRnet"]["trainable"]
        == meta["Perturbed-GE-LDM"]["trainable"]
        == meta["DeepICER"]["trainable"]
    )
    assert meta["LPM"]["trainable"] == meta["LPMscaled"]["trainable"]
    rows = []
    for key, name, learn, rate in [
        ("PRnet", "PRnet, LDM or DeepICER", "Residual layers on one integrated profile", "3"),
        ("chemCPA", "chemCPA", "Compositional network and dose response", "3.33 / 10 / 30"),
        ("ExPO", "ExPO", "Exposure operator and cell encoding", "1 / 3 / 9"),
        ("LPM", "LPM", "Multi-output network and context embeddings", "1 / 3 / 9"),
        ("CellGemma", "CellGemma E4B", "Quantitative decoder", "1 / 3 / 9"),
        ("DeepCE", "DeepCE", "Graph network with protein interaction features", "1 / 3 / 9"),
        ("scLong", "DeepCE with scLong", "Graph network with fixed gene embeddings", "1 / 3 / 9"),
        ("TunePR", "PRnet", "Final projection on measured genes", "1 / 3 / 9"),
        ("TuneLDM", "LDM", "Final projection on measured genes", "1 / 3 / 9"),
        ("TuneDIC", "DeepICER", "Final projection on measured genes", "1 / 3 / 9"),
        ("LoRA", "CellGemma with LoRA", "Two low-rank weight matrices", "0.1 / 0.2 / 0.5"),
    ]:
        r = meta[key]
        assert r["genes"] == "969" and int(r["trainable"]) >= int(r["loss_connected"])
        rows.append([name, learn, fmt(r["trainable"]), rate])
    z = make_table(
        [42, 72, 25, 35],
        ["Response model", "Components fitted to RNA", "Parameters", "Rates (×10⁻⁴)"],
        rows,
        "LLRR",
        size=8.85,
    )
    return (
        "Capacity and initial learning rates for RNA supervision",
        [z],
        [
            "Parameters count entries in tensors set to trainable, excluding frozen encoders. The first row is per model. DeepCE allocates 2,880 parameters for unused degree-specific transforms in each variant. Rates are rounded for display. LoRA, low-rank adaptation."
        ],
    )


def triage():
    data = read(W / "stats/triage_exchanges.tsv")
    keep = {
        (r["context"], r["endpoint"], r["arm"]): r
        for r in data
        if r["strategy"] == "boundary" and r["reference"] == "QS"
    }
    assert len(keep) == 36 and len(data) == 288
    z = []
    for c, setting in [("HepaRG", "HepaRG"), ("MCF7", "MCF-7")]:
        for key, e in zip(
            ["LDH", "Ames", "ARE", "MMP", "AhR", "ERa"], ["LDH", "Ames", "ARE", "MMP", "AhR", "ERα"]
        ):
            matched = [keep[c, key, j] for j in ("V", "M", "Whole")]
            m = matched[0]
            assert len({a["original_hits"] for a in matched}) == 1 and all(
                v["tested"] == v["candidates"] for v in matched
            )
            z.append([setting, e, m["tested"], m["original_hits"]] + [a["hits"] for a in matched])
    assert z[9][2:4] == ["123", "98"] and z[9][-1] == "105"
    t = make_table(
        [23, 18, 18, 23, 27, 31, 34],
        ["Setting", "Assay", "Tests", "Ensemble", "+ predicted", "+ 969 genes", "+ 18,917 genes"],
        z,
        "LLRRRRR",
        size=8.5,
    )
    return (
        "Screening with paired training and the original two-predictor selection",
        [t],
        [
            "After Tests, columns count active calls. The ensemble used profiled training chemicals only. Predicted RNA denotes PRnet or LDM selected by validation AUROC. The main screening analysis extends structural training and calibration and uses the eight-family selection. A chemical can appear in several rows."
        ],
    )


def setting():
    cases = read(W / "stats/setting_cases.tsv")
    folds = read(W / "stats/setting_folds.tsv")
    rows = []
    for g in [r for r in cases if r["split"] == "main" and r["arm"] == "M"]:
        e = g["endpoint"]
        z = [r for r in folds if r["split"] == "main" and r["arm"] == "M" and r["endpoint"] == e]
        assert len(z) == 5
        counts = [sum(int(v[k]) for v in z) for k in ["reference", "HepaRG", "MCF7", "selected"]]
        assert [counts[0], counts[-1]] == [int(g["initial_hits"]), int(g["selected_hits"])]
        rows.append(
            [
                e.replace("ERa", "ERα"),
                g["n"],
                g["tested"],
                str(counts[0]),
                str(counts[1]),
                str(counts[2]),
                str(counts[3]),
                g["H_folds"] + " / " + str(5 - int(g["H_folds"])),
            ]
        )
    assert len(rows) == 6
    t = make_table(
        [18, 22, 17, 23, 23, 22, 21, 28],
        ["Assay", "Eligible", "Tests", "Ensemble", "HepaRG", "MCF-7", "Selected", "Folds (H / F)"],
        rows,
        "LRRRRRRC",
        size=8.85,
    )
    return (
        "Yield of one exposure setting chosen before testing",
        [t],
        [
            "The four columns from Ensemble to Selected count actives among the same number of tests. HepaRG and MCF-7 each use one fixed setting for all folds. Selected uses the setting favoured by the training data in that fold. H and F give the number of folds assigned to HepaRG and MCF-7, respectively."
        ],
    )


def calibration_table():
    """Compare fixed-size test lists and equal-task summaries."""
    from pathlib import Path
    rows = read(Path(__file__).resolve().parents[1]/'panels/ranking/results/matched_calibration.tsv')
    ix = {(q['policy'],q['arm']):q for q in rows if q['context']=='all'}
    assert len(ix)==44
    values=[]
    def fmt_val(x):
        return f'{float(x):.2f}'.replace('-','−')
    for design,which in [('expanded','Expanded (Fig. 6)'), ('matched','Matched calibration'),
                         ('fixed','Fixed structural logit'), ('paired','Paired training')]:
        for key,arm in [('structure','QSAR'),('eight','+ Predicted RNA'),('measured','+ Measured RNA')]:
            r=ix[design,key]
            assert int(r['tests'])==1114 and int(r['gained'])-int(r['lost'])==int(r['net'])
            gain=fmt_val(r['gain'])+' ('+fmt_val(r['gain_lo'])+' to '+fmt_val(r['gain_hi'])+')'
            values.append([which if key=='structure' else '',arm,r['hits'],r['distinct_actives'],
                           r['net'] if key!='structure' else '–',gain if key!='structure' else 'Reference'])
    t = make_table([38,33,17,22,13,51],
           ['Design','Strategy','Calls','Chemicals','Net','Gain per 100 tests (95% CI)'],values,
           align='LLRRRR',size=8.6)
    return ('Screening yield under four training and calibration designs',[t],[
        'Each design allocated 1,114 tests over 12 tasks. Calls are positive assay results on the lists. Chemicals are distinct parents with at least one recovered positive result across tasks. Net is the difference in calls from the structural reference in that design.',
        'Gain per 100 tests gives equal weight to the 12 task-specific changes in yield. Confidence intervals use 5,000 joint scaffold draws. The predicted score uses the selections in Fig. 2b throughout. Online Resource 2 includes all eight models separately.'])


def recurrence_table():
    """Retrieve hold-out chemical orders without rounding before aggregating tasks."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/'panels/ranking/results/culture_orders.tsv'
    ic = {(r['subset'],r['arm']):r for r in read(path) if r['context']=='all'}
    names = {'PR':'PRnet','LDM':'Perturbed-GE-LDM','DIC':'DeepICER','CPA':'chemCPA',
             'ExPO':'ExPO','LPM':'LPM','DCE':'DeepCE','CG':'CellGemma E4B',
             'eight':'Selected predictions','one':'One culture','three':'Three cultures'}
    def pct(r,k):
        if not r or not r.get(k):return '–'
        return f'{100*float(r[k]):.1f}'.replace('-','−')
    def ci(r,k):
        return pct(r,k)+' ('+pct(r,k+'_lo')+' to '+pct(r,k+'_hi')+')'
    rows=[['QSAR alone',ci(ic['opposite','one'],'fixed'),'–','–','–']]
    for arm,label in names.items():
        a = ic['opposite',arm]
        b = ic.get(('same',arm))
        assert int(a['pairs'])==1102 and (b is None or int(b['pairs'])==3578)
        rows.append([label,ci(a,'correct'),ci(a,'one_minus_v') if arm not in ('one','three') else '–',
                     pct(a,'agreement'),pct(b,'agreement')])
    table = make_table([38,37,42,30,27],
                       ['RNA source','Accuracy (%)','One culture minus model (pp)',
                        'Agreement, opposite (%)','Agreement, same (%)'],
                       rows,align='LRRRR',size=8.5)
    return ('Ranking adjacent chemicals across cultures and models',[table],[
        'Accuracy uses 1,102 pairs with opposite calls and the original QSAR score with or without the RNA term. Differences in percentage points (pp) compare adding a measurement from one culture with adding a prediction. Parentheses give 95% scaffold bootstrap confidence intervals.',
        'Agreement compares the directions of the RNA terms alone, either between two test cultures (one culture row) or between a prediction and each of those cultures. Same designates 3,578 pairs with identical assay calls. A dash indicates that the comparison does not apply.'])


def supplements():
    from study_tables import more
    from joint_table import joint
    from study_populations import counts
    return {
        "S1": counts(),
        "S2": assays(),
        "S3": processing(),
        "S4": grouping(),
        "S5": catalogues(),
        "S6": architectures(),
        "S7": triage(),
        "S8": setting(),
        "S9": model_table(),
        **more(),
        "S15": joint(),
        "S16": calibration_table(),
        "S17": recurrence_table(),
    }


if __name__ == "__main__":
    for k, (title, t, nt) in supplements().items():
        print(k, title, t[0]["rows"][-1])
