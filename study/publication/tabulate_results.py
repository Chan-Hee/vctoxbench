"""Curated numerical tables for Online Resource 2, derived only from archived estimates.
Long-form, full-precision tables, including individual sensitivity models, accompany the code.
"""

from functools import lru_cache
from pathlib import Path
from collections import OrderedDict
import sys, json, os
import pandas as pd
import numpy as np

P = Path(__file__).resolve().parent
W = Path(os.environ.get("AOT_BASE", P.parents[1] / "work" / "benchmark")).resolve()
X = Path(os.environ.get("AOT_ANALYSIS", P.parents[1] / "work" / "extend")).resolve()
EP = ["LDH", "Ames", "ARE", "MMP", "AhR", "ERa"]
CELLS = ["HepaRG", "MCF7"]
NAMES = {
    "MCF7": "MCF-7",
    "HepaRG": "HepaRG",
    "both": "Shared",
    "screening": "Screening",
    "graphscreening": "Graph eligible",
    "all": "Both settings",
}
ABBR = {
    "Q": "Selected QSAR",
    "LR": "Logistic regression",
    "KNN": "k-nearest neighbours",
    "SVM": "Tanimoto SVM",
    "RF": "Random forest",
    "DMP": "D-MPNN",
    "QS": "Five-family QSAR stack",
    "QB": "Extended structural stack",
    "V": "Selected PRnet or LDM",
    "V3": "Selection including DeepICER",
    "M": "Measured landmarks",
    "Whole": "Measured wide panel",
    "PR": "PRnet",
    "LDM": "Perturbed-GE-LDM",
    "DIC": "DeepICER",
    "Gcn": "DeepICER graph pool",
    "RDIC": "DeepICER + RNA correction",
    "RPR": "PRnet + RNA correction",
    "RLDM": "LDM + RNA correction",
    "Mean": "Training mean",
    "sMean": "Mean of signed ranks",
    "kNN": "One neighbour",
    "Ridge": "Ridge regression",
    "sRidge": "Ridge on signed ranks",
    "Plate": "Plate split",
    "CPA": "chemCPA",
    "CG": "CellGemma decoder",
    "DCE": "DeepCE",
    "sL": "DeepCE with scLong embeddings",
    "LPM": "LPM",
    "sLPM": "LPM, rescaled inputs",
    "ExPO": "ExPO",
    "LoRA": "CellGemma with LoRA",
    "TunePR": "PRnet, output layer",
    "TuneLDM": "LDM, output layer",
    "TuneDIC": "DeepICER, output layer",
    "AllRNA": "Stack of eight RNA predictors",
    "AllDev": "Stack with training means removed",
    "Imputed": "Wide panel imputed from landmarks",
    "WideNN": "One neighbour, wide panel",
    "WideRR": "Ridge, wide panel",
    "Magnitude": "Response magnitude",
    "Sim": "Four correlations with the mean",
    "Sim1": "Correlation after averaging",
    "GeneShuffle": "Shuffled gene identities",
    "OneV": "Predicted, selected setting",
    "OneM": "Measured, selected setting",
    "OneRNAV": "Adapted, selected setting",
    "OneWhole": "Wide panel, selected setting",
    "PN": "PerturbNet",
    "WAVE": "WAVE",
    "TSG": "TranSiGen",
    "MDCP": "MultiDCP",
    "MDCPdemo": "MultiDCP, alternative dose code",
    "XP": "XPert",
    "DrugXP": "XPert drug tokens",
    "KPGT": "KPGT features",
    "CenterM": "Centred measurement",
    "RNAV": "Selected model, matched RNA",
    "LabelV": "Selected model, labels",
    "JointV": "Selected model, joint",
    "FlexV": "Selected model, tuned readout",
    "FlexM": "Measured, tuned readout",
    "DirectFP": "Fingerprint MLP",
    "EightM": "Measured, eight levels",
    "EightV": "Predicted, eight levels",
}
for m in ["PR", "DIC", "LDM"]:
    for pre, label in [
        ("RNA", "matched RNA"),
        ("Label", "labels"),
        ("Joint", "joint"),
        ("Head", "head only"),
    ]:
        ABBR[pre + m] = ABBR[m] + ", " + label
    ABBR["R" + m + "Perm"] = ABBR[m] + ", shuffled training RNA"
for s in ["PR", "LDM", "DIC", "M"]:
    for p in ["Low", "Mid", "High", "Concat"]:
        ABBR[p + s] = ABBR[s] + ", " + p.lower()


def tidy(tab):
    tab = tab.copy()
    for k in ["cell", "cohort", "setting", "subset", "context"]:
        if k in tab:
            tab[k] = tab[k].replace(NAMES)
    if "endpoint" in tab:
        tab["endpoint"] = tab.endpoint.replace({"ERa": "ERα"})
    return tab


def frame(rows):
    return pd.DataFrame.from_records(rows)


def cut(t, keys):
    return t.loc[:, keys.split()].copy()


def main_sort(t):
    x = t.reset_index(drop=True).copy()
    keys = []
    for col, order in [
        ("cohort", CELLS + ["both", "screening", "graphscreening"]),
        ("cell", CELLS),
        ("endpoint", EP),
    ]:
        if col in t:
            x["_" + col] = x[col].map({a: i for i, a in enumerate(order)}).fillna(9)
            keys += ["_" + col]
    return x.sort_values(keys, kind="stable").drop(columns=keys) if keys else x


def unique_index(t, keys):
    z = t.drop(columns=["analysis"], errors="ignore").drop_duplicates().set_index(keys.split())
    assert z.index.is_unique, keys
    return z.sort_index()


def pretty(cohort):
    return "MCF7" if cohort.endswith("MCF7") else "both" if cohort.endswith("both") else "HepaRG"


class Results:
    def __init__(self, final=True):
        self.final = final
        self.stage = "all" if final else "proof_ready"
        self.rep = "repeats" if final else "proof_r3"
        self.xp = "xprepeat" if final else "proof_xp1"
        self.fx = "fixedrepeat" if final else "proof_tsg1"
        self.sources = set()
        self.tables = OrderedDict()
        self.perf = unique_index(self.data("performance"), "cohort endpoint arm")
        self.con = unique_index(self.data("differences"), "cohort endpoint arm reference")

    @lru_cache(None)
    def file(self, rel):
        self.sources.add("benchmark/"+rel)
        return pd.read_table(W / rel)

    def common(self, key):
        return self.file("stats/" + key + ".tsv")

    def data(self, key):
        p = self.stage + "/" + key
        if not self.final:
            if key == "resolution":
                p = "proof_wide/resolution"
            if key == "subgroups":
                p = "scrn/subgroups"
        return self.common(p)

    def add(self, key, title, note, t, group, freeze=2, sort=True):
        assert len(t) and key not in self.tables and t.columns.is_unique and len(key) <= 31, key
        assert not np.isinf(t.select_dtypes(include="number").to_numpy(dtype=float,na_value=np.nan)).any(), key
        if sort:
            t = main_sort(t)
        self.tables[key] = dict(
            title=title, note=note, data=tidy(t).reset_index(drop=True), group=group, freeze=freeze
        )

    def primary(self):
        t = self.common("primary")
        d = frame(
            [
                dict(
                    setting=r.context,
                    endpoint=r.endpoint,
                    n=r.n,
                    positive=r.positive,
                    groups=r.n_groups,
                    q=r.q_auroc,
                    qv=r.qv_auroc,
                    delta=r.delta_auroc_qv_minus_q,
                    lo=r.delta_auroc_qv_minus_q_lo,
                    hi=r.delta_auroc_qv_minus_q_hi,
                    p=r.p_permutation,
                    adjusted=r.p_holm,
                    valid=r.valid_bootstraps,
                    swaps=r.permutations,
                )
                for r in t.itertuples()
            ]
        )
        assert len(d) == 12 and d.swaps.eq(10000).all()
        self.add(
            "Primary",
            "Does a predicted profile improve discrimination over QSAR?",
            "ΔAUROC = Q + V minus Q. CIs use 2,000 paired scaffold resamples. The 12 two-sided scaffold swap tests form one Holm family.",
            d.rename(columns={"setting": "cohort"}),
            "Main",
        )
        rows = []
        for c, h in zip(CELLS, "HF"):
            for e in EP:
                z = self.perf.loc[c, e]
                n = int(z.at["Q", "n"])
                pm = d[(d.setting == c) & (d.endpoint == e)].iloc[0]
                assert n == pm.n and abs(z.at["Q+" + h + "V", "gain"] - pm.delta) < 1e-13

                def au(m):
                    return z.at[m, "auc"]

                row = dict(
                    cohort=c,
                    endpoint=e,
                    n=n,
                    positive=pm.positive,
                    q=au("Q"),
                    v=au(h + "V"),
                    m=au(h + "M"),
                    qv=au("Q+" + h + "V"),
                    qm=au("Q+" + h + "M"),
                    qw=au("Q+" + h + "Whole"),
                    qs=au("QS"),
                    qsv=au("QS+" + h + "V"),
                    qsm=au("QS+" + h + "M"),
                    qsw=au("QS+" + h + "Whole"),
                )
                rows.append(row)
        self.add(
            "AUROC",
            "Discrimination in the two primary screens",
            "All entries after the sample counts are AUROCs. Q selects one model. QS stacks the five structural families. M and W denote 969 and 18,917 measured genes.",
            frame(rows),
            "Main",
        )
        rows = []
        for c, h in zip(CELLS, "HF"):
            for e in EP:
                z = self.perf.loc[c, e]
                for m in [
                    "Q",
                    "LR",
                    "KNN",
                    "SVM",
                    "RF",
                    "DMP",
                    "QS",
                    "QB",
                    "V",
                    "V3",
                    "PR",
                    "LDM",
                    "DIC",
                    "Gcn",
                    "RPR",
                    "RLDM",
                    "RDIC",
                    "kNN",
                    "Ridge",
                    "CPA",
                    "ExPO",
                    "LPM",
                    "sLPM",
                    "CG",
                    "DCE",
                    "sL",
                    "AllRNA",
                    "AllDev",
                    "TunePR",
                    "TuneLDM",
                    "TuneDIC",
                    "LoRA",
                    "DirectFP",
                    "M",
                    "Whole",
                    "Imputed",
                    "WideNN",
                    "WideRR",
                    "Sim",
                    "Sim1",
                    "Magnitude",
                    "GeneShuffle",
                ]:
                    pure = m in ["Q", "LR", "KNN", "SVM", "RF", "DMP", "QS", "QB"]
                    label = m if pure else h + m
                    for k, desc in [(label, "Alone")] + (
                        [] if pure else [("Q+" + label, "With Q"), ("QS+" + label, "With QS")]
                    ):
                        if k not in z.index:
                            if self.final and desc != "With QS":
                                raise KeyError((c, e, k))
                            continue
                        r = z.loc[k]
                        rows.append(
                            dict(
                                cohort=c,
                                endpoint=e,
                                model=ABBR[m],
                                mode=desc,
                                arm=k,
                                n=r.n,
                                positive=r.positive,
                                auc=r.auc,
                                auc_lo=r.auc_lo,
                                auc_hi=r.auc_hi,
                                ap=r.ap,
                                brier=r.brier,
                                logloss=r.logloss,
                                pair_auc=r.pair_auc,
                                macro_auc=r.macro_auc,
                                sens=r.sens,
                                spec=r.spec,
                                valid=r.valid,
                            )
                        )
        self.add(
            "Models",
            "Individual models and combinations",
            "Metrics apply to the model in the indicated mode. AUROC limits are for the score itself. Sensitivity and specificity use a threshold of 0.5. See Supplementary Note 7.",
            frame(rows),
            "Main",
            3,
        )
        a = self.data("pooled")
        desired = [
            ("Q+*V", "Q"),
            ("Q+*M", "Q"),
            ("Q+*Whole", "Q"),
            ("QS", "Q"),
            ("Q+*M", "Q+*V"),
            ("Q+*Whole", "Q+*M"),
            ("Q+*Whole", "Q+*Imputed"),
            ("Q+*M+*V", "Q+*M"),
            ("QS+*V", "QS"),
            ("QS+*M", "QS"),
            ("QS+*Whole", "QS"),
            ("Q+*AllRNA", "Q"),
            ("QS+*AllRNA", "QS"),
            ("Q+*AllDev", "Q+*AllRNA"),
            ("Q+*M", "Q+*AllRNA"),
            ("QS", "Q+*V"),
            ("Q+*DIC", "Q"),
            ("Q+*Gcn", "Q"),
            ("Q+*Gcn+*DIC", "Q+*Gcn"),
            ("Q+*LoRA", "Q+*CG"),
            ("Q+*sL", "Q+*DCE"),
            ("Q+*sLPM", "Q+*LPM"),
            ("Q+*Sim", "Q"),
            ("Q+*Magnitude", "Q"),
            ("Q+*Sim+*Magnitude+*Whole", "Q+*Sim+*Magnitude"),
            ("Q+*Sim+*Magnitude+*M", "Q+*Sim+*Magnitude"),
            ("Q+*WideRR", "Q+*Ridge"),
            ("Q+*WideNN", "Q+*kNN"),
            ("Q+*Imputed", "Q+*M"),
            ("Q+*ScaleWhole", "Q"),
        ]
        for m in "PR LDM DIC".split():
            desired.extend(
                [("Q+*" + t + m, "Q+*" + m) for t in ["R", "RNA", "Label", "Joint", "Tune"]]
            )
        for term in ["Mix", "Bal"]:
            desired.append(("*Swap" + term + "DIC", "*Swap" + term + "Gcn"))
        u = (
            frame([dict(arm=k, reference=r, order=i) for i, (k, r) in enumerate(desired)])
            .merge(a, on=["arm", "reference"])
            .sort_values("order")
        )
        if self.final:
            assert len(u) == len(desired) * 3 and u.draws.eq(5000).all()
        self.add(
            "Paired means",
            "Equal-weight comparisons over endpoints",
            "Asterisk indicates the corresponding setting. Positive differences favour the first arm. Shared scaffolds receive the same bootstrap weight across tasks. No multiplicity tests.",
            cut(
                u,
                "subset arm reference tasks higher mean mean_lo mean_hi median median_lo median_hi min max draws union_n union_groups",
            ),
            "Main",
            3,
            False,
        )

    def rna(self):
        for key, label, source, desc in [
            (
                "Fidelity",
                "Profile recovery by exposure level",
                "fidelity",
                "The averaged profile is evaluated after combining concentrations. Plate split is a within-study repeatability reference.",
            ),
            (
                "Repeatability",
                "Identification among repeatable responses",
                "fidelity_matched_repeats",
                "Both query and alternatives must have mean replicate correlation of at least 0.20. The assessed count precedes this filter.",
            ),
        ]:
            a = self.common(source)
            a = a[a.model.isin(ABBR) & ~a.model.str.startswith("exact")].copy()
            a["model"] = a.model.map(ABBR)
            a["level"] = a.level.replace(
                {"middle": "Mid", "high": "High", "integrated": "Averaged", "low": "Low"}
            )
            pre = "n_assessed " if source.endswith("repeats") else ""
            self.add(
                key,
                label,
                desc,
                cut(
                    a,
                    "cell level model "
                    + pre
                    + "n n_groups rho rho_lo rho_hi id id_lo id_hi foil specific top50",
                ),
                "Profiles",
                3,
            )
        prof = unique_index(self.common("fidelity_contrasts"), "cell endpoint first second")
        rows = []
        for c, h in zip(CELLS, "HF"):
            for e in EP:
                for m in ["PR", "LDM", "DIC"]:
                    k = "R" + m
                    d = self.con.loc[c, e, "Q+" + h + k, "Q+" + h + m]
                    x = prof.loc[c, e, k, m]
                    assert x.n == d.n
                    rows.append(
                        dict(
                            cohort=c,
                            endpoint=e,
                            model=ABBR[m],
                            n=d.n,
                            rho_base=x.rho_second,
                            rho_new=x.rho_first,
                            rho_change=x.rho,
                            rho_lo=x.rho_lo,
                            rho_hi=x.rho_hi,
                            reference_auc=d.reference_auc,
                            arm_auc=d.arm_auc,
                            delta=d.auc,
                            lo=d.lo,
                            hi=d.hi,
                        )
                    )
        assert len(rows) == 36
        self.add(
            "RNA correction",
            "Changes in profile agreement and discrimination",
            "Each row covers the same labelled parents for both metrics. The correction uses RNA from training folds. All differences subtract the frozen model.",
            frame(rows),
            "Profiles",
            3,
        )
        u = self.common("plate_factorial").copy()
        u["input"] = u.drug.replace({"plate": "Original", "swap": "Shuffled"})
        u.loc[u.model == "Mean", "input"] = "Control only"
        u["model"] = u.model.replace({"PR": "PRnet"})
        u["controls"] = u.shared.map({0: "Split", 1: "Shared"})
        self.add(
            "Plate controls",
            "L1000 comparisons with plate and compound identity varied separately",
            "For 4,865 repeated compounds, each fraction is the frequency with which the correct match outranked the named alternative. Plate-pair definition in Supplementary Note 9.",
            cut(
                u,
                "model input controls parents plate_pairs other_compound other_plate_identification other_plate both_changed rho_same rho_other_compound rho_other_plate rho_both_changed",
            ),
            "Profiles",
        )
        u = self.common("context").copy()
        u["model"] = u.model.map(ABBR)
        self.add(
            "Cross-setting",
            "Recovery of chemical identity across exposure settings",
            "All shared compounds or those with one stock per setting and concentrations within a factor of 1.1. Identification is averaged over both directions.",
            cut(
                u,
                "model level subset n genes groups rho rho_lo rho_hi unmatched specific id id_lo id_hi id_HF id_FH",
            ),
            "Profiles",
        )

    def changes(self):
        contrast = "cohort endpoint arm reference n positive arm_auc reference_auc auc lo hi valid"
        v = self.data("differences")

        def pair(z):
            return cut(z, contrast).drop_duplicates().rename(columns={"auc": "delta"})

        a = v[
            v.cohort.isin(CELLS)
            & v.analysis.isin(["adaptation", "LoRA", "gene_representation", "objective"])
        ]
        a = a[a.arm.str.startswith("Q+")]
        self.add(
            "Adaptation",
            "Changes from the indicated comparator after training",
            "The first arm is compared with the second on identical compounds. R uses the training screens. RNA, Joint and Label restrict training to the same labelled compounds.",
            pair(a),
            "Training",
            3,
        )
        b = v[
            v.cohort.isin(CELLS)
            & v.analysis.eq("trained_head")
            & v.arm.str.startswith(("Q+", "QS+"))
        ]
        self.add(
            "Task heads",
            "Classifier fitted with the adapter versus controls",
            "The suffix head retains the learned classification layer. Head before a model name trains only that layer on unchanged features. DirectFP uses the molecular fingerprint.",
            pair(b),
            "Training",
            3,
        )
        c = v[
            v.cohort.eq("both")
            & v.analysis.isin(["context", "complement"])
            & v.arm.str.startswith("Q+")
        ]
        c = c[c.arm.str.match(r"^Q\+H(?:M|V|RNAV|Whole|DIC)(?:\+F(?:M|V|RNAV|Whole|DIC))?$")]
        self.add(
            "Shared compounds",
            "Within-compound comparisons of exposure settings",
            "H and F denote HepaRG and MCF-7. One denotes the setting selected in training. Each comparison holds the assay, compounds, structural reference and test folds fixed.",
            pair(c).drop(columns="cohort"),
            "Main",
            2,
        )
        w = self.data("resolution")
        self.add(
            "Gene coverage",
            "Contribution of gene identity and panel size",
            "Fixed and scaled penalties correspond to C = 1 and C = 969 divided by panel size. Positive values favour the panel over the indicated reference. Panels stay fixed in the bootstrap.",
            cut(w, "subset method genes panels reference ref_size mean lo hi draws"),
            "Profiles",
            2,
            False,
        )
        y = self.common(self.rep + "/performance")
        a = self.data("performance")
        opt = ["", "r1", "r2", "r3", "fp", "omit", "clean", "rep", "ncats", "low"]
        labels = [
            "Original",
            "Resplit 1",
            "Resplit 2",
            "Resplit 3",
            "Linked fingerprints",
            "Largest omitted",
            "Single SMILES",
            "At least two replicates",
            "NCATS concordant",
            "Two doses",
        ]
        allp = unique_index(pd.concat([a, y]), "cohort endpoint arm")
        out = []
        for c, h in zip(CELLS, "HF"):
            for e in EP:
                for head, lab in zip(opt, labels):
                    if head == "low" and c != "MCF7" or head == "ncats" and e in EP[:2]:
                        continue
                    k = head + c
                    if (k, e, "Q") not in allp.index:
                        assert not self.final, k
                        continue
                    z = allp.loc[k, e]
                    for m in ["V", "M", "Whole", "Imputed", "DIC", "Gcn"]:
                        if "Q+" + h + m not in z.index:
                            if self.final and head in opt[:6]:
                                raise LookupError((k, e, m))
                            continue
                        r = z.loc["Q+" + h + m]
                        out.append(
                            dict(
                                cohort=c,
                                endpoint=e,
                                split=lab,
                                model=ABBR[m],
                                n=r.n,
                                positive=r.positive,
                                groups=r.n_groups,
                                q=z.at["Q", "auc"],
                                auc=r.auc,
                                delta=r.gain,
                                lo=r.gain_lo,
                                hi=r.gain_hi,
                                valid=r.valid,
                            )
                        )
        self.add(
            "Robustness",
            "Scaffold assignment and eligibility checks",
            "ΔAUROC compares Q plus the indicated profile or graph score with the refitted Q. The alternative assignments reuse compounds. The estimates are dependent.",
            frame(out),
            "Checks",
            3,
        )
        cd = unique_index(
            pd.concat([v, self.common(self.rep + "/differences")]), "cohort endpoint arm reference"
        )
        out = []
        for k, lab in zip(opt[:6], labels[:6]):
            for c, h in zip(CELLS, "HF"):
                for e in EP:
                    for a1, b1, description in [
                        ("Q+*Whole", "Q+*M", "Measured versus landmarks"),
                        ("Q+*Whole", "Q+*Imputed", "Measured versus imputed"),
                        ("*SwapMixDIC", "*SwapMixGcn", "Response versus graph, cosine"),
                        ("*SwapBalDIC", "*SwapBalGcn", "Response versus graph, scaled"),
                    ]:
                        key = k + c, e, a1.replace("*", h), b1.replace("*", h)
                        if key not in cd.index:
                            assert not self.final, key
                            continue
                        r = cd.loc[key]
                        out.append(
                            dict(
                                cohort=c,
                                endpoint=e,
                                split=lab,
                                contrast=description,
                                n=r.n,
                                positive=r.positive,
                                arm_auc=r.arm_auc,
                                reference_auc=r.reference_auc,
                                delta=r.auc,
                                lo=r.lo,
                                hi=r.hi,
                                valid=r.valid,
                            )
                        )
        self.add(
            "Repeated contrasts",
            "Measured coverage and response kernels across partitions",
            "The first two comparisons add the respective profiles to Q. The latter two compare DeepICER and its graph pool in the support vector component of the five-family stack.",
            frame(out),
            "Checks",
            3,
        )
        orig = ["exact", "tsg", "xpHepaRG", "xpMCF7"]
        opnames = ["HepaRG · 10 µM", "HepaRG · KPGT", "HepaRG · XPert", "MCF-7 · XPert"]
        a0 = v.loc[v.cohort.isin(orig)]
        z = unique_index(
            pd.concat(
                [a0, self.common(self.xp + "/differences"), self.common(self.fx + "/differences")]
            ),
            "cohort endpoint arm reference",
        )
        out = []
        for c, lab in zip(orig, opnames):
            h = "F" if c == "xpMCF7" else "H"
            for i in range(4):
                k = (
                    c
                    if i == 0
                    else "xp" + str(i) + c[2:]
                    if c.startswith("xp")
                    else "r" + str(i) + c
                )
                for e in EP:
                    methods = ["PR", "LDM", "DIC", "M"] + (
                        ["XP"]
                        if c.startswith("xp")
                        else ["PN", "WAVE", "MDCP", "MDCPdemo"] + (["TSG"] if c == "tsg" else [])
                    )
                    for m in methods:
                        base = ["QS", "QS+" + h + "DrugXP"] if m == "XP" else ["QS"]
                        for b in base:
                            arm = b + "+" + h + m
                            if (k, e, arm, b) not in z.index:
                                assert not self.final, (k, e, arm, b)
                                continue
                            t = z.loc[k, e, arm, b]
                            out.append(
                                dict(
                                    setting=lab,
                                    endpoint=e,
                                    split="Original" if not i else f"Resplit {i}",
                                    model=ABBR[m],
                                    reference=b,
                                    n=t.n,
                                    positive=t.positive,
                                    arm_auc=t.arm_auc,
                                    reference_auc=t.reference_auc,
                                    delta=t.auc,
                                    lo=t.lo,
                                    hi=t.hi,
                                    valid=t.valid,
                                )
                            )
        self.add(
            "Restricted sets",
            "Fixed exposures and dictionary-dependent response models",
            "Adding a response score to the structural stack or to that stack plus XPert drug tokens. KPGT requires a matched graph vector. Blank limits indicate sparse classes.",
            frame(out),
            "Checks",
            3,
        )

    def screen(self):
        z = self.data("performance")
        w = self.data("differences")
        if not self.final:
            z = self.common("proof_scstack/performance")
            w = self.common("proof_scstack/differences")
        a = z[
            (z.cohort == "screening")
            & z.arm.isin(
                [
                    "Q",
                    "QS",
                    "QB",
                    "OneV",
                    "Q+OneV",
                    "QS+OneV",
                    "QB+OneV",
                    "Q+OneRNAV",
                    "QS+OneRNAV",
                    "Q+FV",
                    "Q+HV",
                    "Q+FDIC",
                    "Q+HDIC",
                    "Q+HGcn",
                    "Q+FGcn",
                ]
            )
        ]
        a = pd.concat(
            [
                a,
                z[
                    (z.cohort == "graphscreening")
                    & z.arm.isin(["Q", "Q+FDIC", "Q+HDIC", "Q+HGcn", "Q+FGcn"])
                ],
            ]
        )
        self.add(
            "Screening",
            "Prediction for chemicals outside both screens",
            "All gains use the same selected QSAR as the reference. The graph-eligible Ames comparison omits one compound. The LDH results are descriptive.",
            cut(
                a,
                "cohort endpoint arm n positive prevalence auc auc_lo auc_hi gain gain_lo gain_hi pair_auc pair_gain ap ap_gain brier brier_change valid",
            ),
            "Screening",
        )
        t = w[
            (w.cohort == "screening")
            & w.analysis.isin(["ensemble_vs_combined", "setting_selection"])
        ]
        t = t[t.arm.str.startswith("QS")]
        self.add(
            "Structural stack",
            "Does predicted expression improve the stronger screening reference?",
            "The five-family stack is compared directly with Q plus a predicted profile. Other rows evaluate the additional contribution of the selected profile to the stack.",
            cut(
                t, "endpoint arm reference n positive arm_auc reference_auc auc lo hi valid"
            ).rename(columns={"auc": "delta"}),
            "Screening",
        )
        t = self.data("subgroups")
        t = t[
            (t.cohort == "screening")
            & t.group.isin(
                [
                    "low",
                    "middle",
                    "high",
                    "no_parent2",
                    "unlisted2",
                    "unlisted3",
                    "outside_replication",
                    "unlisted2_no_replication",
                    "fingerprint_unique",
                ]
            )
            & t.arm.isin(["Q", "Q+OneV", "QS"])
        ]
        names = {
            "low": "Similarity below 0.4",
            "middle": "0.4 to below 0.7",
            "high": "Similarity at least 0.7",
            "no_parent2": "No parent match, two",
            "unlisted2": "No match, two lists",
            "unlisted3": "No match, three lists",
            "outside_replication": "Outside GSE296254",
            "unlisted2_no_replication": "No match, two lists or GSE",
            "fingerprint_unique": "No identical fingerprint",
        }
        t = t.copy()
        t["group"] = t.group.map(names)
        self.add(
            "Screening subsets",
            "Maximum training similarity and overlap with model catalogues",
            "Two lists refer to PRnet and LDM. The third is DeepICER. No match excludes both parent and scaffold matches unless only parent is specified. See Supplementary Note 10.",
            cut(
                t, "endpoint group arm n positive n_groups auc gain gain_lo gain_hi ap brier valid"
            ),
            "Screening",
        )
        t = self.common("transfer_screen")
        t = t[t.arm.isin(["Q", "QS", "Q+HV", "Q+FV", "Q+HDIC", "Q+FDIC", "Q+HGcn", "Q+FGcn"])]
        self.add(
            "Transfer to screening",
            "Training limited to the profiled cohort",
            "The setting names identify the training set. The test compounds are the same as in screening. Full uses all eligible parents. Graph excludes one Ames compound.",
            cut(
                t, "cohort endpoint support arm reference n positive auc delta lo hi ap brier valid"
            ),
            "Screening",
        )
        t = self.common("transfer")
        self.add(
            "HepaRG transfer",
            "Prediction on new structures in GSE296254",
            "Averaged predictions from five source fits. Both subsets use an independent expression study. The exact subset requires the same SMILES in the inventory and the new screen.",
            cut(
                t, "endpoint group arm n positive n_groups auc gain gain_lo gain_hi ap brier valid"
            ),
            "Checks",
        )
        t = self.data("secondary")
        self.add(
            "Precision and capture",
            "Average precision, Brier score and screening at 10% of the population",
            "Capture and precision refer to the highest-ranked tenth, rounding up. Ties at the boundary contribute fractionally. All limits are paired scaffold bootstrap percentiles.",
            cut(
                t,
                "cohort endpoint arm n positive prevalence top_decile_n ap ap_lo ap_hi ap_diff ap_diff_lo ap_diff_hi brier brier_diff brier_diff_lo brier_diff_hi capture capture_lo capture_hi precision precision_lo precision_hi",
            ),
            "Checks",
            3,
        )
        t = self.data("calibration")
        t = t[
            t.cohort.isin(CELLS + ["both", "screening"])
            & t.arm.isin(["Q", "QS", "Q+HV", "Q+FV", "Q+OneV", "Q+HM", "Q+FM", "Q+HM+FM"])
        ]
        self.add(
            "Calibration",
            "Probability calibration on held-out compounds",
            "Slope and intercept use the log odds of the prediction. ECE is the weighted absolute error over ten fixed bins. See Supplementary Note 7.",
            cut(
                t,
                "cohort endpoint arm n positive observed mean_predicted brier brier_skill calibration_intercept calibration_slope ece10",
            ),
            "Checks",
            3,
        )

    def training(self):
        source = "validation" if self.final else "tmp/audit"
        a = self.data("selection")
        a = a[a.cohort.isin(CELLS + ["both", "screening"]) & (a.excluded == 0)]
        self.add(
            "Selections",
            "Outer-fold decisions based on internal validation",
            "The model choice used only the training data for the indicated outer partition. Inner AUROC is the selection score. The appended number denotes C, neighbour count or minimum leaf size.",
            cut(a, "cohort endpoint outer rule choice training_n test_n test_positives inner_auc"),
            "Training",
            3,
        )
        t = self.file(source + "/training_summary.tsv")
        self.add(
            "Stopping",
            "Training and validation diagnostics by objective",
            "All validation fits include each rate and seed. Best epochs summarize fits at the selected rate. Refits use the seed-specific median of best epochs, rounded up.",
            cut(
                t,
                "block model validations at_selected_rate refits patience hard_caps max_error best_at_zero n_at_zero_refit above_100 above_300 all_stop_med all_stop_max best_q1 best_med best_q3 refit_q1 refit_med refit_q3 refit_max",
            ),
            "Training",
        )
        self.add(
            "Extensions",
            "Complete validation traces after extending early limits",
            "These fits reached 300 epochs in the initial run. The original loss sequence was reproduced before extending training to the stopping criterion. Epoch changes are assessed before recalibration.",
            self.file("validation/extensions_local.tsv"),
            "Training",
            2,
        )
        if self.final:
            # Matched comparisons on the original and expanded search ranges.
            extended = self.file("validation/wider_rates.tsv").copy()
            assert len(extended) == 12 and extended.groupby("cell").size().eq(4).all()
            extended["cell"] = extended["cell"].replace({"both": "All 12 comparisons"})
            extended["model"] = extended["model"].replace({"LDM": "Perturbed-GE-LDM"})
            self.add(
                "Learning rates",
                "Weight adaptation across two learning-rate grids",
                "Supplementary Note 6. Means of paired AUROCs for QSAR plus RNA. Differences use the wider grid first. Limits are 95% intervals from 5,000 joint scaffold draws. Each task is one assay in one setting.",
                cut(
                    extended,
                    "cell model tasks unchanged original wider wider_minus_unchanged wider_minus_unchanged_lo wider_minus_unchanged_hi wider_minus_original wider_minus_original_lo wider_minus_original_hi higher_after_wider_search",
                ),
                "Training",
                2,
                sort=False,
            )
            # A separate exploratory analysis after the six-rate LoRA experiment.
            means = self.file("validation/cellgemma_averages.tsv").copy()
            assays = self.file("validation/cellgemma_assays.tsv").copy()
            assert len(means) == 3 and len(assays) == 12 and assays.n.sum() == 11097
            means["cell"] = means.cell.replace({"both": "All 12 comparisons"})
            means["endpoint"] = "Mean"
            for col in ("unchanged", "original", "six"):
                ref = (
                    extended[extended.branch == "LoRA"]
                    .set_index("cell")
                    .loc[means.cell, "wider" if col == "six" else col]
                )
                assert np.allclose(means[col], ref, atol=2e-11, rtol=0)
                assert np.max(abs(assays["ten_minus_" + col] - (assays.ten - assays[col]))) < 2e-11
            data = pd.concat([means, assays], ignore_index=True)
            self.add(
                "CellGemma rates",
                "CellGemma after extending the low-rank update to ten rates",
                "Exploratory follow-up to Learning rates. All AUROCs include QSAR. Before update uses the trained decoder. Differences subtract the indicated reference from the ten-rate result. Limits are 95% intervals from 5,000 joint scaffold draws.",
                cut(
                    data,
                    "cell endpoint unchanged original six ten ten_minus_unchanged ten_minus_unchanged_lo ten_minus_unchanged_hi ten_minus_original ten_minus_original_lo ten_minus_original_hi ten_minus_six ten_minus_six_lo ten_minus_six_hi",
                ),
                "Training",
                2,
                sort=False,
            )
        z = self.file("validation/architectures.tsv")
        self.add(
            "Parameters",
            "Trainable parameters for the response-fitting experiments",
            "The audit counts parameters eligible for updates, and those on a differentiable path to the loss. Frozen encoders are excluded from the trainable count.",
            z,
            "Training",
            1,
        )
        t = frame(
            [json.loads(p.read_text()) for p in sorted((W / "validation/masking").glob("*.json"))]
        )
        assert (
            len(t) == 19 and t.maximum_trace_error.max() == 0 and t.maximum_output_error.max() == 0
        )
        self.add(
            "Masking",
            "Replay after deleting held-out measurements and labels",
            "We repeated one validation trajectory and the outer refits at the selected rate for each row. Errors are maximum absolute deviations from the original values.",
            t,
            "Training",
            2,
        )

    def follow_up(self):
        """Figure-level comparisons and all assay strata used to qualify them."""
        add = self.add
        read = self.common
        pair = read("within_structure_macro")
        assays = read("within_structure")
        assert len(assays) == 12 * len(pair) and set(pair.bands) == {1, 2, 5, 10}
        add(
            "Conditional ranking",
            "Do RNA scores distinguish chemicals at a similar structural score?",
            "Supplementary Note 11. Bands allow repeated use of compounds. See Rank resolution for Fig. 4. Adjacent pairs uses the original two-model rule. Each pair shares an outer fold and a stratum of the named structural reference. Ranking is the probability of a correct ordering, averaging over 12 tasks. A tie receives half credit. Ref denotes a combined classifier.",
            pair.rename(columns={"auroc": "ranking"}),
            "Main",
            2,
        )
        add(
            "Ranking by assay",
            "Conditional ordering probabilities for every assay and setting",
            "Band count 1 retains all within-fold pairs. Positive and negative paired counts refer to unique parents contributing to one or more pairs. Differences use the same eligible pairs.",
            assays.rename(columns={"auroc": "ranking"}),
            "Main",
            2,
        )
        add(
            "Gene and culture budget",
            "Panel breadth and culture count at prediction time",
            "Fig. S18. The same compounds and trained classifiers enter each comparison. Vs three landmarks subtracts AUROC from triplicate landmark measurements. Counts are per concentration.",
            read("replicate_macro"),
            "Profiles",
            2,
        )
        add(
            "Cultures by assay",
            "Changing the number of cultures within each task",
            "AUROC is averaged over culture choices before forming the contrasts. Replicates 0 denotes a classifier that does not use measured test RNA. Change compares the specified culture count with three.",
            read("replicate_budget"),
            "Profiles",
            2,
        )
        add(
            "Model choice",
            "How does the criterion for selecting a response predictor affect AUROC?",
            "Supplementary Note 12 and Fig. S19. The named rule is compared with the structural base or another rule. Within and macro are pair-weighted and equally weighted within-fold contrasts.",
            read("choice_macro"),
            "Training",
            2,
        )
        add(
            "Choices by fold",
            "Choices on the training side of every structural partition",
            "Agreement and identification use no assay labels. All denotes a common choice for each setting and outer fold. The remaining rules select within assays. See Supplementary Note 12.",
            read("choice_decisions"),
            "Training",
            3,
        )
        add(
            "Choice by assay",
            "Assay-specific effects of each choice of response model",
            "Gain is the difference from the model or reference in the Relative to column. AUROC reports the first model. Negative gains favour the comparator.",
            read("choice_cases"),
            "Training",
            2,
        )
        add(
            "Plate identity",
            "Chemical identification with plate identity held fixed or varied",
            "Supplementary Fig. S4. Identification compares the correct match with alternatives. The difference in identification is mixed minus same plate. Shared indicates that the same control half was used for prediction and measurement. Intervals resample plates.",
            read("lincs_plate_summary"),
            "Profiles",
            2,
        )
        add(
            "Neighbours",
            "Plate and compound identity in local neighbourhoods",
            "Supplementary Note 9. In gene space, seed 0 denotes a deterministic calculation in 969 dimensions. Projection rows report three UMAP seeds. The random expectation excludes the query. Ties at the boundary share the remaining weight.",
            read("plate_neighbours"),
            "Profiles",
            2,
        )
        p = read("signature_recovery")
        group = "Pathways"
        q = p[p.collection.eq("All")].copy()
        add(
            "Pathway rankings",
            "Do input profiles rank compounds by responses in a separate gene set?",
            "Fig. 5a and Supplementary Figs. S20–S22. Mean Spearman correlation across k eligible pathways. The minimum number of genes applies on both sides. Comp and Comp1 use 17,948 non-landmarks. Use the Unit column to distinguish resampling designs.",
            cut(
                q,
                "cell scope source reference unit footprint minimum k n n_groups rho lo hi vs_expo vs_expo_lo vs_expo_hi draws",
            ),
            group,
            3,
        )
        grid = read("signature_grid").query("reference==10")
        add(
            "Upper decile",
            "Recovery of the highest decile in the non-landmark reference",
            "Supplementary Note 13. The conditional fraction uses the indicated input decile as denominator. Lift divides this by the reference fraction. Combined estimates average over the two settings.",
            cut(
                grid,
                "cell source landmark reference conditional conditional_lo conditional_hi marginal lift lift_lo lift_hi n signatures rotations draws",
            ).rename(columns={"landmark": "input_decile", "reference": "target_decile"}),
            group,
        )
        add(
            "Exchange settings",
            "Do predicted rankings identify the correct exposure setting?",
            "Fig. S21. Matched and exchanged use the same 705 chemicals. Difference subtracts the exchanged setting from the matched comparison. Direct contrasts identify both sources. A blank setting denotes an average.",
            read("signature_transfer"),
            group,
        )
        v = read("signature_assay_macro").assign(kind="Pathway")
        w = read("signature_sensitivity_macro").assign(draws=5000)
        vs = pd.concat([v, w], ignore_index=True)
        add(
            "Pathway utility",
            "Assay discrimination using pathways, individual genes or components",
            "Supplementary Fig. S22. The metric identifies an AUROC, a gain or a contrast with a second representation. Read Pathways in the Reading guide for the direction and denominator. Means weight each task equally.",
            cut(vs, "cell mode source kind metric n_tasks mean lo hi higher draws"),
            group,
        )
        perms = []
        for tag, field in [
            ("correlation", "signature_specificity"),
            ("independent cultures", "signature_cultures"),
            ("AUROC gain", "signature_matched"),
        ]:
            t = read(field).assign(measure=tag)
            perms.append(t)
        add(
            "Matched genes",
            "Sensitivity to reassigning genes with similar abundance",
            "Observed is the result for the annotated sets. N as large counts permutations at least as large as observed. The two quantiles describe the central 95% of permuted values. These are empirical controls, separate from the scaffold intervals.",
            cut(
                pd.concat(perms, ignore_index=True),
                "measure cell source collection mode observed median q025 q975 n_as_large n_null",
            ).rename(columns={"observed": "annotated"}),
            group,
        )
        p = read("pathway_effects")
        broad = p[p.source.isin(["Whole", "Named"])]
        add(
            "Response contrasts",
            "Active minus inactive responses for all six assays",
            "Note 14. Standard divides the contrast by its response standard deviation. Sim limits cover the response panel simultaneously. Level 8 minus 4 is a paired contrast of effects. Other gene panels and predictions are in stats/pathway_effects.tsv.",
            cut(
                broad,
                "cell endpoint source level collection signature n positive groups difference difference_lo difference_hi standard standard_lo standard_hi standard_sim_lo standard_sim_hi draws",
            ),
            group,
            3,
        )
        p = read("pathway_adjusted")
        add(
            "Joint assay effects",
            "Shared chemicals with four complete Tox21 calls",
            "Note 14. Regression coefficients for the individual label, all four labels together, or all four plus the magnitude of the global response. Standard uses the response SD. Sim limits cover the indicated panel simultaneously. Other populations are in Online Resource 4.",
            cut(
                p[p.source.isin(["Whole", "Named"]) & p.population.eq("shared")],
                "cell endpoint level adjustment source collection signature n positive n_groups coefficient coefficient_lo coefficient_hi standard standard_lo standard_hi standard_sim_lo standard_sim_hi draws",
            ),
            group,
            3,
        )
        add(
            "Stress comparator",
            "ARE and MMP effects when the reference group also changes",
            "Supplementary Note 14. Here the reference changes from assay negatives to double negatives on excluding dual actives. See Fixed controls for Fig. 5c, which retains the same double negatives. Single denotes one setting only.",
            cut(
                read("paired_pathway_similarity"),
                "cell population source level comparison n both are_yes are_no mmp_yes mmp_no spearman spearman_lo spearman_hi change change_lo change_hi draws",
            ),
            group,
        )
        group = "Markers"
        add(
            "Marker expression",
            "Programme-level active and inactive responses by exposure",
            "Supplementary Fig. S16. Difference is the mean active minus inactive log₂ change. Magnitude is the mean absolute response outside the 21 marker genes. Example identifies selected marker–assay combinations.",
            read("marker_contrast").rename(columns={"diff": "difference"}),
            group,
        )
        add(
            "Marker additions",
            "Changes in AUROC after adding a marker score to structure",
            "Test chemicals had eligible series in both settings. A magnitude reference includes the structural classifier and global response. Each gain subtracts its accompanying reference AUROC.",
            read("marker_added"),
            group,
        )
        add(
            "Marker transfer",
            "Projection onto compounds outside the shared population",
            "Note 15. Single denotes additional compounds in the same study. New group excludes structural groups found anywhere in the shared set. Base distinguishes the selected QSAR from the five-family ensemble. Gains subtract the listed reference.",
            pd.concat(
                [
                    read(k).assign(base=b)
                    for k, b in [("marker_transfer", "Q"), ("marker_ensemble", "QS")]
                ],
                ignore_index=True,
            ),
            group,
        )
        add(
            "Concentrations",
            "Gain from individual marker programmes at different concentrations",
            "Fig. S16b. The comparison uses only the two lower levels, the highest level or all three levels. Vs all subtracts the gain obtained using all three levels.",
            read("marker_doses"),
            group,
        )
        add(
            "AhR targets",
            "Reconstruction and ablation of the four AhR targets",
            "Supplementary Fig. S17. Set is the measured four-gene mean. Omit denotes removal of a gene. Imputed models predict the panel on the training side. Vs set contrasts each AUROC with measurement of all four targets plus QSAR.",
            read("ahr_controls"),
            group,
        )
        add(
            "AhR dose pairs",
            "Within-chemical expression changes across concentrations",
            "Fig. S24a. Only complete triplicates are eligible. High above low counts chemicals with a greater mean log₂ response at the highest level. Change is the average within-compound high minus low response.",
            read("ahr_dose_pairs").rename(columns={"delta": "expression_change"}),
            group,
        )
        add(
            "AhR plate pairs",
            "Active–inactive pairs sharing the same three plates",
            "Supplementary Fig. S24e. For programme, the estimate is the mean difference in the four-gene log₂ response. For the classifiers it is the fraction of pairs correctly ordered with half credit for ties. Gain is the change from Q or QS.",
            read("ahr_within_plates"),
            group,
        )
        group = "Screening"
        add(
            "Screening yield",
            "Selection at a tenth of the separate screening population",
            "Supplementary Fig. S15. An unchanged test budget can still exchange chemicals. Added and lost count positives. Net is added minus lost. Change is in percentage points of recall. These compounds are outside both profiling studies.",
            read("shortlists").rename(
                columns={
                    "change_pp": "recall_pp",
                    "change_pp_lo": "recall_pp_lo",
                    "change_pp_hi": "recall_pp_hi",
                }
            ),
            group,
        )
        add(
            "Reassessment",
            "Using RNA to reassess selected candidates before testing",
            "Supplementary Table S7. Original two-model rule. Twelve assay–setting comparisons have equal weight. The denominator is 100 confirmatory tests. Change is relative to the structural score. Vs predicted compares the same rule using predicted RNA.",
            read("triage_macro"),
            group,
        )
        add(
            "Yield by assay",
            "Test counts, candidates and recovered actives under every policy",
            "Note 11. Precision is actives per 100 tests. Each strategy determines the number of candidate profiles used at test time. Net counts additional actives relative to this row’s reference. Pooled and within-fold selection use the same total budget.",
            cut(
                read("triage_cases"),
                "context endpoint split selection reference strategy arm n positives tested candidates original_hits hits net precision_pct change_pp change_pp_lo change_pp_hi vs_predicted_pp vs_predicted_pp_lo vs_predicted_pp_hi draws",
            ),
            group,
        )
        add(
            "Changes in the list",
            "Which positive compounds enter and leave the selected set?",
            "Supplementary Note 16. Original two-model rule. Within-fold decisions for the original assignment. N changed counts replacements. Added active and lost active refer to the two sides of that exchange. Change is net positives per 100 tests.",
            read("triage_exchanges"),
            group,
        )
        add(
            "Allocation",
            "Which candidates should receive the same number of profiles?",
            "Supplementary Note 11. Numbers are actives per 100 tests. Near targets the cutoff. Random averages all matched samples on each side of it. Placement is near minus random. Both gains are relative to the five-family ensemble.",
            read("allocation_macro"),
            group,
        )
        add(
            "Allocation by assay",
            "Matched measurement budgets for individual assays and settings",
            "Supplementary Note 11. The final three columns report numbers of hits, including the expectation under stratified random selection. Other effect estimates refer to 100 confirmatory tests.",
            read("allocation_by_assay"),
            group,
        )
        add(
            "Exposure choice",
            "Does choosing a setting in training improve yield?",
            "Supplementary Note 11 and Table S8. Shared compounds only. Six assays have equal weight. Each pp column gives extra actives per 100 tests over the five-family ensemble, except Choice, which compares the selected setting with a random one.",
            read("setting_macro"),
            group,
        )
        add(
            "Setting by assay",
            "Fixed and training-selected settings for each assay",
            "Table S8. H folds counts how often HepaRG was selected. Initial and selected hits are raw counts. The rates and changes in the remaining columns refer to 100 confirmatory tests. Whole was evaluated on the main partition only.",
            read("setting_cases"),
            group,
        )
        add(
            "Setting by fold",
            "Training decisions and counts of recovered actives",
            "Table S8. H inner and F inner are training AUROCs for HepaRG and MCF-7 RNA. The chosen pipeline has the higher AUROC. The last five columns count test actives recovered with each ranking rule.",
            read("setting_folds").replace({"chosen": {"MCF7": "MCF-7"}}),
            group,
        )

    def collect(self):
        self.primary()
        self.rna()
        self.changes()
        self.screen()
        self.training()
        if self.final:
            self.follow_up()
            from revised_results import register
            register(self,W,X)
            from new_results import register as recent
            recent(self)
        return self.tables


if __name__ == "__main__":
    tabs = Results("--final" in sys.argv).collect()
    print([(k, len(x["data"])) for k, x in tabs.items()])
