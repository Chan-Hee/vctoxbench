"""Within-population paired estimates. Reference is explicitly named and never reconstructed from rounded AUROCs."""

from estimate import *
from combine import approved, contexts, tasklist
from collections import defaultdict
import warnings


def compare_keys(pop, e, available):
    """Select meaningful comparisons without consulting outcomes."""
    use = set(available)
    output = []

    def add(tag, a, b):
        if a in use and b in use:
            assert a != b
            output.append((tag, a, b))

    for h in contexts(pop):
        q = "Q+" + h
        if pop.startswith("xp"):
            for ref in ["Q", "QS"]:
                for tag in ["Unimol", "HG", "BothXP", "DrugXP"]:
                    base = ref + "+" + h + tag
                    xp = ref + "+" + h + "XP"
                    add("xp_drug", base, ref)
                    add("xp_over_reference", xp, ref)
                    add("xp_vs_input", xp, base)
                    add("xp_after_input", base + "+" + h + "XP", base)
        if fixed_support(pop) in ["exact", "tsg"] or pop.startswith("xp"):
            for m in ["M", "V", "PR", "LDM", "DIC", "PN", "WAVE", "TSG", "XP", "MDCP", "MDCPdemo"]:
                add("restricted_fusion", "QS+" + h + m, "QS")
                add("restricted_vs_stack", "Q+" + h + m, "QS")
        add("predicted_vs_measured", q + "V", q + "M")
        add("predicted_vs_measured_alone", h + "V", h + "M")
        add("residual_beyond_measured", q + "M+" + h + "V", q + "M")
        for m in ["M", "V", "V3", "PR", "LDM", "DIC"]:
            add("readout", q + "Flex" + m, q + m)
        for m in ["V", "V3", "PR", "LDM", "DIC", "M"]:
            for mix in ["Mix", "Half"]:
                add("kernel_fusion", h + mix + m, "SVM")
            for method in ["Raw", "RawConcat"]:
                add("native_units", q + method + m, q + m)
        for m in ["M", "V", "PR", "LDM", "DIC"]:
            add("center_profile", q + "Center" + m, q + m)
        for typ in ["Mix", "Bal"]:
            for prepend, base in [(h, "SVM"), (h + "Swap", "QS")]:
                name = prepend + typ
                for t in ["Ctrl", "Ctrl3", "Gcn", "DIC", "M", "V", "V3"]:
                    if base == "SVM" and typ == "Mix" and t in ["M", "V", "V3", "DIC"]:
                        continue
                    add("kernel_equal_budget", name + t, base)
                for t, c in [("V", "Ctrl"), ("V3", "Ctrl3"), ("DIC", "Gcn")]:
                    add("kernel_chemical_control", name + t, name + c)
        for prefix in ["Q+", "QS+", "QB+", ""]:
            add("gene_representation", prefix + h + "sL", prefix + h + "DCE")
            add("dose_encoding", prefix + h + "MDCPdemo", prefix + h + "MDCP")
        add("expanded_frozen_selection", q + "V3", q + "V")
        for ac in ["R", "RNA", "Joint", "Label", "Tune"]:
            add("adapted_selected", q + ac + "V", q + "V")
            add("adapted_selected_alone", h + ac + "V", h + "V")
            add("adapted_beyond_measured", q + "M+" + h + ac + "V", q + "M")
        for m in ["PR", "LDM", "DIC"]:
            for ac in ["R", "RNA", "Joint", "Label", "Tune"]:
                add("adaptation", q + ac + m, q + m)
                add("adaptation_alone", h + ac + m, h + m)
                add("native_head", q + ac + m + "head", q + ac + m)
            for ref in ["Q+", "QS+", "QB+"]:
                k = ref + h
                add("head_optimization", k + "Head" + m, k + m)
                for ty in ["Joint", "Label"]:
                    for w in [m, "DirectFP", "Head" + m, ty + m]:
                        add("trained_head", k + ty + m + "head", k + w)
            for ac in ["Joint", "Label"]:
                add("objective", q + ac + m, q + "RNA" + m)
            add("decoder_vs_correction", q + "Tune" + m, q + "R" + m)
            add("uniform_grid", q + "Grid" + m, q + m)
            add("eight_levels", q + "Eight" + m, q + m)
            add("RNA_permutation", q + "R" + m, q + "R" + m + "Perm")
            add("RNA_population", q + "R" + m, q + "RNA" + m)
            add("both_vs_label", q + "Joint" + m, q + "Label" + m)
        for a in ["Q+", "QS+", "QB+", ""]:
            add("LoRA", a + h + "LoRA", a + h + "CG")
        for b in ["LR", "KNN", "SVM", "RF", "DMP", "QS", "QB"]:
            for v in [
                "V",
                "M",
                "V3",
                "FlexV",
                "FlexV3",
                "FlexM",
                "RV",
                "Seven",
                "RNAV",
                "JointV",
                "LabelV",
                "Whole",
                "Log",
                "Magnitude",
                "CG",
                "LoRA",
                "PR",
                "LDM",
                "DIC",
                "CPA",
                "ExPO",
                "LPM",
                "RPR",
                "RLDM",
                "RDIC",
                "Ridge",
                "kNN",
                "DCE",
                "sL",
            ]:
                add("alternative_Q", b + "+" + h + v, b)
        for s in ["Dose", "Magnitude", "Sim", "Sim1"]:
            for m in ["V", "M", "RV"]:
                add("beyond_scalar", q + s + "+" + h + m, q + s)
            for m in ["M", "V"]:
                add("beyond_scalar_stack", "QB+" + h + s + "+" + h + m, "QB+" + h + s)
        for readout in ["M", "Whole", "ConcatM"]:
            add(
                "beyond_magnitude_similarity",
                q + "Sim+" + h + "Magnitude+" + h + readout,
                q + "Sim+" + h + "Magnitude",
            )
        for ref in ["Q", "QS", "QB"]:
            v = ref + "+" + h
            for t in ["AllRNA", "AllDev"]:
                add("all_responses", v + t, ref)
            add("all_responses", v + "AllDev", v + "AllRNA")
            add("all_responses", v + "AllRNA", v + "Seven")
        for ref in ["Q", "QS", "QB"]:
            v = ref + "+" + h
            for m, d in [
                ("WideNN", "kNN"),
                ("WideRR", "Ridge"),
                ("Imputed", "M"),
                ("Size18_01", "M"),
            ]:
                add("wide_response", v + m, ref)
                add("wide_response", v + m, v + d)
                add("wide_response", v + "Whole", v + m)
            for m in ["Whole", "Imputed", "Size18_01"]:
                add("wide_response", v + "M+" + h + m, v + "M")
        from readout import trained

        for name in trained:
            add("response_offset", q + "Offset" + name, q + name)
        for m in [
            "HighM",
            "LowM",
            "MidM",
            "Log",
            "Whole",
            "ScaleWhole",
            "GeneShuffle",
            "ConcatM",
            "Magnitude",
        ]:
            add("measured_features", q + m, q + "M")
        for m in ["HighV", "LowV", "MidV", "ConcatV"]:
            add("predicted_features", q + m, q + "V")
        for m in ["r", "b", "4", "16", "64", "128", "c8", "c64"]:
            for v in ["V", "PR", "LDM"]:
                add("response_sensitivity", q + v + m, q + v)
        for m in ["V", "M", "PR", "LDM"]:
            add("two_dose_on_same_rows", "Q+2" + h + m, q + m)
        add("eight_levels", q + "EightM", q + "M")
        add("eight_levels", q + "EightV", q + "V")
        add("uniform_grid", q + "GridV", q + "V")
        add("native_basal", q + "DICn", q + "DIC")
        for enc, g in [
            ("FFP", "PR"),
            ("MoL", "LDM"),
            ("CB", "ExPO"),
            ("KPGT", "TSG"),
            (h + "Gcn", "DIC"),
            (h + "ICLatent", "DIC"),
            ("FP", "CPA"),
            ("FP1", "LPM"),
            ("FP1", "sLPM"),
            (h + "CGMol", "CG"),
            (h + "CGMol", "LoRA"),
        ]:
            add("same_encoder", q + g, "Q+" + enc)
            add("same_encoder_extra", "Q+" + enc + "+" + h + g, "Q+" + enc)
            add("same_encoder_adapted", q + "R" + g, "Q+" + enc)
        for m in ["RPR", "RLDM", "RDIC", "CPA", "CG", "ExPO", "LPM", "LoRA", "Seven"]:
            for v in ["Ridge", "kNN", "DirectFP", "M"]:
                add("response_baseline", q + m, q + v)
        for m in ["M", "V", "PR", "LDM", "DIC", "RV", "Seven"]:
            add("structure_stack_as_control", q + m, "QS")
    if contexts(pop) == "HF":
        for term in ["OneV", "OneM", "OneRNAV", "OneWhole"]:
            add("ensemble_vs_combined", "QS", "Q+" + term)
            for q in ["QS", "QB"]:
                add("setting_selection", q + "+" + term, q)
        for m in [
            "M",
            "V",
            "PR",
            "LDM",
            "RNAV",
            "RNAPR",
            "RNALDM",
            "DIC",
            "RV",
            "V3",
            "Whole",
            "Magnitude",
            "HighM",
            "ConcatM",
            "Log",
        ]:
            for prefix in ["Q+", ""]:
                add("context", prefix + "H" + m, prefix + "F" + m)
                add("complement", prefix + "H" + m + "+F" + m, prefix + "One" + m)
                for h in "HF":
                    add("combined_vs_fixed", prefix + "H" + m + "+F" + m, prefix + h + m)
        add("both_beyond_measured", "Q+HM+FM+HV+FV", "Q+HM+FM")
    return list(dict.fromkeys(output))


def extract(pop, e, stage="all"):
    path = ST / stage
    perf = pd.read_table(path / "perf" / f"{pop}_{e}.tsv").set_index("arm")
    with np.load(path / "bootstrap" / f"{pop}_{e}.npz") as z:
        boot = pd.DataFrame(z["boot"], columns=z["arm"])
    assert np.array_equal(boot.columns, perf.index)
    meta = perf.iloc[0]
    diffs = []
    for label, c, b in compare_keys(pop, e, perf.index):
        delta = boot[c] - boot[b]
        lo, hi = interval(delta)
        r = {
            k: perf.at[c, k] - perf.at[b, k]
            for k in ["auc", "ap", "brier", "macro_auc", "pair_auc", "logloss"]
        }
        diffs.append(
            dict(
                cohort=pop,
                endpoint=e,
                analysis=label,
                arm=c,
                reference=b,
                n=meta.n,
                positive=meta.positive,
                groups=meta.n_groups,
                arm_auc=perf.at[c, "auc"],
                reference_auc=perf.at[b, "auc"],
                **r,
                lo=lo,
                hi=hi,
                valid=len(delta),
            )
        )
    return perf.reset_index(), pd.DataFrame(diffs)


def episode(pop, e, stage="all"):
    out = []
    data, cols = read(pop, e, stage)
    for o, d in data.groupby("outer_fold"):
        path = W / "scores" / stage / (f"{pop}_{e}_{o}.json")
        ref = json.loads(path.read_text())
        for k, v in ref["selection"].items():
            if k not in ["Q", "LR", "KNN", "SVM", "RF", "HV", "FV", "HV3", "FV3", "OneM", "OneV"]:
                continue
            for r, m in enumerate(v["selected"]):
                out.append(
                    dict(
                        cohort=pop,
                        endpoint=e,
                        outer=o,
                        excluded=r,
                        rule=k,
                        choice=m,
                        training_n=ref["n"],
                        test_n=len(d),
                        test_positives=d.y.sum(),
                        inner_auc=ref["inner_auc"][k][r],
                    )
                )
    return pd.DataFrame(out)


def calibration(arg):
    c, e, stage = arg
    x, allcols = read(c, e, stage)
    cols = ["Q", "QS", "QB", "Q+OneV", "Q+HV+FV", "Q+HM+FM"]
    for h in contexts(c):
        for s in ["Q+", ""]:
            cols.extend(
                s + h + t
                for t in [
                    "M",
                    "V",
                    "V3",
                    "RV",
                    "Seven",
                    "RNAV",
                    "LoRA",
                    "DIC",
                    "CG",
                    "CPA",
                    "ExPO",
                    "LPM",
                    "RPR",
                    "RLDM",
                    "RDIC",
                ]
            )
    records = []
    bins = []
    from sklearn.linear_model import LogisticRegression

    for k in list(dict.fromkeys(cols)):
        if k not in allcols:
            continue
        y = x.y.values
        p = x[k].values
        brier = np.mean((p - y) ** 2)
        pred = np.clip(p, 1.0e-6, 1.0 - 1.0e-6)
        logit = np.log(pred / (1 - pred)).reshape(-1, 1)
        common = dict(cohort=c, endpoint=e, arm=k)
        n = len(y)
        n1 = int(y.sum())
        pars = [np.nan, np.nan]
        if min(n1, n - n1) >= 10 and np.std(logit) > 1.0e-7:
            model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000, tol=1e-9)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Setting penalty=None will ignore.*")
                fit = model.fit(logit, y)
            pars = [fit.intercept_[0], fit.coef_[0, 0]]
        sets = np.minimum((p * 10).astype(int), 9)
        ece = 0.0
        for j in range(10):
            b = sets == j
            if not b.any():
                continue
            vv = y[b].mean()
            mu = p[b].mean()
            bins.append(
                dict(
                    **common,
                    bin=j + 1,
                    n=b.sum(),
                    positive=y[b].sum(),
                    observed=vv,
                    mean_predicted=mu,
                )
            )
            ece += abs(vv - mu) * b.mean()
        records.append(
            dict(
                **common,
                n=n,
                positive=n1,
                observed=y.mean(),
                mean_predicted=p.mean(),
                brier=brier,
                brier_skill=1 - brier / (y.mean() * (1 - y.mean())),
                calibration_intercept=pars[0],
                calibration_slope=pars[1],
                ece10=ece,
            )
        )
    return records, bins


def collect(stage, cs, cores):
    path = ST / stage
    sets = [(c, e, stage) for c, e, i in tasklist(cs) if i == 1]
    results = [extract(*t) for t in sets]
    a, b = [pd.concat(g, ignore_index=True) for g in zip(*results)]
    assert not a.duplicated(["cohort", "endpoint", "arm"]).any()
    assert not b.duplicated(["cohort", "endpoint", "analysis", "arm", "reference"]).any()
    a.to_csv(path / "performance.tsv", sep="\t", index=False)
    b.to_csv(path / "differences.tsv", sep="\t", index=False)
    choices = pd.concat([episode(*t) for t in sets], ignore_index=True)
    choices.to_csv(path / "selection.tsv", sep="\t", index=False)
    c = (
        choices.query("rule=='Q' and excluded==0")
        .groupby(["cohort", "choice"])
        .size()
        .unstack(fill_value=0)
    )
    print(c, flush=True)
    with mp.get_context("fork").Pool(cores) as p:
        tables = list(p.map(calibration, sets))
    for name, ds in zip(["calibration", "bins"], zip(*tables)):
        table = pd.DataFrame(sum(ds, []))
        table.to_csv(path / (name + ".tsv"), sep="\t", index=False)
    print("rows", len(a), len(b))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--stage", default="all")
    cli.add_argument("--cohorts", nargs="+", default=approved)
    cli.add_argument("-j", type=int, default=3)
    a = cli.parse_args()
    collect(a.stage, a.cohorts, a.j)
