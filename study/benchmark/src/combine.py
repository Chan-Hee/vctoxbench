"""Combine separately trained predictions and stack logistic scores.
The location of each calibration probability is fixed by its exclusion block.
No assessment outcome is exposed to this program.
"""

from readout import *
import collections

qfams = ["LR", "KNN", "SVM", "RF", "DMP"]
approved = [
    "HepaRG",
    "MCF7",
    "both",
    "screening",
    "omitHepaRG",
    "omitMCF7",
    "omitboth",
    "ncatsHepaRG",
    "ncatsMCF7",
    "lowMCF7",
    "exact",
    "xpHepaRG",
    "xpMCF7",
    "graphscreening",
    "tsg",
    "cleanHepaRG",
    "cleanMCF7",
    "repHepaRG",
    "repMCF7",
]


def sources(c, stage, e=None):
    parts = ["chemical", "core"]
    # Offline replays need only the relevant subset of the original comparisons.
    if stage == "residual" and c in cells:
        parts += ["R" + m + suffix for m in fixed for suffix in ("", "Perm")]
    if stage == "objectives" and c in cells:
        for h in contexts(c):
            for tag in ["RNA", "Label", "Joint", "Labelhead", "Jointhead"]:
                parts += [
                    h + tag.replace("head", "") + m + ("head" if tag.endswith("head") else "")
                    for m in fixed
                ]
    if (stage == "all" and c in ["omitHepaRG", "omitMCF7"]) or (
        stage == "replicate" and c in repeatsets and not c.endswith("both")
    ):
        parts += ["repDIC", "km_repeat", "whole_repeat", "impute_repeat"]
    if stage in ["expanded", "all", "general", "fixed", "panels", "proof"]:
        if c in cells + ["screening", "both"]:
            parts += ["encoders"]
        if c in cells:
            parts += ["diagnostic"]
    if stage in ["fixed", "panels", "proof"] and c in cells:
        parts += ["RPR", "RLDM", "controls", "sim", "mc", "dose", "whole", contexts(c) + "DirectFP"]
    if stage == "panels" and c in cells:
        parts += ["panels"]
    if stage == "proof" and c in cells:
        parts += [
            "RDIC",
            "CG",
            "kernels",
            "more_levels",
            "RPRPerm",
            "extra",
            "RLDMPerm",
            "gcn",
            "units",
        ]
    if stage in ["all", "general"]:
        if c in cells:
            parts += ["Prior"] + ["Offset" + m for m in trained]
            parts += list(trained) + [
                "panels",
                "flex",
                "more_levels",
                "kernels",
                "units",
                "gcn",
                "cmix",
                "breadth",
                "recenter",
                "wide",
            ]
            parts += [
                "extra",
                "controls",
                "sim",
                "mc",
                "dose",
                "whole",
                "RPRPerm",
                "RLDMPerm",
                "RDICPerm",
            ]
            for h in contexts(c):
                for tag in ["RNA", "Label", "Joint", "Labelhead", "Jointhead"]:
                    parts += [
                        h
                        + tag.replace("head", "")
                        + model
                        + ("head" if tag.endswith("head") else "")
                        for model in fixed
                    ]
                parts += [h + "DirectFP"] + [h + "Head" + key for key in fixed]
        if c == "both":
            parts += ["nested_shared"]
            for h in contexts(c):
                parts.extend(h + "RNA" + v for v in ["PR", "LDM"])
        if c == "screening":
            parts += ["screenRNA"] + ([] if e == "Ames" else ["screenDIC", "screenGcn"])
        if c == "graphscreening":
            parts += ["screenDIC", "screenGcn"]
        if fixed_support(c) in ["exact", "tsg"]:
            parts += ["mdcp"]
    if c.startswith("xp") and stage == "all":
        parts += ["xp_input"]
    return parts


class Stacker:
    def __init__(self, spl, parts):
        self.s = spl
        self.pred = {}
        self.auc = {}
        self.choices = {}
        self.coef = {}
        self.training_n = len(spl.tr)
        self.order = np.r_[spl.tr, spl.test]
        self.source = spl.fold[self.order]
        assert (self.source[: self.training_n] > 0).all() and (
            self.source[self.training_n :] == 0
        ).all()
        for branch in parts:
            with np.load(outpath(spl, branch)) as z:
                assert np.array_equal(z["index"], self.order)
                for name, p, u in zip(z["columns"].astype(str), z["raw"].T, z["utility"].T):
                    assert (
                        name not in self.pred
                        and np.isfinite(p).all()
                        and p.min() >= 0
                        and p.max() <= 1
                    )
                    self.pred[name] = p.copy()
                    self.auc[name] = u.copy()
        self.columns = list(self.pred)
        self.utility = dict(self.auc)
        self.scores = {}
        self.ensemble = {"QS": qfams, "QB": qfams + structs}
        for h in contexts(spl.cohort):
            self.ensemble[h + "Seven"] = [
                h + m for m in ["RPR", "RLDM", "RDIC", "CPA", "ExPO", "LPM", "CG"]
            ]
            self.ensemble[h + "AllRNA"] = self.ensemble[h + "Seven"] + [h + "DCE"]
            self.ensemble[h + "AllDev"] = [
                h + "Offset" + x[1:] for x in self.ensemble[h + "AllRNA"]
            ]

    def select(self, name, cols, via=None):
        cols = list(cols)
        if not all(c in self.pred for c in cols):
            return
        values = np.stack([self.auc[c] for c in cols], axis=1)
        if via is None:
            assert values.min() >= 0
            winner = np.argmax(values, axis=1)
        else:
            winner = self.choices[via]["idx"]
        selected = np.array(cols)[winner]
        self.choices[name] = dict(idx=winner, columns=cols, selected=selected.tolist())
        self.auc[name] = values[np.arange(5), winner]
        self.pred[name] = np.choose(winner[self.source], [self.pred[n] for n in cols])

    def choose(self):
        self.select("Q", qnames + ["DMP"])
        for ix, tag in enumerate(qfams[:4]):
            self.select(tag, qnames[ix * 3 : ix * 3 + 3])
        for h in contexts(self.s.cohort):
            fr = [h + "PR", h + "LDM"]
            self.select(h + "V", fr)
            self.select(h + "FlexV", [h + "FlexPR", h + "FlexLDM"])
            self.select(h + "FlexV3", [h + "FlexPR", h + "FlexLDM", h + "FlexDIC"])
            self.select(h + "V3", fr + [h + "DIC"])
            for typ in [
                "Center",
                "Raw",
                "RawConcat",
                "Tune",
                "Grid",
                "Eight",
                "RNA",
                "Label",
                "Joint",
                "R",
                "Low",
                "Mid",
                "High",
                "Concat",
            ]:
                self.select(h + typ + "V", [h + typ + "PR", h + typ + "LDM"], via=h + "V")
            for typ in ["4", "r", "b", "16", "64", "128", "c8", "c64"]:
                self.select(h + "V" + typ, [h + "PR" + typ, h + "LDM" + typ], via=h + "V")
            self.select("2" + h + "V", ["2" + h + "PR", "2" + h + "LDM"])
        if contexts(self.s.cohort) == "HF":
            for x in [
                "V",
                "M",
                "PR",
                "LDM",
                "DIC",
                "Whole",
                "Magnitude",
                "HighM",
                "ConcatM",
                "Log",
            ]:
                self.select("One" + x, ["H" + x, "F" + x])
            self.select("OneRNAV", ["HRNAV", "FRNAV"], via="OneV")

    def add(self, *cols):
        label = "+".join(cols)
        if label in self.scores:
            return
        inputs = sum([self.ensemble.get(c, [c]) for c in cols], [])
        if any(c not in self.pred for c in inputs):
            return
        assert len(set(inputs)) == len(inputs)
        x = np.column_stack([self.pred[c] for c in inputs])
        n = self.training_n
        y = self.s.y[self.s.tr]
        assert (y >= 0).all() and np.isfinite(x).all()
        self.scores[label], coef = logit(x[:n], y, x[n:], True)
        self.coef[label] = dict(zip(inputs, coef))

    def process(self):
        self.choose()
        for c in ["Q", "QS", "QB"] + qfams:
            self.add(c)
        for tag in self.pred.keys():
            if tag in qnames + qfams + ["Q"]:
                continue
            self.add(tag)
            if not any(prefix in tag for prefix in ("Half", "Mix", "Bal")):
                self.add("Q", tag)
        for h in contexts(self.s.cohort):
            for tag in [
                "V",
                "V3",
                "M",
                "CenterM",
                "CenterV",
                "CenterDIC",
                "FlexV",
                "FlexV3",
                "FlexM",
                "RV",
                "RNAV",
                "LabelV",
                "JointV",
                "CG",
                "LoRA",
                "CPA",
                "LPM",
                "sLPM",
                "ExPO",
                "PR",
                "LDM",
                "DIC",
                "RPR",
                "RLDM",
                "RDIC",
                "Ridge",
                "kNN",
                "Gcn",
                "ICLatent",
                "TunePR",
                "TuneLDM",
                "TuneDIC",
                "TuneV",
                "DCE",
                "sL",
                "EightV",
                "EightM",
            ]:
                self.add("QS", h + tag)
                self.add("QB", h + tag)
            for qs in ["QS", "QB"]:
                self.add(qs, h + "DirectFP")
                for model in fixed:
                    for ty in [
                        "Head" + model,
                        "Joint" + model + "head",
                        "Label" + model + "head",
                        "Joint" + model,
                        "Label" + model,
                        "RNA" + model,
                    ]:
                        self.add(qs, h + ty)
            if fixed_support(self.s.cohort) in ["exact", "tsg"]:
                for m in ["WAVE", "PN", "TSG", "MDCP", "MDCPdemo"]:
                    self.add("QS", h + m)
            if self.s.cohort.startswith("xp"):
                self.add("QS", h + "XP")
                for inp in ["Unimol", "HG", "BothXP", "DrugXP"]:
                    self.add("QS", h + inp)
                    for q in ["Q", "QS"]:
                        self.add(q, h + inp, h + "XP")
            for v in ["AllRNA", "AllDev"]:
                self.add(h + v)
                for q in ["Q", "QS", "QB"]:
                    self.add(q, h + v)
            self.add(h + "Seven")
            for q in ["Q", "QS", "QB"]:
                self.add(q, h + "Seven")
                self.add(q, h + "Whole")
                for m in ["WideNN", "WideRR", "Imputed", "Size18_01"]:
                    self.add(q, h + m)
                for m in ["Whole", "Imputed", "Size18_01"]:
                    self.add(q, h + "M", h + m)
                self.add(q, h + "Log")
                self.add(q, h + "Magnitude")
                self.add(q, h + "Magnitude", h + "M")
            # A matched-stack comparison changes only the SVM slot.
            for family in ["Mix", "Bal"]:
                for kind in ["V", "V3", "M", "Ctrl", "Ctrl3", "Gcn", "DIC"]:
                    raw = h + family + kind
                    if raw in self.pred:
                        arm = h + "Swap" + family + kind
                        self.ensemble[arm] = [v if v != "SVM" else raw for v in qfams]
                        self.add(arm)
            for lhs in qfams:
                self.add(lhs, h + "V")
            for first in ["V", "RV", "RNAV"]:
                self.add("Q", h + "M", h + first)
            self.add("Q", h + "PR", h + "LDM")
            self.add("Q", h + "PR", h + "LDM", h + "DIC")
            for c, v in [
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
                self.add("Q", c, h + v)
            for c, v in [
                ("Sim", "M"),
                ("Sim1", "M"),
                ("Sim", "Magnitude"),
                ("Dose", "M"),
                ("Dose", "V"),
                ("Magnitude", "M"),
                ("Magnitude", "V"),
                ("Magnitude", "RV"),
            ]:
                self.add("Q", h + c, h + v)
            for readout in ["M", "Whole", "ConcatM"]:
                self.add("Q", h + "Sim", h + "Magnitude", h + readout)
            self.add("QB", h + "Dose")
            self.add("QB", h + "Dose", h + "V")
            self.add("QB", h + "Dose", h + "M")
        if contexts(self.s.cohort) == "HF":
            for q in ["QS", "QB"]:
                for tag in ["OneV", "OneM", "OneRNAV", "OneWhole"]:
                    self.add(q, tag)
            for kind in [
                "V",
                "M",
                "PR",
                "LDM",
                "RV",
                "RNAV",
                "Whole",
                "Magnitude",
                "HighM",
                "ConcatM",
                "Log",
            ]:
                self.add("H" + kind, "F" + kind)
                self.add("Q", "H" + kind, "F" + kind)
            self.add("Q", "HM", "FM", "HV", "FV")
        assert "Q" in self.scores

    def finish(self, folder):
        path = Path(folder) / (self.s.key + ".npz")
        base = dict(
            n=self.training_n,
            context=self.s.cohort,
            endpoint=self.s.ep,
            outer=self.s.i,
            selection=self.choices,
            weights=self.coef,
            inner_auc={k: z for k, z in self.auc.items() if z.min() >= 0},
        )
        save_json(path.with_suffix(".json"), base)
        cols = list(self.scores)
        save_npz(
            path,
            columns=cols,
            index=self.s.test,
            pred=np.column_stack([self.scores[c] for c in cols]),
        )


def run_stack(job):
    t, stage, folder, available = job
    spl = Split(*t)
    parts = sources(t[0], stage, t[1])
    missing = [p for p in parts if not outpath(spl, p).exists()]
    if missing and not available:
        raise FileNotFoundError(f"{spl.key} sources {missing}")
    if "core" in missing or "chemical" in missing:
        return "skipped " + spl.key
    q = Stacker(spl, [p for p in parts if p not in missing])
    q.process()
    q.finish(folder)
    return (spl.key, len(q.scores), missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="core")
    parser.add_argument("--folder", default="core")
    parser.add_argument("--cohorts", nargs="+", default=approved)
    parser.add_argument("-j", type=int, default=4)
    parser.add_argument("--available", action="store_true")
    a = parser.parse_args()
    todo = [(t, a.stage, W / "scores" / a.folder, a.available) for t in tasklist(a.cohorts)]
    print(a, len(todo), flush=True)
    tic = time.time()
    with mp.get_context("fork").Pool(a.j, maxtasksperchild=20) as pool:
        for k, v in enumerate(pool.imap_unordered(run_stack, todo, chunksize=1)):
            print(k + 1, len(todo), round(time.time() - tic, 2), v, flush=True)
