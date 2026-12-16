"""Write and verify the numerical supplement (Online Resource 2).

The workbook never computes an estimate. Each cell is checked against the
corresponding entry read from the analysis tables after Excel serialisation.
"""

import argparse, os
from collections import OrderedDict
from pathlib import Path
import json
import re
import textwrap
from functools import lru_cache

import numpy as np
import pandas as pd
import xlsxwriter
import openpyxl
from xlsxwriter.utility import xl_col_to_name

from tabulate_results import P, W, ABBR, Results

META = json.loads((P / "metadata.json").read_text())
TITLE = (P / "main.md").read_text().splitlines()[0].removeprefix("# ")
SUBTITLE = "Numerical supplement"
AUTHORS = " and ".join(x["given"] + " " + x["family"] for x in META["authors"])
ADDRESS = META["affiliation"]
CONTACT = next(a["email"] for a in META["authors"] if a.get("corresponding"))

INK, GREY, LINK, WHITE = "#173346", "#455F70", "#145E82", "#FFFFFF"
GROUPS = OrderedDict(
    [
        ("Figures", ("#254C70", "#E8F1FA")),
        ("Main", ("#196A77", "#E4F4F3")),
        ("Questions", ("#235A72", "#E4F2F8")),
        ("Profiles", ("#3867A0", "#E8F1FB")),
        ("Training", ("#785590", "#F1EBF8")),
        ("Pathways", ("#285E80", "#E5F1F8")),
        ("Markers", ("#804967", "#F9ECF3")),
        ("Screening", ("#9A502F", "#FCF0E7")),
        ("Checks", ("#496E58", "#EAF4E9")),
    ]
)
CODES = dict(ABBR)
CODES.update(
    {
        "W": "Measured wide panel in AUROC columns. The corresponding arm is Whole.",
        "ScaleWhole": "Wide panel with the classifier penalty rescaled to account for panel size.",
        "SwapMixDIC": "QS with the SVM kernel combining fingerprints and the DeepICER response.",
        "SwapMixGcn": "QS with the SVM kernel combining fingerprints and the DeepICER graph pool.",
        "SwapBalDIC": "As for SwapMixDIC, after centring and scaling the second kernel.",
        "SwapBalGcn": "As for SwapMixGcn, after centring and scaling the second kernel.",
    }
)
CODES.update(
    {
        "Comp": "Activity scores from non-landmark genes.",
        "Comp1": "Non-landmark activity scores from one reference culture.",
        "M1": "Single-culture landmark reference.",
        "M1other": "One culture disjoint from the reference culture.",
        "M1shared": "The same single culture as the reference.",
        "M2": "Two landmark cultures excluding the reference culture.",
        "M2shared": "Two landmark cultures including the reference culture.",
        "PCA": "Principal components learned in training.",
        "Sig": "Pathway scores from the indicated source.",
        "Nested": "Repeat selection of a predictor on its pathway representation.",
        "ISR": "Integrated stress response marker genes.",
        "NRF2": "Antioxidant response marker genes.",
        "ExPO": "ExPO perturbation predictor.",
        "Offset": "Prefix denoting subtraction of the corresponding training mean.",
        "Qplus": "Selected QSAR with the four-gene AhR programme.",
        "QSplus": "Structural ensemble with the four-gene AhR programme.",
    }
)
GUIDE = [
    ("Tasks", "LDH", "Lactate dehydrogenase release in HepaRG cells at 48 h."),
    (
        "Tasks",
        "Ames",
        "Bacterial reverse mutation. Only the development partition entered this analysis.",
    ),
    ("Tasks", "ARE", "Antioxidant response element activation."),
    ("Tasks", "MMP", "Loss of mitochondrial membrane potential."),
    ("Tasks", "AhR", "Aryl hydrocarbon receptor activation."),
    ("Tasks", "ERα", "Oestrogen receptor α activation in the full-length assay."),
    (
        "Cohorts",
        "H and F",
        "H denotes HepaRG at 24 h. F denotes MCF-7 at 6 h. Each prefix applies to the next model only.",
    ),
    (
        "Cohorts",
        "Shared",
        "Parents with an unambiguous label for this assay and eligible profiles in both settings.",
    ),
    (
        "Cohorts",
        "Screening",
        "Labelled parents outside the two primary expression studies. Training can include profiled compounds.",
    ),
    (
        "Cohorts",
        "Graph eligible",
        "Common support for the DeepICER and graph comparisons in screening.",
    ),
    (
        "Cohorts",
        "Both settings",
        "Equal weighting of all 12 endpoint–setting pairs, with no requirement for a compound to occur in both studies.",
    ),
    (
        "Notation",
        "Arm",
        "A model or combination of models. Codes are case sensitive. See the Model codes sheet.",
    ),
    (
        "Notation",
        "+",
        "Scores combined by logistic regression on out-of-fold predictions. Each structural model in a stack contributes one score.",
    ),
    (
        "Notation",
        "*",
        "Use the setting of the current comparison. For example, Q+*M is Q+HM in HepaRG and Q+FM in MCF-7.",
    ),
    (
        "Notation",
        "One",
        "Select the exposure setting within the training data for each endpoint and outer fold.",
    ),
    (
        "Notation",
        "head",
        "Suffix for the trained classification layer. A leading Head refers to the layer fitted on frozen features.",
    ),
    (
        "Notation",
        "kNNn",
        "In structural selection, kNN followed by a number refers to that many neighbours. In an RNA arm, kNN transfers one profile.",
    ),
    (
        "Notation",
        "q, v, m, w",
        "On the AUROC sheet, lowercase letters refer to the corresponding model codes. A sequence such as qsv means QS + V.",
    ),
    (
        "Inference",
        "Reference",
        "A difference always subtracts the named reference. Gains use Q when a separate reference is absent.",
    ),
    (
        "Inference",
        "lo, hi",
        "Lower and upper bounds of the paired 95% scaffold bootstrap interval. Blank cells indicate unavailable or undefined quantities.",
    ),
    (
        "Inference",
        "p, adjusted",
        "Two-sided randomization probability before and after Holm adjustment. Only the 12 primary tests comprise this family.",
    ),
    (
        "Inference",
        "valid, draws",
        "Number of informative resamples or requested shared draws. Training and fitting are conditional on the indicated split.",
    ),
    (
        "Inference",
        "groups",
        "Number of linked scaffold groups. Union counts are distinct parents and groups over all tasks in the indicated subset.",
    ),
    (
        "Inference",
        "higher",
        "Number of tasks for which the first arm has strictly higher AUROC than the reference.",
    ),
    (
        "Performance",
        "auc, delta",
        "Pooled AUROC or its paired difference. Positive differences favour the first arm. The mean in Gene coverage is a difference.",
    ),
    (
        "Performance",
        "pair, macro",
        "AUROC calculated within folds, weighted by the count of positive–negative pairs or with equal weight per informative fold.",
    ),
    (
        "Performance",
        "ap",
        "Average precision. Values on this and other sheets are proportions unless a percentage sign is present.",
    ),
    (
        "Performance",
        "brier, logloss",
        "Mean squared probability error and logarithmic loss. Smaller values indicate better predictions.",
    ),
    (
        "Performance",
        "brier skill",
        "One minus the Brier score divided by the Brier score for a constant predictor at observed prevalence.",
    ),
    ("Performance", "sens, spec", "Sensitivity and specificity at predicted probability 0.5."),
    (
        "Performance",
        "ece10",
        "Frequency-weighted absolute calibration error across ten equal-width probability bins.",
    ),
    (
        "Performance",
        "capture, precision",
        "Fraction of all positives recovered and fraction of selected compounds that are positive at the specified screening budget.",
    ),
    (
        "Profiles",
        "rho",
        "Mean Spearman correlation across genes. The identification analyses compare the matching compound with alternatives.",
    ),
    (
        "Profiles",
        "id, foil",
        "Correct match ranked above an alternative with the predicted or measured profile as query, respectively. Ties receive half credit.",
    ),
    (
        "Profiles",
        "specific",
        "Difference in correlation between the matched chemical and alternatives. Unmatched is the average correlation with alternatives.",
    ),
    (
        "Profiles",
        "top50",
        "Directional agreement for the 50 largest absolute measured responses. Zero changes receive half credit.",
    ),
    (
        "Profiles",
        "id HF, id FH",
        "Identification from a HepaRG query in MCF-7 or from an MCF-7 query in HepaRG.",
    ),
    (
        "Profiles",
        "other compound",
        "On Plate controls, compare the same plate with another chemical. Other plate holds the compound fixed.",
    ),
    (
        "Profiles",
        "other plate ID",
        "Identification using the same and a different compound on the other plate. Both changed compares the true match to a different compound on a different plate.",
    ),
    (
        "Training",
        "outer, inner",
        "Scaffold fold numbers. In an exclusion code such as x12, the first and second inner blocks are withheld together.",
    ),
    (
        "Training",
        "patience",
        "Count of validation runs ending by the patience criterion. Hard caps count runs ending at a safety limit.",
    ),
    (
        "Training",
        "above 100, 300",
        "Count of all validation runs that continued past the indicated epoch, including alternative rates.",
    ),
    (
        "Training",
        "q1, med, q3",
        "Lower quartile, median and upper quartile across fits. Best refers to validation loss minima. Refit counts refer to the final training runs.",
    ),
    (
        "Training",
        "best at zero",
        "Selected-rate validation fits whose minimum was at the initial weights. The refit field counts zero-epoch refits.",
    ),
    (
        "Training",
        "max error",
        "Largest absolute difference between the minimum recorded validation loss and the loss after restoring that checkpoint.",
    ),
    (
        "Training",
        "loss connected",
        "Count of trainable parameters for which backward propagation reached the parameter tensor.",
    ),
    (
        "Training",
        "prefix error",
        "Largest deviation from the recorded validation-loss history up to the initial budget in the extension experiment.",
    ),
    (
        "Ranking",
        "Bands",
        "Within each outer fold we formed equal-count strata of Q or QS. Two chemicals must share a fold and stratum and differ in their assay calls to form a pair.",
    ),
    (
        "Ranking",
        "Reference and ref",
        "Reference alone denotes the structural score. V, M or Whole denote RNA alone. A ref prefix denotes addition of that score to the specified structural reference.",
    ),
    (
        "Ranking",
        "Pairs",
        "Ties contribute one half. The summary averages over assays and settings, so the total number of pairs is descriptive and does not weight the mean.",
    ),
    (
        "Ranking",
        "Vs predicted",
        "Probability of correct ordering minus that for predicted RNA on the same pairs. Values represent probability differences.",
    ),
    (
        "Pathways",
        "Reference",
        "Comp denotes scores computed using genes outside the 969 landmarks. Comp1 uses a single reference culture. M1 is a single landmark culture.",
    ),
    (
        "Pathways",
        "Input decile",
        "Chemicals are ranked within pathway, test fold, cell setting and reference culture rotation. A decile of 10 denotes the top tenth.",
    ),
    (
        "Pathways",
        "Score, gain",
        "Score is AUROC from the indicated representation. Gain subtracts Q for RNA alone or Q combinations, and QS for QS combinations.",
    ),
    (
        "Pathways",
        "Gene gain, vs genes",
        "Gene gain uses the full input before pathway projection. Vs genes subtracts that AUROC from the pathway classifier AUROC.",
    ),
    (
        "Pathways",
        "Difference",
        "For Sig, subtract the gene-level model. For PCA or Nested, subtract the pathway model with the same underlying source.",
    ),
    (
        "Pathways",
        "Molecular signatures",
        "Hallmark sets contribute equally weighted genes. PROGENy uses gene-specific weights. Footprint is the number of ranked PROGENy genes retained before mapping.",
    ),
    (
        "Pathways",
        "Standard and sim",
        "Divide the contrast by the standard deviation across chemicals. Sim bounds use the maximum absolute bootstrap departure across the indicated panel. Other intervals are pointwise.",
    ),
    (
        "Pathways",
        "Setting exchange",
        "Matched scores and reference use the same setting. Exchanged scores use the other setting as reference on the same compounds.",
    ),
    (
        "Markers",
        "Level",
        "Levels 4, 6 and 8 are near 1, 10 and 100 µM. The 8 minus 4 contrast compares the two extremes within the same bootstrap draw.",
    ),
    (
        "Markers",
        "Single, new group",
        "Single uses additional compounds in that study. New group removes any structural group represented among compounds with profiles in both settings.",
    ),
    (
        "Markers",
        "Magnitude",
        "Mean absolute log₂ change across 18,896 measured genes after omitting all 21 genes used to define the marker programmes.",
    ),
    (
        "Markers",
        "ISR and NRF2",
        "Integrated stress and antioxidant marker programmes. ER denotes oestrogen-responsive genes. These are summaries of expression.",
    ),
    (
        "Markers",
        "Control groups",
        "Joint stress contrasts remove dual positives in the exclusive comparison. The magnitude-adjusted regression uses a global response term in addition to assay indicators.",
    ),
    (
        "Screening",
        "Library",
        "Screening yield uses compounds absent from both studies. Reassessment and allocation use the separate population with measured RNA. The same parent may be eligible for several assays.",
    ),
    (
        "Screening",
        "Strategy",
        "For K tests, boundary retains the first floor(K/2) and ranks the next K using RNA. Double and fivefold reassess the top 2K or 5K. All uses every eligible score.",
    ),
    (
        "Screening",
        "Split",
        "Main denotes the original scaffold assignment. r1–r3 denote reallocations. fp also joins groups with identical fingerprints.",
    ),
    (
        "Screening",
        "Percentage points",
        "Recall pp is a difference per 100 positives. Change pp in reassessment is a difference per 100 tests. The underlying counts are reported separately.",
    ),
    (
        "Screening",
        "Placement",
        "Actives per 100 tests when measuring near the cutoff minus the expected value from random sampling. Both use the same number on each side of the cutoff.",
    ),
    (
        "Screening",
        "Exposure choice",
        "Shared profiles. Selected uses the full pipeline for the setting with higher training AUROC. Random averages the two fixed settings. Choice pp gives the selected minus random difference.",
    ),
    (
        "Screening",
        "Nested",
        "The setting is reselected within each calibration partition. The other choice rules keep the two calibrations separate. Reference on all three choice sheets is the five-family ensemble.",
    ),
    (
        "Screening",
        "Vs all",
        "Actives per 100 tests minus the yield after reassessing every eligible compound in the same fold with the same RNA source.",
    ),
]
GUIDE.extend([
    ('Comparisons','Paired','Structural training and calibration use chemicals with expression measurements for the setting.'),
    ('Comparisons','Expanded','Structural fitting uses all eligible training labels. Structural calibration uses paired chemicals.'),
    ('Comparisons','Full','Structure uses all eligible training labels for fitting and calibration. Measured RNA combinations use paired chemicals. See Predicted with labels for the additional training populations.'),
    ('Prediction','matched_V','Observed concentrations. Prediction classifier and combination fitted on paired data. In Label coverage, Targeted yield and Endpoint dependence the V combinations use these paired labels.'),
    ('Prediction','paired_V','Fixed nominal concentrations. Prediction classifier and combination fitted on paired data.'),
    ('Prediction','expanded_V','Fixed nominal concentrations. Prediction classifier uses all available labels and combination uses paired data.'),
    ('Prediction','full_V','Fixed nominal concentrations. Both prediction classifier and combination use all available labels. This supplementary comparison uses the original two-model selection.'),
    ('Prediction','full_OneV','As full_V with an additional choice between the exposure settings within training.'),
    ('Prediction','_all_ranks','In Predicted with labels this suffix denotes a ranking of all compounds with the combined score. Other rows use the structural cutoff rule.'),
    ('Prediction','paired_cal','Structural model fitted to all available labels and calibrated on paired data. For Predicted with labels, ranking identifies the structural reference for forming pairs and candidate lists.'),
    ('Comparisons','Additional assays','Eight additional Tox21 assays. The six absent from the pilot exclude p53 and HSE.'),
    ('Comparisons','Draws','Number of valid scaffold bootstrap draws for the named quantity. Limits in the Questions section give 95% intervals with predictions fixed.'),
    ('Pairs','adjacent0','Pairs (1, 2), (3, 4) and so on in descending structural rank within each outer test fold. Only opposite labels enter concordance.'),
    ('Pairs','adjacent1','Ranking starts at (2, 3). Both adjacent rules use each compound at most once within a task.'),
    ('Pairs','gap001','All opposite-label pairs with structural score gap ≤0.01 within an outer test fold.'),
    ('Pairs','decile','All opposite-label pairs in the same structural score decile and outer test fold.'),
    ('Pairs','Difference','Concordance for the arm minus the comparator. A tie receives half credit. Task proportions have equal weight in the mean.'),
    ('Screening','First grid match','Smallest tested ratio of marginal profiling cost to one functional test at which extra tests reach or exceed the average gain from profiling.'),
])
CODES.update({
    'QS_all':'Structural ensemble with all eligible labels for both fitting and calibration.',
    'Q_all':'Selected QSAR with all eligible labels for both fitting and calibration.',
    'Sim':'Four similarities to mean training responses at individual levels and across levels.',
    'ConcatM':'Measured landmark profiles concatenated across three concentrations.',
    'NoHigh':'Average measured landmark vector at the two lower selected levels.',
    'Design':'Experiment metadata used as a control without expression values.',
    'named':'LDH uses response magnitude. Ames, ARE, MMP, AhR and ERα use the p53, NRF2, ISR, AhR and ER programmes, respectively.',
    'other_magnitude':'Mean absolute response outside the marker genes.',
})
NUMERIC = "0.0000;-0.0000;0.0000"
SIGNED = "+0.0000;-0.0000;0.0000"
INTEGER = "#,##0"
ERR = "0.00E+00;-0.00E+00;0"
DIFF = {
    "delta",
    "gain",
    "pair_gain",
    "ap_gain",
    "brier_change",
    "rho_change",
    "ap_diff",
    "brier_diff",
    "specific",
    "ap_diff_lo",
    "ap_diff_hi",
    "gain_lo",
    "gain_hi",
}
PERCENT = {
    "observed",
    "mean_predicted",
    "prevalence",
    "capture",
    "precision",
    "sens",
    "spec",
    "id",
    "id_HF",
    "id_FH",
    "foil",
    "top50",
    "id_lo",
    "id_hi",
    "capture_lo",
    "capture_hi",
    "precision_lo",
    "precision_hi",
    "other_plate",
    "other_plate_identification",
    "other_compound",
    "both_changed",
}
PLUS = {"mean", "mean_lo", "mean_hi", "median", "median_lo", "median_hi", "min", "max", "lo", "hi"}
ALIASES = {
    "auroc": "AUROC",
    "ref_auroc": "Ref. AUROC",
    "auroc_lo": "AUROC lo",
    "auroc_hi": "AUROC hi",
    "conditional": "Top fraction",
    "tested": "Tests",
    "added_active": "Added actives",
    "lost_active": "Lost actives",
    "found_q": "Found by Q",
    "positive_added": "Actives added",
    "positive_lost": "Actives lost",
    "standard_sim_lo": "Std. sim. lo",
    "standard_sim_hi": "Std. sim. hi",
    "nonempty_pairs_of_classes": "Informative strata",
    "n_as_large": "N as large",
    "n_null": "N null",
    "assays": "Assays",
    "vs_three_landmarks": "Vs 3 landmarks",
    "vs_three_landmarks_lo": "Vs 3 landmarks lo",
    "vs_three_landmarks_hi": "Vs 3 landmarks hi",
    "n_changed": "Replacements",
    "n_tasks": "Tasks",
    "earlier": "Earlier",
    "precision_pct": "Actives per 100",
    "reference_pct": "Ref. per 100",
    "auc": "AUROC",
    "auc_lo": "AUROC lo",
    "auc_hi": "AUROC hi",
    "delta": "ΔAUROC",
    "arm_auc": "Arm AUROC",
    "reference_auc": "Ref. AUROC",
    "groups": "Groups",
    "n_groups": "Groups",
    "p": "P",
    "adjusted": "Holm P",
    "id": "ID",
    "id_HF": "ID H → F",
    "id_FH": "ID F → H",
    "id_lo": "ID lo",
    "id_hi": "ID hi",
    "ap": "AP",
    "ap_gain": "AP gain",
    "ap_diff": "AP diff.",
    "ap_diff_lo": "AP diff. lo",
    "ap_diff_hi": "AP diff. hi",
    "ap_lo": "AP lo",
    "ap_hi": "AP hi",
    "pair_auc": "Pair AUROC",
    "macro_auc": "Macro AUROC",
    "rho": "ρ",
    "rho_base": "Baseline ρ",
    "rho_new": "Corrected ρ",
    "rho_change": "Δρ",
    "rho_lo": "ρ lo",
    "rho_hi": "ρ hi",
    "n": "n",
    "valid": "Valid draws",
    "top50": "Top 50",
    "ece10": "ECE10",
    "inner_auc": "Inner AUROC",
    "other_plate_identification": "Other plate ID",
    "at_selected_rate": "At selected rate",
    "no_loss_path": "Tensors without a gradient path",
    "brier_change": "Brier change",
    "pair_gain": "Pair gain",
    "cv_seed": "CV seed",
    "union_n": "Union n",
    "n_assessed": "n assessed",
    "logloss": "Log loss",
    "q": "Q",
    "m": "M",
    "v": "V",
    "qs": "QS",
    "qm": "Q + M",
    "qv": "Q + V",
    "qw": "Q + W",
    "qsv": "QS + V",
    "qsm": "QS + M",
    "qsw": "QS + W",
    "max_error": "Max. error",
    "n_at_zero_refit": "Refits at zero",
    "rho_both_changed": "ρ both changed",
    "rho_other_plate": "ρ other plate",
    "rho_same": "ρ same",
    "rho_other_compound": "ρ other chemical",
    "updates_to_stop": "Epochs to stop",
}
ALIASES.update(
    {
        "unchanged": "Before update",
        "original": "Original grid",
        "wider": "Wider grid",
        "wider_minus_unchanged": "Δ vs before update",
        "wider_minus_unchanged_lo": "Lower vs before update",
        "wider_minus_unchanged_hi": "Upper vs before update",
        "wider_minus_original": "Δ vs original grid",
        "wider_minus_original_lo": "Lower vs original grid",
        "wider_minus_original_hi": "Upper vs original grid",
        "higher_after_wider_search": "Tasks above original grid",
    }
)
ALIASES.update({"six": "Six rates", "ten": "Ten rates"})
for col, caption in [
    ("unchanged", "before update"),
    ("original", "original grid"),
    ("six", "six rates"),
]:
    for suffix, lab in [("", "Δ"), ("_lo", "Lower"), ("_hi", "Upper")]:
        ALIASES["ten_minus_" + col + suffix] = lab + " vs " + caption
DIFF.update(k for k in ALIASES if k.startswith(("wider_minus_", "ten_minus_")))


CODES.update({
    "V8":"Selected among eight predictors by gain over Q, retained across baselines unless explicitly reselected.",
    "eight":"Eight-family choice in the chemical pairs and screening analyses.",
    "two":"Original two-family choice by validation AUROC of the predicted RNA alone.",
    "broad":"Measured responses across the full gene panel.",
    "M2":"Two measured cultures used to predict a third, with disjoint gene panels.",
    "Head":"Direct assay classifier on CellGemma E4B representations.",
    "LabelLoRA":"CellGemma with a low-rank update and direct assay classifier.",
    "QS_full":"Ensemble fitted on all training labels with paired calibration for Fig. 2. See Design for the separate screening analysis.",
    "LR1":"Logistic classifier with C = 1. Other LR suffixes give the corresponding values of C.",
    "SVM1":"RNA support vector machine with a radial basis function kernel and C = 1. SVM10 uses C = 10."
})
GUIDE[0:0]=[
    ("Navigation","Figures","Start here for the current matched comparisons. Main includes the original two-model primary tests. Supplementary comparisons with other selection rules are identified separately."),
    ("Comparisons","Q and QS","Q selects a structural model in the training data. QS stacks outputs from five structural classifiers. In Figs. 2–5 the RNA terms are fitted to chemicals with paired data."),
    ("Comparisons","V and V8","V is the primary selection between PRnet and LDM. V8 is an exploratory selection across all eight matched virtual cell models. These rules can choose different models on the same fold."),
    ("Comparisons","All","In Reranking yield and Testing capacity, All uses all available training labels for the structural ranking and calibration. The RNA component of each combined score uses paired data."),
    ("Units","Gain","Paired increment over the reference. In Rank resolution, fractions are on the unit scale. In Reranking yield and Testing capacity, changes are active calls per 100 tests. Counts and unweighted means across tasks have different denominators."),
    ("Units","Uncertainty","Lo and hi indicate 2.5th and 97.5th percentiles of paired bootstrap estimates unless specified. A suffix B counts valid replicates. Empty fields indicate unavailable or undefined estimates."),
    ("Training","Readout","The classifier converts a predicted or measured response to a score for a toxicity assay. Tuning this classifier does not update the virtual cell model."),
    ("Training","Selection","Joint selection compares 64 virtual cell and classifier combinations in validation. The measured comparator chooses a classifier from the same eight options. No test score determines the choice."),
    ("Training","Calibration rules","Original uses the Fig. 2b procedure. Separate_stopping omits calibration block labels from graph checkpoint choice. Separate_selection also omits these labels when choosing the structural configuration."),
    ("Training","Calibration outcomes","AUROC uses a single QSAR. Adjacent_fraction uses the paired ensemble. Hits_per_100 uses the expanded structural ranking of Fig. 6. Measured minus rule compares each estimate with its measured counterpart."),
    ("Pathways","Exchange strata","Paired and expanded use the mean of the ARE and MMP ensemble scores. Separate crosses three strata for each score. Fold shuffles within test folds alone, with no matched control. M2 denotes measured landmarks from two cultures."),
    ("Pathways","Profile exchanges","Mixed counts strata containing both groups. Available and eligible active count all and active chemicals in these strata. Active swapped is the mean number of profiles moving from dual actives to double negatives per reassignment."),
    ("Pathways","Exchange contrasts","Exchange minus random is the median paired difference over reassignments. Contrast limits are percentiles of these differences. Random and contrast fields are blank for the fold-only comparison. Valid counts refer to non-constant contrasts."),
    ("Pathways","Ranking","Within-pathway correlations rank chemicals. Across-pathway correlations rank effects of activity groups. Pathway linkage asks a separate question about ranks of the eight models."),
    ("Screening","Fixed weights","The suffix frozen_structure holds the weight of the structural score fixed. Structural_only removes the RNA term. Cutoff retains the highest-ranked half of each quota and reranks the next group of quota size.")
]
ALIASES.update({"gain_B":"Gain draws","Q":"Q","QS":"QS","selected":"Selected","vs_eight":"Vs eight","baseline":"Baseline","inner_gain":"Validation gain",
                "base_auc":"Baseline AUROC","combined_auc":"Combined AUROC","delta_ap":"ΔAP","delta_fold_mean":"Mean fold ΔAUROC","delta_within":"Within-fold ΔAUROC",
                "assay":"Assay","HepaRG":"HepaRG","MCF7":"MCF-7","PR":"PRnet","DIC":"DeepICER","LDM":"LDM","CG":"CellGemma","LPM":"LPM","DCE":"DeepCE","ExPO":"ExPO","CPA":"chemCPA"})
def heading(k):
    v = ALIASES.get(k, k.replace("_", " ").capitalize())
    if k.endswith("_B"):
        v = heading(k[:-2])+" draws"
    return v


def display_type(series):
    if pd.api.types.is_bool_dtype(series):
        return "YesNo"
    if not pd.api.types.is_numeric_dtype(series):
        return "str"
    k = series.name
    if k in DIFF or k in PLUS:
        return SIGNED
    if k in PERCENT:
        return "0.00%"
    if k in ["p", "adjusted"]:
        return "0.00000"
    if "error" in k or k.endswith("_loss") or k.startswith("max_change"):
        return ERR
    if k.endswith(("_med", "_q1", "_q3")):
        return "0.0"
    if k in ("discordant_pairs","tests","hits","random_seed"):
        if (series.dropna()%1 == 0).all():
            return INTEGER
    if k.endswith("_B") or pd.api.types.is_integer_dtype(series):
        return INTEGER
    return NUMERIC


class OnlineResource:
    def __init__(self, tables, path, final):
        self.tables = tables
        self.file = path
        self.status = "" if final else "    /    Interim analysis"
        self.wb = xlsxwriter.Workbook(
            str(path), {"strings_to_formulas": False, "strings_to_urls": False}
        )
        self.wb.set_properties(
            {
                "title": TITLE + " — " + SUBTITLE,
                "subject": "Online Resource 2. Numerical results and training diagnostics",
                "author": AUTHORS,
                "company": "Soongsil University",
                "comments": "Archives of Toxicology. " + CONTACT,
            }
        )
        self.index = self.new_sheet("Contents", INK)
        self.guide = self.new_sheet("Reading guide", LINK)
        self.codes = self.new_sheet("Model codes", LINK)
        self.names = [k for g in GROUPS for k, v in tables.items() if v["group"] == g]
        assert set(self.names) == set(tables)
        self.fhead = self.fmt(11, True, WHITE, INK)
        self.ftitle = self.fmt(14, True, INK, WHITE, wrap=True)
        self.fmini = self.fmt(10, False, GREY, WHITE, wrap=True)
        self.fdesc = self.fmt(10, False, INK, WHITE, wrap=True)
        self.freturn = self.fmt(10, True, WHITE, LINK, underline=True)
        self.fnav = self.fmt(10, True, LINK, "#F0F6FA", underline=True)
        self.flabel = self.fmt(10, True, INK, "#F0F6FA")

    def new_sheet(self, name, color):
        ws = self.wb.add_worksheet(name)
        ws.hide_gridlines(2)
        ws.set_tab_color(color)
        ws.set_paper(9)
        ws.set_margins(left=0.32, right=0.32, top=0.48, bottom=0.48)
        ws.set_header('&L&A', {"margin": 0.16})
        ws.set_footer('&R&P', {"margin": 0.16})
        ws.set_zoom(85)
        ws.fit_to_pages(1, 0)
        return ws

    @lru_cache(None)
    def fmt(
        self,
        size=10,
        bold=False,
        fg=INK,
        bg=WHITE,
        align="left",
        wrap=False,
        number=None,
        underline=False,
    ):
        attrs = dict(
            font_name="Arial",
            font_size=size,
            bold=bold,
            font_color=fg,
            bg_color=bg,
            align=align,
            valign="vcenter",
            text_wrap=wrap,
            underline=underline,
        )
        if number:
            attrs["num_format"] = number
        if align != "center":
            attrs["indent"] = 1
        return self.wb.add_format(attrs)

    def band(self, ws, row, last, content, style, height, start=0):
        ws.set_row(row, height)
        if start == last:
            ws.write(row, start, content, style)
        else:
            ws.merge_range(row, start, row, last, content, style)

    def link(self, ws, i, j, title, target, style=None):
        code = ws.write_url(i, j, "internal:'" + target + "'!A1", style or self.fnav, title)
        assert code == 0

    def draw_index(self):
        s = self.index
        for j, a in enumerate([17, 28, 80, 12]):
            s.set_column(j, j, a)
        s.set_paper(8)
        s.fit_to_pages(1, 0)
        s.repeat_rows(0, 9)
        s.set_portrait()
        self.band(
            s,
            0,
            3,
            "ARCHIVES OF TOXICOLOGY     /     ONLINE RESOURCE 2" + self.status,
            self.fhead,
            24,
        )
        self.band(s, 1, 3, TITLE + " — " + SUBTITLE, self.ftitle, 52)
        self.band(s, 2, 3, AUTHORS + "     ·     " + CONTACT, self.fdesc, 17)
        self.band(s, 3, 3, ADDRESS, self.fmini, 19)
        s.set_row(4, 6)
        self.band(s, 5, 3, "Numerical results and training diagnostics", self.fhead, 22)
        for i, key in enumerate(["Reading guide", "Model codes"], 6):
            s.set_row(i, 19)
            s.write(i, 0, "Guide", self.flabel)
            self.link(s, i, 1, key, key)
            s.merge_range(
                i,
                2,
                i,
                3,
                (
                    "Assays, comparisons, metrics and column definitions"
                    if i == 6
                    else "Case-sensitive abbreviations for models, kernels and controls"
                ),
                self.fdesc,
            )
        s.set_row(8, 6)
        s.set_row(9, 22)
        for j, title in enumerate(["Section", "Open worksheet", "Analysis", "Rows"]):
            s.write(9, j, title, self.fhead)
        pos = 10
        for name in self.names:
            t = self.tables[name]
            g = t["group"]
            fg, bg = GROUPS[g]
            h = max(22, 5+15*len(textwrap.wrap(t["title"], 65)))
            s.set_row(pos, h)
            s.write(pos, 0, g, self.fmt(10, True, fg, bg))
            self.link(s, pos, 1, name, name, self.fmt(10, True, fg, bg, underline=True))
            c = WHITE if pos % 2 == 0 else "#F6F8FB"
            s.write(pos, 2, t["title"], self.fmt(10, False, INK, c, wrap=True))
            s.write_number(
                pos, 3, len(t["data"]), self.fmt(10, False, INK, c, "right", number=INTEGER)
            )
            pos += 1
        s.set_row(pos, 6)
        self.band(
            s,
            pos + 1,
            3,
            "Select a worksheet name to open the table. To return, select Contents in the first cell of any sheet.",
            self.fmini,
            18,
        )
        self.band(
            s,
            pos + 2,
            3,
            "All entries are saved values. Displayed rounding does not change the underlying estimates. Supplementary Note 7 describes the statistical analysis.",
            self.fmini,
            26,
        )
        s.freeze_panes(10, 0)
        s.print_area(0, 0, pos + 2, 3)

    def draw_guide(self, codes=False):
        s = self.codes if codes else self.guide
        data = sorted(CODES.items(), key=lambda z: (z[0].lower(), z[0])) if codes else GUIDE
        cols = ["Code", "Model or control"] if codes else ["Section", "Term", "Definition"]
        widths = [26, 100] if codes else [21, 25, 87]
        title = "Model codes" if codes else "Reading guide"
        for j, v in enumerate(widths):
            s.set_column(j, j, v)
        end = len(cols) - 1
        self.link(s, 0, 0, "‹  Contents", "Contents", self.freturn)
        self.band(
            s, 0, end, "ONLINE RESOURCE 2     /     " + title + self.status, self.fhead, 24, 1
        )
        if codes:
            tip = "Remove the H or F setting prefix before looking up a response model. Case matters. The Reading guide explains combinations, prefixes and suffixes."
        else:
            tip = "All populations consist of parent compounds unless indicated. Supplementary Notes 1–17 give the eligibility, training and analysis procedures."
        self.band(s, 1, end, tip, self.fdesc, 34)
        s.set_row(2, 22)
        for j, k in enumerate(cols):
            s.write(2, j, k, self.fhead)
        for i, fields in enumerate(data, 3):
            bg = WHITE if i % 2 else "#F2F7FA"
            nlines = max(
                len(textwrap.wrap(v, width=max(int(widths[j] * 0.84) - 1, 14)))
                for j, v in enumerate(fields)
            )
            s.set_row(i, max(20, 14 * nlines + 6))
            for j, v in enumerate(fields):
                style = self.fmt(10, j != end, LINK if j == end - 1 else INK, bg, wrap=True)
                s.write_string(i, j, v, style)
        s.autofilter(2, 0, len(data) + 2, end)
        s.freeze_panes(3, 0)
        s.repeat_rows(0, 2)
        s.print_area(0, 0, len(data) + 2, end)

    def draw_table(self, key, ordinal):
        payload = self.tables[key]
        df, group = payload["data"], payload["group"]
        fg, pale = GROUPS[group]
        s = self.new_sheet(key, fg)
        s.set_landscape()
        n, m = df.shape
        widths = []
        kinds = []
        for j, col in enumerate(df.columns):
            kind = display_type(df[col])
            kinds.append(kind)
            width = max(13 if kind == "str" else 12.8, min(len(heading(col)) + 5, 21))
            if kind == "str":
                width = max(width, min(45, int(df[col].astype(str).str.len().max() * 1.07) + 4))
            if kind == ERR:
                width = max(width, 15)
            if kind == "str" and j == 0:
                width = max(width, 16)
            widths.append(width)
            s.set_column(j, j, width)
        self.link(s, 0, 0, "‹  Contents", "Contents", self.freturn)
        stop = min(m - 1, max(3, int(np.searchsorted(np.cumsum(widths), 120))))
        band = self.fmt(10, True, WHITE, fg)
        self.band(
            s,
            0,
            stop,
            f"ONLINE RESOURCE 2     /     {group.upper()}     /     {ordinal:02d}     {key}"
            + self.status,
            band,
            24,
            1,
        )
        if m - 1 > stop:
            for j in range(stop + 1, m):
                s.write_blank(0, j, None, band)
        self.band(s, 1, stop, payload["title"], self.ftitle, max(34, 6+19*len(textwrap.wrap(payload["title"],max(18,int(sum(widths[:stop+1])*.57))))))
        self.band(s, 2, stop, payload["note"], self.fmini, max(42, 8+15*len(textwrap.wrap(payload["note"],max(24,int(sum(widths[:stop+1])*.80))))))
        s.set_row(3, 4)
        s.set_row(4, max(43, 7+14*max(len(textwrap.wrap(heading(k), max(7,int(w*.78)-1))) for k,w in zip(df.columns,widths))))
        for j, col in enumerate(df.columns):
            f = self.fmt(10, True, WHITE, fg, "center" if kinds[j] != "str" else "left", True)
            s.write_string(4, j, heading(col), f)
            s.write_comment(
                4, j, "Source field  " + col, {"author": AUTHORS, "width": 220, "height": 39}
            )
        assert len({heading(k).lower() for k in df}) == m
        for i, row in enumerate(df.itertuples(index=False, name=None), 5):
            lines = 1
            for j, (k, v, kind, w) in enumerate(zip(df.columns, row, kinds, widths)):
                emph = k in ["delta", "mean", "adjusted", "gain", "rho_change"]
                bg = pale if emph else (WHITE if i % 2 else "#F4F7FA")
                weight = emph or j == 0
                fg0 = fg if emph else INK
                if kind == "YesNo":
                    s.write_boolean(i, j, bool(v), self.fmt(10, False, INK, bg, "center"))
                elif kind == "str":
                    f = self.fmt(10, weight, fg0, bg, wrap=True)
                    if pd.isna(v):
                        s.write_blank(i, j, None, f)
                    else:
                        lines = max(lines, len(textwrap.wrap(str(v), max(8, int((w - 2) * 0.84)))))
                        if key=="Model register" and k in ("reference","repository"):
                            s.write_url(i,j,str(v),self.fmt(10, False, LINK, bg, wrap=True,underline=True),str(v))
                        else:
                            s.write_string(i, j, str(v), f)
                else:
                    # Show the sign of small changes that would otherwise print as zero.
                    if pd.notna(v) and 0 < abs(v) < 5e-5 and kind in {SIGNED, NUMERIC}:
                        kind = ERR
                    f = self.fmt(10, weight, fg0, bg, "right", number=kind)
                    if pd.isna(v):
                        s.write_blank(i, j, None, f)
                    else:
                        s.write_number(i, j, float(v), f)
            s.set_row(i, 5 + 14 * lines)
        s.freeze_panes(5, payload["freeze"])
        s.autofilter(4, 0, 4 + n, m - 1)
        s.repeat_rows(0, 4)
        s.print_area(0, 0, 4 + n, m - 1)
        if sum(widths) > 228:
            s.set_paper(8)

    def write(self):
        self.draw_index()
        self.draw_guide()
        self.draw_guide(True)
        for i, name in enumerate(self.names, 1):
            self.draw_table(name, i)
        self.wb.close()

    def validate(self):
        book = openpyxl.load_workbook(self.file, data_only=False)
        assert book.sheetnames == ["Contents", "Reading guide", "Model codes"] + self.names
        assert len(book._cell_styles) < 380, len(book._cell_styles)
        nrows = nvalues = nnan = 0
        for i, key in enumerate(self.names):
            df = self.tables[key]["data"]
            assert book["Contents"].cell(11 + i, 2).hyperlink.location == "'" + key + "'!A1"
            sheet = book[key]
            assert sheet.cell(1, 1).hyperlink.location == "'Contents'!A1"
            assert sheet.max_row == len(df) + 5
            assert sheet.auto_filter.ref == f"A5:{xl_col_to_name(len(df.columns) - 1)}{len(df) + 5}"
            assert sheet.freeze_panes
            got = [c.value for c in sheet[5]]
            assert got == [heading(k) for k in df]
            for r, row in enumerate(df.itertuples(index=False, name=None), 6):
                nrows += 1
                for j, x in enumerate(row, 1):
                    c = sheet.cell(r, j)
                    assert c.data_type not in ("e", "f")
                    if pd.isna(x):
                        assert c.value is None
                        nnan += 1
                    elif isinstance(x, str):
                        assert x == c.value, (key, r, j, x, c.value)
                        if key=="Model register" and df.columns[j-1] in ("reference", "repository"):
                            assert c.hyperlink.target==x
                    else:
                        assert np.isclose(c.value, x, rtol=1e-14, atol=1e-16), (
                            key,
                            r,
                            j,
                            x,
                            c.value,
                        )
                    nvalues += 1
        book.close()
        print(
            "Verified",
            len(self.tables),
            "tables,",
            nrows,
            "rows,",
            nvalues,
            "cells including",
            nnan,
            "blank cells.",
        )
        return dict(tables=len(self.tables), rows=nrows, cells=nvalues, blanks=nnan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    a = parser.parse_args()
    target = Path(os.environ.get("AOT_OUT", P.parents[1] / "work" / "edition")) / ("final" if a.final else "proof")
    target.mkdir(exist_ok=True, parents=True)
    data = Results(a.final)
    obj = OnlineResource(data.collect(), target / "ESM_2.xlsx", a.final)
    obj.write()
    summary = obj.validate()
    summary["sources"] = sorted(data.sources)
    (target / "ESM_2.provenance.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
