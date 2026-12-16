"""Independent follow-up analyses from the archived profiles and predictions.

Every entry declares the statistics it must create. Existing statistics are
never copied into an output path. Input dependencies are listed separately.
"""

from pathlib import Path
import shutil

GROUPS = {
    "recognition": [
        ("summary_rna", "fidelity fidelity_contrasts fidelity_repeatable"),
        ("plate_test --summarize", "lincs_plate_summary"),
        ("plate_distribution", "plate_distribution"),
        ("plate_map --check", "plate_neighbours"),
    ],
    "ranking": [
        ("complement --stage all -j J", "within_structure within_structure_macro"),
        ("similar_scores all", "mmp_ranks mmp_trend mmp_pairs mmp_pair_example"),
        (
            "replicate_budget --summarize --stage all",
            "replicate_budget replicate_choices replicate_macro",
        ),
        ("model_choice -j J", "choice_cases choice_decisions choice_macro"),
    ],
    "pathways": [
        ("signature_recovery -j J", "signature_profiles signature_recovery"),
        ("signature_grid", "signature_grid"),
        (
            "signature_stats --assay --correlation --stage all",
            "signature_assay signature_assay_macro signature_assay_permutations signature_assay_null signature_specificity signature_specificity_null",
        ),
        (
            "signature_sensitivity --estimate --stage all",
            "signature_sensitivities signature_sensitivity_macro signature_matched signature_matched_null",
        ),
        ("signature_transfer -j J", "signature_transfer signature_transfer_profiles"),
        ("signature_cultures", "signature_cultures signature_cultures_null"),
    ],
    "responses": [
        (
            "paired_pathways",
            "paired_pathway_contrasts paired_pathway_controls paired_pathway_distribution paired_pathway_lines paired_pathway_similarity",
        ),
        ("pathway_effects", "pathway_adjusted pathway_effects"),
    ],
    "markers": [
        (
            "markers --stage all -j J",
            "marker_added marker_coactivity marker_contrast marker_paired marker_probabilities marker_unshared",
        ),
        ("marker_transport --stage all", "marker_transfer"),
        ("marker_ensemble --stage all", "marker_ensemble"),
        ("ahr_control --stage all", "ahr_controls ahr_reference"),
        ("marker_checks --stage all", "marker_doses ahr_variable ahr_variable_balance"),
        ("marker_plate", "ahr_within_plates ahr_dose_pairs"),
    ],
    "screening": [
        ("priority --stage all", "shortlists shortlists_folds"),
        ("screen_depth --stage all -j J", "screen_depth"),
        ("triage --stage all -j J", "triage_cases triage_decisions triage_macro"),
        ("triage_check", "triage_exchanges triage_mmp"),
        ("profile_allocation", "allocation_by_assay allocation_macro"),
        ("allocation_check", ""),
        ("one_setting", "setting_folds setting_cases setting_macro"),
    ],
}
INPUTS = {
    "recognition": ["plate_projection"],
    "ranking": ["all/pooled"],
    "screening": ["all/secondary"],
}


def replay(runner, requested):
    root = Path(__file__).resolve().parent
    count = 0
    for name in requested:
        print(f"Replaying {name}", flush=True)
        for src in INPUTS.get(name, []):
            key = f"stats/{src}.tsv"
            dest = runner.work / key
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(root / key, dest)
        for cmd, expected in GROUPS[name]:
            module, *rest = cmd.split()
            args = [runner.workers if arg == "J" else arg for arg in rest]
            outputs = [f"stats/{key}.tsv" for key in expected.split()]
            if module == "allocation_check":
                outputs = ["validation/allocation_mc.tsv"]
                (runner.work / outputs[0]).unlink(missing_ok=True)
            if any((runner.work / p).exists() for p in outputs):
                raise ValueError(f"Refusing to use an existing output of {module}")
            runner.call(f"src/{module}.py", *args)
            runner.equal(outputs)
            count += len(outputs)
    label = "group" if len(requested) == 1 else "groups"
    print(f"Matched {count} tables across {len(requested)} analysis {label}.", flush=True)
