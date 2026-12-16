"""CellGemma prompt formatting used in this study."""

import numpy as np

PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)


def build_source_sentence(expr, gene_names, top_k=1000):
    expr = np.asarray(expr)
    if expr.ndim != 1 or len(expr) != len(gene_names) or not np.isfinite(expr).all():
        raise ValueError("Expected finite expression vector matching gene_names")
    # np.argsort defaults match the published executable, including tie order.
    ranked = [str(gene_names[i]) for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def drug_perturbation_text(drug_name, smiles, concentration_um, cell_name=None):
    text = f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {concentration_um} uM"
    # Cell name is supported by paper Table M.1; the minimal inference example
    # omits it. Include the same literal metadata in both comparison arms.
    if cell_name is not None:
        text += f"\nCell name: {cell_name}"
    return text


def wrap_prompt(prompt):
    """Tokenize this with add_special_tokens=False; the BOS is already here."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
