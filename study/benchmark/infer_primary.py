"""Generate matched exposures only. Check models and reuse the original draw order."""

from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    work = Path.cwd()
    if not work.is_relative_to(root / "runs") or (work / "profiles").is_symlink():
        raise ValueError("Use run.py frozen.")
    sys.path.insert(0, str(work / "src"))
    from frozen import embeddings, predict

    names, fingerprints, vectors = embeddings()
    for cell in ("HepaRG", "MCF7"):
        for model, embedding in (("PRnet", fingerprints), ("Perturbed-GE-LDM", vectors)):
            predict(cell, "matched", model, names, embedding)
