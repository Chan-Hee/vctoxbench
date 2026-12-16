"""Local import of the ExPO release with corrected text encoding in an ephemeral source tree."""

from pathlib import Path
import sys, os, tempfile

P = Path(os.environ["PR"])
MS = Path(os.environ["MS"])
tmp = tempfile.TemporaryDirectory()
for p in (MS / "cache_models/ExPO/expo").rglob("*.py"):
    dest = Path(tmp.name) / p.relative_to(MS / "cache_models/ExPO")
    dest.parent.mkdir(exist_ok=True, parents=True)
    src = p.read_bytes().decode("utf8", errors="surrogateescape")
    dest.write_text(
        "".join(
            bytes([ord(c) - 0xDC00]).decode("cp1252") if 0xDC80 <= ord(c) <= 0xDCFF else c
            for c in src
        )
    )
for p in Path(tmp.name).rglob("__init__.py"):
    p.write_text("")
sys.path.insert(0, tmp.name)
from expo.config import DataConfig, ExperimentConfig
from expo.models.expo_model import ExPOModel
from expo.data.exposure_features import build_exposure_features


def expo_cfg():
    cfg = ExperimentConfig(data=DataConfig("", "", ""))
    cfg.cell.use_basal_expression = True
    cfg.quantile.enabled = False
    return cfg
