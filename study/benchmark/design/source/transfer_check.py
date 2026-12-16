"""Shape, molecular sensitivity, dose sensitivity and gradient tests. No assay or RNA training."""

import os, sys, tempfile, json
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)
import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

torch.set_num_threads(1)
torch.manual_seed(101)
pr = Path(sys.argv[1]).resolve()
bases = pr / "deliverables/VC_QSAR_AoT_20261214/cache_models"
out = Path(__file__).resolve().parents[1] / "validation"
g = 969
names = ["CCO", "CCN", "CCO", "CCO"]
contexts = torch.tensor([0, 0, 0, 1])
times = np.array([24.0, 24.0, 24.0, 6.0], dtype=np.float32)
doses = np.array([1.0, 1.0, 10.0, 1.0], dtype=np.float32)
basal = torch.randn(1, g).expand(4, -1).clone()
basal[-1] = torch.randn(g)


def check(net, z, name):
    assert z.shape == (4, g) and torch.isfinite(z).all()
    delta = (z[1:] - z[0]).abs().max(1).values.detach().tolist()
    assert min(delta) > 1e-8
    z.square().mean().backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert (
        grads
        and all(torch.isfinite(v).all() for v in grads)
        and any(v.abs().max() > 0 for v in grads)
    )
    log = dict(
        name=name,
        status="synthetic interface only, no fitted response weights",
        output=list(z.shape),
        finite=True,
        finite_gradient=True,
        difference_max_structure_dose_context=delta,
        torch=torch.__version__,
    )
    print(log, flush=True)
    (out / (name + ".json")).write_text(json.dumps(log, indent=2) + "\n")


sys.path.insert(0, str(bases / "chemCPA/chemCPA"))
from model import ComPert

fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
emb = torch.tensor(
    np.array([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in names[:2]]),
    dtype=torch.float32,
)
cp = ComPert(
    g,
    2,
    [2],
    device="cpu",
    use_drugs_idx=True,
    doser_type="amortized",
    drug_embeddings=torch.nn.Embedding.from_pretrained(emb, freeze=True),
).eval()
rc = cp.predict(
    basal,
    drugs_idx=torch.tensor([0, 1, 0, 0]),
    dosages=torch.tensor(doses),
    covariates=[torch.nn.functional.one_hot(contexts, 2).float()],
)[0][:, :g]
check(cp, rc, "chemCPA")
# The distributed ExPO sources mix Windows-1252 dash bytes with UTF-8.
# Re-encode only undecodable bytes in a temporary source copy.
tmp = tempfile.TemporaryDirectory()
for p in (bases / "ExPO/expo").rglob("*.py"):
    dest = Path(tmp.name) / p.relative_to(bases / "ExPO")
    dest.parent.mkdir(exist_ok=True, parents=True)
    src = p.read_bytes().decode("utf8", errors="surrogateescape")
    dest.write_text(
        "".join(
            bytes([ord(c) - 0xDC00]).decode("cp1252") if 0xDC80 <= ord(c) <= 0xDCFF else c
            for c in src
        )
    )
# Constructor imports unavailable optional CLI exports. Load only the exact model path.
for init in Path(tmp.name).rglob("__init__.py"):
    init.write_text("")
sys.path.insert(0, tmp.name)
from expo.config import DataConfig, ExperimentConfig
from expo.models.expo_model import ExPOModel
from expo.data.exposure_features import build_exposure_features

cfg = ExperimentConfig(data=DataConfig("", "", ""))
cfg.cell.use_basal_expression = True
cfg.quantile.enabled = False
snap = Path.home() / ".cache/huggingface/hub/models--seyonec--ChemBERTa-zinc-base-v1/snapshots"
with tempfile.TemporaryDirectory() as td:
    for sub in [
        "761d6a18cf99db371e0b43baf3e2d21b3e865a20",
        "dc423621097c5803bd6dc0fe57f6c2f6f0de36d6",
    ]:
        for p in (snap / sub).iterdir():
            if p.suffix in [".json", ".txt"]:
                (Path(td) / p.name).symlink_to(p.resolve())
    # The safetensors export stores the tied token matrix under lm_head.decoder.weight.
    # Restore the alias in memory and verify it against the original release before use.
    from safetensors.torch import load_file, save_file

    safe = load_file(str(snap / sub / "model.safetensors"), device="cpu")
    raw = torch.load(
        snap / "761d6a18cf99db371e0b43baf3e2d21b3e865a20/pytorch_model.bin",
        weights_only=True,
        map_location="cpu",
    )
    key = "roberta.embeddings.word_embeddings.weight"
    safe[key] = safe["lm_head.decoder.weight"].clone()
    assert torch.equal(safe[key], raw[key])
    save_file(safe, str(Path(td) / "model.safetensors"), metadata={"format": "pt"})
    cfg.chem.pretrained_model_name = td
    e = torch.tensor(build_exposure_features(times, doses), dtype=torch.float32)
    net = ExPOModel(2, e.shape[1], cfg, n_genes=g).eval()
    assert torch.equal(net.chem_encoder.backbone.get_input_embeddings().weight, raw[key])
    y = net(names, contexts, e, basal)["mean"]
    check(net, y, "ExPO")
