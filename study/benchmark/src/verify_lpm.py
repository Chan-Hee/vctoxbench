"""Check the local batched LPM path directly against upstream LPM.forward and its gradients."""

import os, sys, ast
from pathlib import Path
import torch
from torch import nn
from types import SimpleNamespace
import numpy as np

repo = Path(os.environ["PR"]) / "models/model_reassessment_20261201/chem-perturbridge_lpm"
sys.path.insert(0, str(repo))
from perturb_lib.models.collection.lpm import LPM as Published

mod = next(
    node
    for node in ast.parse(Path("src/rna_models.py").read_text()).body
    if isinstance(node, ast.ClassDef) and node.name == "LPM"
)
ns = {"G": 969, "nn": nn, "torch": torch}
exec(compile(ast.Module(body=[mod], type_ignores=[]), "rna_models.py", "exec"), ns)
torch.manual_seed(322)
torch.set_num_threads(1)
d = SimpleNamespace(
    c=torch.tensor([0, 1, 0, 1, 1]),
    x=torch.randint(0, 2, (5, 1024)).float(),
    z=torch.rand(5, 3) * 100 + 0.05,
    hours=torch.tensor([24.0, 6.0, 24.0, 6.0, 6.0]),
)
fast = ns["LPM"](d)
orig = Published(
    embedding_dim=1024,
    optimizer_name="AdamW",
    learning_rate=0.0003,
    learning_rate_decay=0.97,
    batch_size=64,
    num_layers=2,
    hidden_dim=256,
    dropout=0.1,
    output_mode="multiout",
    lightning_trainer_pars={"accelerator": "cpu", "enable_checkpointing": False, "logger": False},
)
orig.active_output_mode = "multiout"
orig.output_dim = 969
orig.dataset_embedding_layer = nn.Embedding(2, 1024)
orig.context_embedding_layer = nn.Embedding(2, 1024)
orig.perturb_embedding_layer = nn.EmbeddingBag.from_pretrained(d.x, freeze=True, mode="sum")
orig.log_dose_layer = nn.Linear(1, 1024)
orig.time_layer = nn.Linear(1, 1024)
orig.predictor = orig.build_predictor()
pairs = [
    (fast.ds, orig.dataset_embedding_layer),
    (fast.cell, orig.context_embedding_layer),
    (fast.ld, orig.log_dose_layer),
    (fast.tm, orig.time_layer),
    (fast.pred, orig.predictor),
]
for a, b in pairs:
    b.load_state_dict(a.state_dict())
batch = dict(
    dataset=d.c.repeat_interleave(3),
    context=d.c.repeat_interleave(3),
    perturbation_flat=torch.arange(5).repeat_interleave(3),
    perturbation_offset=torch.arange(15),
    log_dose=torch.log10(d.z).flatten(),
    time=d.hours.repeat_interleave(3),
)
for train in [False, True]:
    for net in [orig, fast]:
        net.zero_grad()
        net.train(train)
    torch.manual_seed(135)
    a = orig(batch)
    torch.manual_seed(135)
    b = fast(d, torch.arange(5)).flatten(0, 1)
    torch.testing.assert_close(a, b, atol=3e-5, rtol=1e-4)
    a.square().mean().backward()
    b.square().mean().backward()
    diff = []
    for x, y in pairs:
        for q, p in zip(x.parameters(), y.parameters()):
            torch.testing.assert_close(q.grad, p.grad, rtol=1e-4, atol=2e-5)
            diff.append((q.grad - p.grad).abs().max().item())
    print(
        "train",
        train,
        "max absolute error",
        (a - b).detach().abs().max().item(),
        "gradients",
        max(diff),
    )
