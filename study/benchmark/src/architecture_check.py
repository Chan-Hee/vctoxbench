"""Count the actual trainable tensors and test a response loss on training-only series.

Here "trainable" follows requires_grad, including unused outputs of joint modules.
The additional connected count drops entire parameter tensors without a loss path.
It is not a count of individual non-zero weights or effective degrees of freedom.
"""

from pathlib import Path
import sys
import gc
import numpy as np
import torch
import pandas as pd
from rna_train import Data, make, seedall, split, W
from gene_model import GraphData, Decoder
from cell_weight import Update


def parameters(net):
    return [(n, p) for n, p in net.named_parameters() if p.requires_grad]


def check(tag):
    seedall(101)
    if tag in ("DeepCE", "scLong"):
        d = GraphData(kind=tag, dev="cpu")
        d.use_amp = False
        net = Decoder(d)
    else:
        d = Data("CellGemma" if tag == "LoRA" else tag, dev="cpu")
        net = make(d)
        if tag == "LoRA":
            net = Update(d, net)
    _, train, test, _ = split(d, 1, ())
    train = np.sort(train)
    ix = np.r_[train[d.ctx[train] == 0][:8], train[d.ctx[train] == 1][:8]]
    assert len(ix) == 16 and not set(d.mol[ix]).intersection(d.mol[test])
    d.train_parts(train)
    inp = torch.as_tensor(ix)
    pred = d.output(net(d, inp), inp)
    target = d.train_y[inp]
    assert pred.shape == target.shape and pred.shape[-1] == 969
    loss = (pred - target).square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    connected = []
    unused = []
    for name, p in parameters(net):
        if p.grad is None:
            unused.append(name)
        else:
            assert torch.isfinite(p.grad).all()
            connected.append(p.numel())
    assert sum(connected) > 0
    count = sum(p.numel() for name, p in parameters(net))
    return {
        "architecture": tag,
        "tensors": len(parameters(net)),
        "trainable": count,
        "loss_connected": sum(connected),
        "no_loss_path": ",".join(unused),
        "output_samples": int(len(pred)),
        "predicted_levels": 1 if pred.ndim == 2 else pred.shape[1],
        "genes": int(pred.shape[-1]),
        "validation": "finite",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for name in [
        "PRnet",
        "Perturbed-GE-LDM",
        "DeepICER",
        "chemCPA",
        "ExPO",
        "LPM",
        "LPMscaled",
        "DeepCE",
        "scLong",
        "CellGemma",
        "LoRA",
    ]:
        rows.append(check(name))
        print(rows[-1], flush=True)
        gc.collect()
    for name in ["PR", "LDM", "DIC"]:
        import json

        report = json.loads((W / "validation" / ("tune_" + name + ".json")).read_text())
        assert report["initial_exact"] and report["gradient_max_discrepancy"] < 1e-7
        n = report["n_parameters"]
        rows.append(
            dict(
                architecture="Tune" + name,
                tensors=2,
                trainable=n,
                loss_connected=n,
                no_loss_path="",
                output_samples=report["series"],
                predicted_levels=3,
                genes=969,
                validation="forward and gradient",
            )
        )
    pd.DataFrame(rows).to_csv(W / "validation/architectures.tsv", sep="\t", index=False)
