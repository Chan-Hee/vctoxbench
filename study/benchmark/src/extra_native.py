#!/usr/bin/env python3
"""Locked source checks for the original public model checkpoints."""

import contextlib, argparse, hashlib, json, os, sys, importlib.util
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
root = Path(os.environ["PR"])
base = Path(os.environ["MS"])
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

torch.set_num_threads(1)
torch.manual_seed(4321)
M = root / "models/additional_20261201"
O = root / "outputs/additional_models_20261201"
P = M / "PerturbNet"
D = P / "assets"
A = base / "analysis"
landmarks = pd.read_table(A / "rna/landmark_map.tsv").sort_values("model_gene_index")
genes = landmarks.gene_symbol.to_numpy()
mask = landmarks.both_observed.to_numpy(dtype=bool)
demo = ["CCO", "CC(=O)O"]
basal = torch.linspace(4.0, 12.0, 978)[None, :]
chars = [
    "7",
    "6",
    "o",
    "]",
    "3",
    "s",
    "(",
    "-",
    "S",
    "/",
    "B",
    "4",
    "[",
    ")",
    "#",
    "I",
    "l",
    "O",
    "H",
    "c",
    "1",
    "@",
    "=",
    "n",
    "P",
    "8",
    "C",
    "2",
    "F",
    "5",
    "r",
    "N",
    "+",
    "\\",
    " ",
]


def check(x, msg):
    if not x:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, h):
    check(digest(path) == h, "artifact changed: " + str(path))
    return path


def statefile(path, h):
    d = torch.load(verify(path, h), map_location="cpu", weights_only=True)
    check(
        all(isinstance(k, str) and torch.is_tensor(v) for k, v in d.items()),
        "expected state tensors",
    )
    return d


def axis(name, col):
    seq = pd.read_table(
        O / name / ("gene_order.tsv" if name == "WAVE" else "native_gene_order.tsv")
    )
    idx = seq[col].to_numpy()
    check(
        sorted(idx) == list(range(978)) and np.array_equal(genes[idx], seq.gene_symbol),
        "wrong gene axis",
    )
    return idx


def wave():
    f = verify(
        M / "WAVE/wave/model.py", "06fc4e056d5c9c3f4378fbf43bedaaa6abb254e2d0e4dd138905cfd631370512"
    )
    spec = importlib.util.spec_from_file_location("wave_native", f)
    src = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(src)
    sha = "4beff7e6878471806395cd45c01d95236d267dc11fa0f943f6c0955f8ee0879d"
    net = src.WAVE()
    net.load_state_dict(statefile(M / "WAVE/release/best_model.pth", sha), strict=True)
    net.eval()
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)

    def predict(s, x):
        mol = Chem.MolFromSmiles(s)
        check(mol is not None, "invalid molecule")
        vec = fp.GetFingerprintAsNumPy(mol)
        return net(x, torch.from_numpy(vec).float()[None, :])[0]

    return predict, axis("WAVE", "canonical_position"), sha


def perturbnet():
    sources = {
        "chemicalvae/chemicalVAE.py": "9163fd725374ee757ee72892c1f5ad3114b7f59fb8fc6a099f3685c097f9008e",
        "net2net/modules/flow/flatflow.py": "4b3c762cec9e3d176042ca2df68ee73fa05023f73db2f026322547e6665e4348",
        "net2net/modules/flow/blocks.py": "3a75205dc095e38ec361f7502993362679412a731d5d6953d3a532ad5f0a6bee",
        "net2net/modules/flow/base.py": "67c4eeabe4c641daedd96a806bda3c504ddaadcd91e56af385e075821b487e94",
        "net2net/modules/autoencoder/basic.py": "e8ec69f942bdf8cdc2569ef58990b1f99fca5b2813f99d7e193b76b645ad548f",
        "net2net/modules/distributions/distributions.py": "a4fa8069df6c67f05d6d1af1107c83326a826de90e496f482f459451a3d0111f",
    }
    for name, h in sources.items():
        f = verify(P / "perturbnet" / name, h)
        for d in f.parents:
            if d == P:
                break
            init = d / "__init__.py"
            check(not init.exists() or init.stat().st_size == 0, "unexpected package initializer")
    sys.path.insert(0, str(P))
    from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow
    from perturbnet.chemicalvae.chemicalVAE import ChemicalVAE

    sha = "3e737ab27128f9d0c369a4b5d521cf9d04714e0e811131880b142f3dfa01c248"
    state = statefile(
        D / "models/lincs/PerturbNet/holdout1/cinn_iso_clean/100ep/100ep/model_params.pt", sha
    )
    flow = ConditionalFlatCouplingFlow(
        conditioning_dim=196,
        embedding_dim=10,
        conditioning_depth=2,
        n_flows=20,
        in_channels=10,
        hidden_dim=1024,
        hidden_depth=2,
        activation="none",
        conditioner_use_bn=True,
    )
    chem = ChemicalVAE(n_char=35, max_len=120)
    for net, prefix in [(flow, "flow."), (chem, "model_con.")]:
        net.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}, strict=True
        )
        net.eval()
    del state

    def param(key):
        return torch.tensor(
            np.load(D / f"pretrained_model/chemicalVAE/{key}.npy", allow_pickle=False),
            dtype=torch.float32,
        )

    mean, std = param("mu"), param("std")

    def encode_chemical(s):
        check(len(s) <= 120 and not set(s) - set(chars), "unsupported SMILES")
        hot = F.one_hot(torch.tensor([chars.index(c) for c in s.ljust(120)]), 35).float()
        m, l = chem.encode(hot[None, :, :])
        return (m - mean + 0.01 * torch.exp(0.5 * l) * torch.randn_like(m)) / std

    # Frozen expression encoder and decoder, using the audited TF-to-NPZ conversion.
    wf = verify(
        O / "PerturbNet/official_tf_weights.npz",
        "adcc887b86dbf942b81082ce41f5719233c12caa117f53a4ad0dbdb59286ebc4",
    )
    with np.load(wf, allow_pickle=False) as z:
        w = {k: torch.tensor(z[k]) for k in z.files if "Adam" not in k and not k.startswith("beta")}

    def dense(x, name):
        return x @ w[name + "/kernel"] + w[name + "/bias"]

    def hidden(x, stage):
        for i in [0, 1]:
            suf = "_1" if i else ""
            x = dense(x, stage + "/dense" + suf)
            n = stage + "/batch_normalization" + suf + "/"
            y = (x - w[n + "moving_mean"]) / torch.sqrt(w[n + "moving_variance"] + 0.001) * w[
                n + "gamma"
            ] + w[n + "beta"]
            x = F.relu(y) if stage == "encoder" and i == 1 else F.leaky_relu(y, negative_slope=0.2)
        return x

    def predict(s, x):
        e = hidden(x, "encoder")
        m = dense(e, "encoder/dense_2")
        sd = F.softplus(dense(e, "encoder/dense_3"))
        z = m + sd * torch.randn_like(sd)
        res, _ = flow(z[:, :, None, None], encode_chemical("CS(=O)C"))
        out = flow.reverse(res, encode_chemical(s)).flatten(1)
        return dense(hidden(out, "decoder"), "decoder/dense_2")

    return predict, axis("PerturbNet", "canonical_column"), sha
