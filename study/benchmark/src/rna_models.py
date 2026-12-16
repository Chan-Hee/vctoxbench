"""Supervised response models. Input features are computed without exposed RNA.
One row here is one parent and exposure context, containing all three doses.
"""

from base import *
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import rankdata
from unittest.mock import patch

# Only load external repositories for models that require them. The residual
# comparison can be repeated offline from the deposited response arrays.
G = 969


def t(x, dev="cuda", dtype=torch.float32):
    return torch.as_tensor(x, device=dev, dtype=dtype)


def loader(name, cell, key="delta", scope="matched"):
    path = W / "profiles/main" / f"{scope}_{cell}_{name}.npz"
    with np.load(path) as z:
        assert z["context"].item() == cell and z["scope"].item() == scope
        assert sha(C / f"{scope}_{cell}.tsv") == z["request_sha256"].item()
        assert np.array_equal(z["levels"], [4, 6, 8])
        with np.load(C / f"{cell}.npz") as m:
            assert np.array_equal(z["genes"], m["genes"])
        return z["ids"], z[key]


def prepare_fp():
    path = W / "profiles/morgan1024.npz"
    if not path.exists():
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
        x = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in f.smiles])
        save_npz(path, ids=ids, bits=x)
    with np.load(path) as z:
        assert np.array_equal(ids, z["ids"])
        return z["bits"]


class Data:
    def __init__(self, name, dev="cuda", permuted=False):
        self.name = name
        self.dev = dev
        # Held-out rows are never passed to the loss or prior computation.
        self.mol = []
        self.dose = []
        self.ctx = []
        self.target = []
        self.x = []
        for i, cell in enumerate(cells):
            with np.load(C / f"{cell}.npz") as ar:
                v = ar["ids"]
                self.mol.extend(pos(v))
                self.ctx.extend([i] * len(v))
                self.dose.append(ar["dose_uM"])
                self.target.append(
                    ar["signed_rank"] if "signed_rank" in ar else ranked_delta(ar["delta"])
                )
                if name in ["PRnet", "Perturbed-GE-LDM", "DeepICER"]:
                    p, mat = loader(name, cell)
                    assert np.array_equal(p, v)
                    self.x.append(ranked_delta(mat).mean(1))
        self.mol = np.array(self.mol)
        self.ctx = np.array(self.ctx, dtype="i8")
        self.dose = np.vstack(self.dose).astype("f4")
        self.n = len(self.mol)
        assert self.n == 2780
        self.c = t(self.ctx, dev, torch.long)
        self.mi = t(self.mol, dev, torch.long)
        self.nc = F.one_hot(self.c, 2).float()
        self.z = t(self.dose, dev)
        self.rna = t(np.concatenate(self.target), dev)
        self.permuted = permuted
        self.integrated = bool(self.x)
        self.w = np.reciprocal(np.bincount(self.mol)[self.mol].astype("f4"))
        self.weight = t(self.w, dev)
        if self.integrated:
            self.x = t(np.concatenate(self.x), dev)
        veh = pd.read_table(A / "models_audit/vehicle_primary.tsv")
        self.basal = t(np.stack([veh[k + "_PRnet"][veh.both_observed].values for k in cells]), dev)
        if name in ["LPM", "LPMscaled"]:
            self.x = t(prepare_fp()[self.mol], dev)
        if name == "chemCPA":
            self.emb = nn.Embedding.from_pretrained(t(fp, dev), freeze=True)
        self.times = np.where(self.ctx == 0, 24.0, 6.0).astype("f4")
        if name == "ExPO":
            with np.load(W / "profiles/chembert.npz") as z:
                assert np.array_equal(z["ids"], ids)
                self.x = t(z["features"][self.mol], dev)
                assert z["sizes"][self.mol].max() <= 256
        if name == "CellGemma":
            self.cell()
        self.hours = t(self.times, dev)
        if name == "LPMscaled":
            self.x = F.normalize(self.x, p=2, dim=1) * 32.0
            self.hours = self.hours / 24.0
        self.repr = G if self.integrated else 3 * G
        self.response = self.rna.mean(1) if self.integrated else self.rna
        self.positions = np.full((N, 2), self.n, dtype=int)
        self.positions[self.mol, self.ctx] = np.arange(self.n)
        assert (self.positions < self.n).sum() == self.n

    def cell(self):
        from safetensors.torch import load_file

        with np.load(W / "profiles/cell/collated.npz") as z:
            assert (z["mol"] == self.mol).all() and (z["ctx"] == self.ctx).all()
            self.cg = {k: t(z[k], self.dev) for k in ["hidden", "act", "ple", "resid", "down"]}
            self.cg.update({k: t(z[k], self.dev, torch.long) for k in ["m1", "m2", "lookup"]})
            self.cg["wt"] = t(z["wt"], self.dev)
        self.suffix = {
            k: v.to(self.dev).float()
            for k, v in load_file(W / "profiles/cell/frozen_suffix.safetensors").items()
        }

    def scope(self, ix):
        if ix.size == 0:
            return ix
        return np.unique(self.mol[ix])

    def batches(self, ix, rng=None, step=64):
        p = self.scope(ix)
        if rng is not None:
            p = rng.permutation(p)
        flat = self.positions[p].reshape(-1)
        assert len(ix) == np.sum(flat < self.n)
        valid = flat < self.n
        ret = [arr[arr < self.n] for arr in np.split(flat, range(step * 2, len(flat), step * 2))]
        # Skip the last incomplete split only when it is empty (np.split boundaries exclude length).
        return [a for a in ret if len(a)]

    def train_parts(self, tr):
        assert len(tr) and not getattr(self, "fitting", False)
        # Preserve aligned exposure levels across a within-context response permutation.
        self.train_y = self.response
        if self.permuted:
            self.train_y = self.response.clone()
            rg = np.random.default_rng(9386)
            for c in [0, 1]:
                ix = tr[self.ctx[tr] == c]
                self.train_y[ix] = self.response[rg.permutation(ix)]
        self.prior = torch.stack([self.train_y[tr[self.ctx[tr] == c]].mean(0) for c in [0, 1]])
        if self.name == "ExPO":
            times = np.repeat(self.times, 3)
            doses = self.dose.flatten()
            ii = (tr[:, None] * 3 + np.arange(3)).ravel()
            # Native Fourier basis using training extrema only, including at prediction time.
            tau = times[ii]
            dose = doses[ii]
            t0, t1 = tau.min(), tau.max()
            x0, x1 = dose.min(), dose.max()
            log = np.log(doses.astype("f8") + 1e-3)
            tnorm = (times.astype("f8") - t0) / (t1 - t0)
            dnorm = (log - np.log(float(x0) + 1e-3)) / (
                np.log(float(x1) + 1e-3) - np.log(float(x0) + 1e-3)
            )
            parts = []
            for j in range(1, 17):
                w = 2 * np.pi * j
                parts.extend(
                    [np.sin(w * tnorm), np.cos(w * tnorm), np.sin(w * dnorm), np.cos(w * dnorm)]
                )
            parts.extend([times, log])
            exp = np.column_stack(parts)
            from expo_setup import build_exposure_features

            ref = build_exposure_features(tau.astype("f8"), dose.astype("f8"))
            assert np.allclose(exp[ii], ref, atol=2e-6), np.max(abs(exp[ii] - ref))
            self.expo = t(exp.reshape(self.n, 3, -1), self.dev)
        if self.name == "CellGemma":
            h = self.cg["hidden"][tr].flatten(0, 1)
            sig, mu = torch.std_mean(h, dim=0, unbiased=False)
            self.cent = (mu, torch.clamp(sig, min=0.001))

    def output(self, raw, ix):
        return raw if self.integrated else raw + self.prior[self.c[ix]]


class LPM(nn.Module):
    # Equivalent to the Chem-PerturBridge LPM multiout path for a single compound with frozen perturbation vector.
    def __init__(self, d):
        super().__init__()
        width = 1024
        self.ds = nn.Embedding(2, width)
        self.cell = nn.Embedding(2, width)
        self.ld = nn.Linear(1, width)
        self.tm = nn.Linear(1, width)
        self.pred = nn.Sequential(
            nn.Linear(width * 5, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, G),
        )
        for m in self.pred.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, d, ix):
        c = d.c[ix]
        v = torch.cat([self.ds(c), self.cell(c), d.x[ix]], dim=-1)
        x = torch.cat(
            [
                v[:, None].expand(-1, 3, -1),
                self.ld(torch.log10(d.z[ix]).unsqueeze(-1)),
                self.tm(d.hours[ix, None, None].expand(-1, 3, -1)),
            ],
            dim=-1,
        )
        return self.pred(x)


class CachedChem(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.out_dim = 768

    def forward(self, data, device=None):
        return data


class Operator(nn.Module):
    def __init__(self, d):
        super().__init__()
        from expo_setup import expo_cfg, ExPOModel

        with patch("expo.models.expo_model.ChemBERTaEncoder", CachedChem):
            self.net = ExPOModel(2, 66, expo_cfg(), n_genes=G)

    def forward(self, d, ix):
        ctx = d.c[ix].repeat_interleave(3)
        return self.net(
            d.x[ix].repeat_interleave(3, 0), ctx, d.expo[ix].flatten(0, 1), d.basal[ctx]
        )["mean"].reshape(-1, 3, G)


class CPA(nn.Module):
    def __init__(self, d):
        super().__init__()
        sys.path.insert(0, str(MS / "cache_models/chemCPA/chemCPA"))
        from model import ComPert

        hp = dict(
            dim=256,
            autoencoder_width=512,
            autoencoder_depth=4,
            dosers_width=64,
            dosers_depth=2,
            adversary_depth=3,
            adversary_width=128,
            embedding_encoder_width=512,
            embedding_encoder_depth=0,
        )
        # The drug lookup is the immutable structure embedding, never a fitted identity table.
        self.net = ComPert(
            G,
            N,
            [2],
            device=d.dev,
            doser_type="amortized",
            hparams=hp,
            use_drugs_idx=True,
            drug_embeddings=d.emb,
        )
        self.net.adversary_drugs = None
        self.net.adversary_covariates = None
        del self.net.drug_embeddings
        object.__setattr__(self.net, "drug_embeddings", d.emb)

    def forward(self, d, ix):
        ctx = d.c[ix].repeat_interleave(3)
        z = self.net.predict(
            d.basal[ctx],
            drugs_idx=d.mi[ix].repeat_interleave(3),
            dosages=d.z[ix].flatten(),
            covariates=[d.nc[ctx]],
        )[0][:, :G]
        return z.reshape(-1, 3, G)


class Integrated(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.corr = nn.Sequential(nn.Linear(G, 32), nn.ReLU(), nn.Linear(32, G))
        nn.init.zeros_(self.corr[-1].weight)
        nn.init.zeros_(self.corr[-1].bias)

    def forward(self, d, ix):
        x = d.x[ix]
        return x + self.corr(x)


class CellReadout(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(5120, 192), nn.GELU(), nn.Dropout(0.1), nn.Linear(192, G)
        )

    def decode(self, d, hidden):
        h = (hidden - d.cent[0]) / d.cent[1]
        return self.decoder(h.clamp(-8, 8).flatten(-2))

    def forward(self, d, ix):
        return self.decode(d, d.cg["hidden"][ix])


def make(d):
    net = {
        "ExPO": Operator,
        "LPM": LPM,
        "LPMscaled": LPM,
        "chemCPA": CPA,
        "CellGemma": CellReadout,
    }.get(d.name, Integrated)(d)
    return net.to(d.dev)
