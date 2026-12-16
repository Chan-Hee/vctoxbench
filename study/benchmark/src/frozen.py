"""Run the locked PRnet and Perturbed-GE-LDM releases, without assay labels or exposed RNA."""

import os, sys, time, argparse, hashlib, json

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)
from pathlib import Path
from unittest.mock import patch
import numpy as np, pandas as pd, torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

W = Path(__file__).resolve().parents[1]
pr = Path(os.environ["PR"])
ms = Path(os.environ["MS"])
audit = ms / "analysis/models_audit"
C = ms / "cache_inputs"
sys.path.append(str(ms / "analysis"))
from assemble import sha
from pack_profiles import reduce_rows

data = pd.read_table(audit / "vehicle_primary.tsv")
alt = pd.read_table(audit / "vehicle_sensitivity.tsv")
genes = pd.read_table(audit / "landmark_order.tsv")
keep = data.both_observed.to_numpy()
assert len(data) == 978 and keep.sum() == 969 and genes.same_hgnc_identity.all()
assert list(data.hgnc_id) == list(genes.hgnc_id) == list(alt.hgnc_id)
assets = pd.read_table(audit / "artifacts.tsv")
for r in assets[assets.model.isin(["PRnet", "Perturbed-GE-LDM"])].itertuples():
    part = pr / Path(r.path).expanduser()
    assert sha(part) == r.sha256, r.path
meta = json.loads((ms / "analysis/checks/preflight.json").read_text())
for file, h in meta["fingerprints"].items():
    assert sha(ms / "analysis" / file) == h
dev = "cuda"
torch.set_num_threads(1)
torch.manual_seed(20261214)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def load(p):
    return torch.load(pr / "models" / p, map_location="cpu", weights_only=True)


sys.path.insert(0, str(pr / "models/PRnet"))
from models.PRnet import PRnet

net = (
    PRnet(
        None,
        x_dimension=978,
        hidden_layer_sizes=[128],
        z_dimension=64,
        adaptor_layer_sizes=[128],
        comb_dimension=64,
        comb_num=1,
        drug_dimension=1024,
        dr_rate=0.05,
    )
    .get_PGM()
    .eval()
)
net.load_state_dict(load("PRnet/checkpoint/lincs_best_epoch_all.pt"), strict=True)
net.to(dev)
fp = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=1024,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)
sys.path.insert(0, str(pr / "models/Perturbed-GE-LDM"))
from transformers import AutoModel, AutoTokenizer
from src.models.diffusion import LatentDiffusionModel
from src.models.vae import GE_VAE

rev = "7b12d946c181a37f6012b9dc3b002275de070314"


def pinned(fn):
    def local(*args, **kwargs):
        assert args[0] == "ibm/MoLFormer-XL-both-10pct"
        return fn(*args, **kwargs, revision=rev, local_files_only=True)

    return local


from pandas.core.indexes.base import _new_Index, Index
import _codecs

torch.serialization.add_safe_globals(
    [
        _codecs.encode,
        argparse.Namespace,
        _new_Index,
        Index,
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        np.core.multiarray.scalar,
        type(np.dtype("O")),
        type(np.dtype("uint32")),
        type(np.dtype("float64")),
        type(np.dtype("int64")),
        type(np.dtype("int32")),
    ]
)
st = load("Perturbed-GE-LDM/checkpoints/ldm/best_ldm.pt")
assert (
    list(st["args"].adata_var_names) == list(genes.ldm_gene_symbol)
    and st.get("data_scaler") is None
)
args = st["args"]
args.device = torch.device(dev)
with (
    patch.object(AutoModel, "from_pretrained", side_effect=pinned(AutoModel.from_pretrained)),
    patch.object(
        AutoTokenizer, "from_pretrained", side_effect=pinned(AutoTokenizer.from_pretrained)
    ),
):
    ldm = LatentDiffusionModel(args)
ldm.load_state_dict(
    {k.removeprefix("module."): v for k, v in st["state_dict"].items()}, strict=True
)
ldm.eval().to(dev)
vae = GE_VAE(input_dim=978, latent_dim=256)
vae.load_state_dict(load("Perturbed-GE-LDM/checkpoints/vae/best_vae.pt")["vae"], strict=True)
vae.eval().to(dev)


def store(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(".tmp" + str(os.getpid()) + ".npz")
    np.savez(t, **kwargs)
    t.replace(path)


@torch.inference_mode()
def embeddings():
    # The compound index and SMILES include all label-eligible and RNA-only parents.
    molecules = pd.read_table(ms / "analysis/panel/compounds.tsv", usecols=["parent_key", "smiles"])
    ids = molecules.parent_key.to_numpy(str)
    smiles = molecules.smiles.tolist()
    p = W / "profiles/encoders.npz"
    if p.exists():
        with np.load(p) as t:
            assert np.array_equal(ids, t["ids"]) and np.array_equal(smiles, t["smiles"])
            return (
                pd.Index(ids),
                torch.tensor(t["ffp"], dtype=torch.float, device=dev),
                torch.tensor(t["molformer"], device=dev),
            )
    ffp = np.stack([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles])
    toks = []
    unknown = []
    exact = []
    e = []
    for j in range(0, len(smiles), 96):
        s = smiles[j : j + 96]
        a = ldm.tokenizer(s, padding=True, return_tensors="pt", truncation=False)
        toks.extend(a.attention_mask.sum(1).tolist())
        unknown.extend((a.input_ids == ldm.tokenizer.unk_token_id).sum(1).tolist())
        exact.extend([("".join(ldm.tokenizer.tokenize(z)) == z) for z in s])
        em = ldm.molformer(**a.to(dev)).pooler_output
        e.append(em.float().cpu().numpy())
    e = np.concatenate(e, axis=0)
    assert np.isfinite(e).all() and e.shape == (len(ids), 768)
    print(
        "MoLFormer",
        e.shape,
        max(toks),
        "tokenizer max",
        ldm.tokenizer.model_max_length,
        ldm.molformer.config.max_position_embeddings,
        "unknown",
        int(sum(np.array(unknown) > 0)),
        "nonidentical",
        int(sum(~np.array(exact))),
        flush=True,
    )
    store(
        p,
        ids=ids,
        smiles=np.array(smiles),
        ffp=ffp,
        molformer=e,
        n_tokens=toks,
        unknown_tokens=unknown,
        exact=exact,
    )
    return (
        pd.Index(ids),
        torch.tensor(ffp, dtype=torch.float, device=dev),
        torch.tensor(e, device=dev),
    )


def noise(seeds, shape):
    g = torch.Generator("cpu")
    return torch.stack([torch.randn(shape, generator=g.manual_seed(int(k))) for k in seeds]).to(dev)


@torch.inference_mode()
def gen(model, basal, cell, conc, time_h, ss, feat, seeds, draws=8):
    n = len(ss)
    basal_tensor = torch.tensor(basal, dtype=torch.float, device=dev)
    if basal_tensor.ndim == 1:
        x = basal_tensor.repeat(n * draws, 1)
    else:
        assert basal_tensor.shape == (n, 978)
        x = basal_tensor.repeat_interleave(draws, 0)
    ds = torch.tensor(conc, dtype=torch.float, device=dev).repeat_interleave(draws).view(-1, 1)
    emb = feat.repeat_interleave(draws, dim=0)
    sample_seeds = (seeds[:, None] + np.arange(draws)).flatten()
    if model == "PRnet":
        z = net(x, emb * torch.log10(ds + 1), noise(sample_seeds, (10,)))[:, :978]
    else:
        hours = torch.full_like(ds, float(time_h))
        # Use the released sample() and decoder. Supply one independent CPU RNG stream per draw.
        r = noise(sample_seeds, (51, 256)).transpose(0, 1).contiguous()
        seq = iter(r.unbind(0))

        def normal(*args, **kw):
            t = next(seq)
            assert tuple(t.shape) == args
            return t

        def normal_like(target, *args, **kw):
            t = next(seq)
            assert t.shape == target.shape
            return t

        with patch.object(torch, "randn", normal), patch.object(torch, "randn_like", normal_like):
            z = ldm.sample(
                [cell] * len(x),
                x,
                np.repeat(ss, draws).tolist(),
                ds,
                hours,
                len(x),
                n_steps=50,
                mol_emb_cached=emb,
            )[0]
        assert next(seq, None) is None
        z = vae.decode(z)
    y = (z - x).view(n, draws, 978)
    assert torch.isfinite(y).all()
    return y.mean(1).float().cpu().numpy(), y[:, : draws // 2].mean(1).float().cpu().numpy()


def predict(cell, scope, model, ids, enc, variant="main", input_path=None, levels=(4, 6, 8)):
    path = C / (scope + "_" + cell + ".tsv") if input_path is None else Path(input_path)
    if input_path is None:
        assert sha(path) == next(a["sha256"] for a in meta["requests"] if a["file"] == path.name)
    df = pd.read_table(path)
    kind = "PRnet" if model == "PRnet" else "LDM"
    d = alt if variant == "basal" else data
    prefix = scope + "_" + cell + "_" + model
    out = W / "profiles" / variant / (prefix + ".npz")
    if out.exists():
        return
    seeds = df.seed.to_numpy() + (10**7 if variant == "repeat" else 0)
    assert len(set(seeds)) == len(seeds) and np.diff(seeds).min() >= 8
    ix = ids.get_indexer(df.parent_key)
    assert ix.min() >= 0
    b = d[cell + "_" + kind].to_numpy()
    assert df.exposure_h.nunique() == 1 and df.cell.eq(cell).all()
    start = time.time()
    chunk = 256

    def piece(sl):
        x = df.iloc[sl]
        return gen(
            model,
            b,
            cell,
            x.dose_uM.values,
            x.exposure_h.iloc[0],
            x.smiles.tolist(),
            enc[ix[sl]],
            seeds[sl],
        )

    arr = []
    half = []
    for j in range(0, len(df), chunk):
        y, tmp = piece(slice(j, j + chunk))
        if j == 0:
            repeat, _ = piece(slice(j, j + chunk))
            assert np.array_equal(y, repeat), np.abs(y - repeat).max()
            print(variant, prefix, len(df), y.shape, "repeat OK", flush=True)
        arr.append(y)
        half.append(tmp[:, keep])
        if j and j % (chunk * 20) == 0:
            print("done", j, round(time.time() - start, 1), flush=True)
    arr = np.concatenate(arr)
    labels, z = reduce_rows(df, arr[:, keep], levels)
    _, z4 = reduce_rows(df, np.concatenate(half), levels)
    assert np.isfinite(z).all() and not np.array_equal(z[:, 0], z[:, -1])
    store(
        W / "profiles" / variant / "rows" / (prefix + ".npz"),
        model=model,
        context=cell,
        scope=scope,
        seed=seeds,
        delta=arr,
        genes=data.gene_symbol.to_numpy(str),
        request_sha256=sha(path),
        draws=8,
        frozen_external=True,
    )
    store(
        out,
        model=model,
        context=cell,
        scope=scope,
        ids=labels,
        genes=data.gene_symbol.to_numpy(str)[keep],
        levels=levels,
        delta=z,
        delta4=z4,
        request_sha256=sha(path),
        draws=8,
        frozen_external=True,
    )
    print("saved", out.name, z.shape, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    names, ffp, mf = embeddings()
    if "external" in sys.argv:
        for model, enc in [("PRnet", ffp), ("Perturbed-GE-LDM", mf)]:
            predict(
                "MCF7", "low", model, names, enc, input_path=W / "raw/low_MCF7.tsv", levels=(4, 6)
            )
    else:
        for variant, scope in [
            ("main", "matched"),
            ("main", "screening"),
            ("repeat", "matched"),
            ("basal", "matched"),
        ]:
            for cell in ["HepaRG", "MCF7"]:
                for model, enc in [("PRnet", ffp), ("Perturbed-GE-LDM", mf)]:
                    predict(cell, scope, model, names, enc, variant=variant)
