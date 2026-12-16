"""Offline model and public pretraining metadata audit. Does not call any predictor."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
from rdkit import rdBase
from prep_panel import identity, scaffold

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
GEMMA = "models/cellgemma_20261202"
MOL_REV = "7b12d946c181a37f6012b9dc3b002275de070314"
GEMMA_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
PN_REV = "838b40f02a8bde7cecca0d2450833b2cf8aaedd1"
ADD = "models/additional_20261201"
ADD_OUT = "outputs/additional_models_20261201"


def require(condition, what):
    if not condition:
        raise ValueError(what)


def local(path, root):
    # Preserve virtualenv and HF snapshot names rather than following symlinks.
    p = Path(os.path.abspath(path))
    if p.is_relative_to(root):
        return p.relative_to(root).as_posix()
    if p.is_relative_to(Path.home()):
        return "~/" + p.relative_to(Path.home()).as_posix()
    return str(p)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def put(df, out, name):
    df.to_csv(out / (name + ".tsv"), sep="\t", index=False, lineterminator="\n")


def overlap(root, out, panel):
    """Match only development IDs and structure metadata. No outcomes used."""
    meta = [
        "parent_key",
        "scaffold_key",
        "HepaRG",
        "MCF7",
        "both",
        "either",
        "screening",
        "any_primary",
    ]
    x = pd.read_csv(panel, sep="\t", usecols=meta)[meta]
    require(
        x.parent_key.is_unique and not x.isna().any().any(), "Incomplete or duplicate panel keys"
    )
    refs = {}
    audit = {}
    key_cache = {}

    def transform(smi):
        if smi not in key_cache:
            k, standardized = identity(smi)
            key_cache[smi] = k, scaffold(standardized, k) if k else None
        return key_cache[smi]

    with rdBase.BlockLogs():
        for model in ("PRnet", "LDM"):
            f = root / f"outputs/models/{model}_training_structures.tsv"
            tab = pd.read_csv(
                f,
                sep="\t",
                dtype=str,
                keep_default_na=False,
                usecols=["smiles", "in_training_split", "connectivity_key"],
            )
            require(
                tab.in_training_split.isin(["True", "False"]).all(), f"Invalid split flag in {f}"
            )
            active = tab.loc[tab.in_training_split.eq("True")].copy()
            require(len(active) > 0, f"No pretraining records in {f}")
            mapped = pd.DataFrame(
                [transform(s) for s in active.smiles],
                index=active.index,
                columns=["parent_key", "scaffold_key"],
            )
            refs[model] = mapped.dropna()
            audit[model] = dict(
                source=local(f, root),
                sha256=sha(f),
                listed_rows=len(tab),
                train_rows=len(active),
                unmapped=int(mapped.parent_key.isna().sum()),
                recomputed_id_differences=int((mapped.parent_key != active.connectivity_key).sum()),
                unique_parents=mapped.parent_key.nunique(),
                unique_scaffolds=mapped.scaffold_key.nunique(),
            )
    flags = []
    for tag, m in refs.items():
        for level in ["parent", "scaffold"]:
            k = level + "_key"
            flag = tag + "_" + level
            x[flag] = x[k].isin(m[k]).astype("uint8")
            flags.append(flag)
    for level in ["parent", "scaffold"]:
        flag = "union_" + level
        x[flag] = x[[f"{m}_{level}" for m in refs]].max(axis=1)
        flags.append(flag)
    x["union_parent_or_scaffold"] = x[flags].max(axis=1)
    flags.append("union_parent_or_scaffold")
    put(x, out, "pretraining")
    masks = {"all": x.parent_key.notna(), **{k: x[k].eq(1) for k in meta[2:]}}
    masks.update({k + "_primary": masks[k] & masks["any_primary"] for k in meta[2:-1]})
    counts = []
    for group, mask in masks.items():
        counts.append(dict(group=group, n=int(mask.sum()), **x.loc[mask, flags].sum().to_dict()))
    put(pd.DataFrame(counts), out, "pretraining_counts")
    return dict(
        sources=audit,
        panel=local(panel, root),
        panel_sha256=sha(panel),
        n_panel=len(x),
        pretraining_overlap_available_for=["PRnet", "Perturbed-GE-LDM"],
        interpretation="Reference-list membership only. Other model overlaps are unknown.",
    )


def landmarks(root, out, rna):
    cross = root / "outputs/models/gene_order_crosswalk.tsv"
    bridge = root / GEMMA / "helpers/l1000_bridge.json"
    tokenizer = root / GEMMA / "checkpoint/tokenizer.json"
    wave = root / ADD_OUT / "WAVE/gene_order.tsv"
    pn = root / ADD_OUT / "PerturbNet/native_gene_order.tsv"
    tab = pd.read_csv(cross, sep="\t").sort_values("model_gene_index")
    indices = list(range(978))
    require(
        tab.model_gene_index.to_list() == indices and tab.same_hgnc_identity.eq(True).all(),
        "Unresolved PRnet/LDM order",
    )
    genes = tab.prnet_gene_symbol.to_list()
    b = json.loads(bridge.read_text())
    require(b["canonical_genes"] == genes, "CellGemma bridge order differs from PRnet")
    tab["cellgemma_token"] = b["canonical_prompt_genes"]
    vocab = {v["content"] for v in json.loads(tokenizer.read_text())["added_tokens"]}
    require(
        tab.cellgemma_token.isin(vocab).all() and tab.cellgemma_token.is_unique, "Token mismatch"
    )
    tab["missing_external_mean"] = tab.prnet_gene_symbol.isin(
        [a["canonical_gene"] for a in b["canonical_missing_source_mean"]]
    )
    for path, canonical, native, name in [
        (wave, "canonical_position", "wave_position", "wave_index"),
        (pn, "canonical_column", "native_column", "perturbnet_index"),
    ]:
        order = pd.read_csv(path, sep="\t").sort_values(canonical)
        require(
            order[canonical].to_list() == indices
            and sorted(order[native]) == indices
            and order.gene_symbol.to_list() == genes,
            f"Non-bijective mapping for {name}",
        )
        tab[name] = order[native].to_list()
    observed = pd.read_csv(rna, sep="\t").sort_values("model_gene_index")
    require(
        observed.model_gene_index.to_list() == indices and observed.gene_symbol.to_list() == genes,
        "Observed landmark order mismatch",
    )
    require(
        observed.both_observed.equals(observed.HepaRG_observed & observed.MCF7_observed),
        "Inconsistent landmark mask",
    )
    tab = tab.merge(
        observed[
            ["model_gene_index", "hgnc_id", "HepaRG_observed", "MCF7_observed", "both_observed"]
        ],
        how="left",
        on="model_gene_index",
        validate="1:1",
    )
    put(tab, out, "landmark_order")
    return dict(
        input_sha256={local(f, root): sha(f) for f in [cross, bridge, tokenizer, wave, pn, rna]},
        n_canonical=len(tab),
        n_gemma_tokens=tab.cellgemma_token.nunique(),
        gemma_missing_external_mean=int(tab.missing_external_mean.sum()),
        observed={k: int(tab[k + "_observed"].sum()) for k in ["HepaRG", "MCF7", "both"]},
    )


REPOS = [
    (
        "PRnet",
        "models/PRnet",
        "Perturbation-Response-Prediction/PRnet",
        "f19174bde3ed2633f54c7831799cc38c4ffc7a0d",
        ["models/PRnet.py", "data/_utils.py"],
    ),
    (
        "Perturbed-GE-LDM",
        "models/Perturbed-GE-LDM",
        "bmil-jnu/Perturbed-GE-LDM",
        "7814c21437b9ecfe82aa21c68ad4e3da5a622a04",
        ["src/models/factory.py", "src/models/diffusion.py"],
    ),
    (
        "WAVE",
        ADD + "/WAVE",
        "ZJUFanLab/WAVE",
        "e27e453beb48d0ff912585060b5a09cb04335262",
        ["wave/model.py"],
    ),
    (
        "PerturbNet",
        ADD + "/PerturbNet",
        "welch-lab/PerturbNet",
        "e1375b2ca71c87d5b7277c45648ed06fe335a38d",
        ["perturbnet/net2net/modules/flow/flatflow.py", "perturbnet/chemicalvae/chemicalVAE.py"],
    ),
    (
        "TranSiGen",
        "models/additional_v4/TranSiGen",
        "myzhengSIMM/TranSiGen",
        "e7582e7794f13d4dfddfb15e95e3ba7cd24bc07a",
        ["src/model.py", "src/prediction.py"],
    ),
    (
        "ExPO",
        None,
        "MLBC-lab/ExPO",
        "7e88cbae17b44397ff7d75983475334b40488d65",
        ["expo/models/expo_model.py"],
    ),
    (
        "chemCPA",
        None,
        "theislab/chemCPA",
        "96f49a7ff85d1cc7058291c4e87178afae7fab6e",
        ["chemCPA/model.py"],
    ),
]


def command(*args, env=None, timeout=30):
    try:
        return subprocess.run(
            [str(arg) for arg in args],
            env=env,
            capture_output=True,
            check=True,
            text=True,
            timeout=timeout,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return ""


def artifacts(root, out, cache, full_hash):
    """No directory discovery, weights deserialization, repository imports or downloads."""
    sources, records = [], []

    def add(model, role, path, ref=""):
        p = root / path
        exists = p.is_file()
        size = p.stat().st_size if exists else 0
        hashed = exists and (size < 16 << 20 or full_hash)
        observed = sha(p) if hashed else ""
        state = (
            "missing"
            if not size
            else "present_size_only"
            if not hashed
            else "hashed"
            if not ref
            else "matches_manifest"
            if observed == ref
            else "digest_mismatch"
        )
        records.append(
            dict(
                model=model,
                role=role,
                path=local(p, root),
                bytes=size,
                sha256=observed,
                reference_sha256=ref,
                status=state,
            )
        )

    def repo(name, path, url, expected, actual, verification):
        sources.append(
            dict(
                model=name,
                path=local(path, root),
                upstream=url,
                pinned_revision=expected,
                observed_revision=actual,
                verification=verification,
                revision_matches=bool(actual and expected == actual),
            )
        )

    for name, rel, url, expected, code in REPOS:
        base = root / rel if rel else cache / name
        commit = command("git", "-C", base, "rev-parse", "HEAD") if (base / ".git").exists() else ""
        repo(name, base, "https://github.com/" + url, expected, commit, "git HEAD")
        for f in code:
            add(name, "source", base / f)

    for name, path in [
        ("PRnet", "models/PRnet/checkpoint/lincs_best_epoch_all.pt"),
        ("Perturbed-GE-LDM", "models/Perturbed-GE-LDM/checkpoints/ldm/best_ldm.pt"),
        ("Perturbed-GE-LDM", "models/Perturbed-GE-LDM/checkpoints/vae/best_vae.pt"),
        ("WAVE", ADD + "/WAVE/release/best_model.pth"),
        (
            "TranSiGen",
            "models/additional_v4/TranSiGen/results/trained_models_164_cell_smiles_split/"
            "364039/feature_KPGT_init_pretrain_shRNA/best_model.pt",
        ),
    ]:
        add(name, "base_weight", path)
    mr = (
        Path.home()
        / ".cache/huggingface/hub/models--ibm--MoLFormer-XL-both-10pct/snapshots"
        / MOL_REV
    )
    repo(
        "MoLFormer",
        mr,
        "https://huggingface.co/ibm/MoLFormer-XL-both-10pct",
        MOL_REV,
        mr.name if mr.is_dir() else "",
        "snapshot path only",
    )
    for f in [
        "config.json",
        "configuration_molformer.py",
        "modeling_molformer.py",
        "tokenization_molformer.py",
        "tokenization_molformer_fast.py",
        "vocab.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
        "special_tokens_map.json",
    ]:
        add("Perturbed-GE-LDM", "MoLFormer", mr / f)

    manifest = root / "outputs/cellgemma_20261202/download_manifest.json"
    gm = json.loads(manifest.read_text())
    repo(
        "CellGemma",
        root / GEMMA / "checkpoint",
        "https://huggingface.co/google/cellgemma-e4b",
        GEMMA_REV,
        gm["revision"],
        "local download manifest",
    )
    files = {item["name"]: item["sha256"] for item in gm["files"]}
    for f in [
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        *[f"model-0000{n}-of-00003.safetensors" for n in (1, 2, 3)],
    ]:
        add(
            "CellGemma",
            "base_weight" if f.endswith("safetensors") else "config",
            root / GEMMA / "checkpoint" / f,
            files[f],
        )
    for f in ["decoders/l1000/model.safetensors", "inference.md", "l1000_bridge.json"]:
        add("CellGemma", "auxiliary", root / GEMMA / "helpers" / f)

    manifest = root / ADD_OUT / "PerturbNet/provenance.json"
    pm = json.loads(manifest.read_text())
    repo(
        "PerturbNet assets",
        root / ADD / "PerturbNet/assets",
        "https://huggingface.co/cyclopeta/PerturbNet_reproduce",
        PN_REV,
        pm["hf_commit"],
        "local provenance file",
    )
    files = {Path(item["path"]).name: item for item in pm["assets"]}
    for f in ["model_params_525.pt", "std.npy", "mu.npy"]:
        add(
            "PerturbNet",
            "ChemicalVAE",
            root / ADD / "PerturbNet/assets/pretrained_model/chemicalVAE" / f,
            files[f]["sha256"],
        )
    add("PerturbNet", "local conversion", root / ADD_OUT / "PerturbNet/official_tf_weights.npz")
    # Public cINN provenance only. Never traverse the partition containing the binary.
    records.append(
        dict(
            model="PerturbNet",
            role="cINN",
            path=local(manifest, root) + "#model_params.pt",
            bytes="",
            sha256="",
            reference_sha256=files["model_params.pt"]["sha256"],
            status="manifest_only",
        )
    )
    put(pd.DataFrame(sources), out, "revisions")
    put(pd.DataFrame(records), out, "artifacts")
    return dict(
        revision_alerts=[a["model"] for a in sources if not a["revision_matches"]],
        artifact_alerts=[
            a["path"] for a in records if a["status"] in ["digest_mismatch", "missing"]
        ],
        hashed=sum(bool(a["sha256"]) for a in records),
        bytes_hashed=sum(a["bytes"] for a in records if a["sha256"]),
    )


PROBES = {
    "qsar": "from rdkit import Chem; from sklearn import svm,ensemble,linear_model,neighbors",
    "bench": "from chemprop import nn,models,featurizers; import torch; from chemprop.nn import BondMessagePassing",
    "lincs": "import torch,scanpy,anndata,transformers; from rdkit import Chem",
    "gemma": "import torch,safetensors; from transformers import AutoTokenizer,Gemma4ForCausalLM",
    "pnet": "import torch,scvi",
}

METADATA = """
from importlib import metadata
import json, sys
packages = ['torch','transformers','pytorch-lightning','chemprop','rdkit','scikit-learn','numpy','pandas',
            'scipy','scanpy','anndata','peft','safetensors','scvi-tools','lightning','tokenizers','accelerate']
v = {'python_version':sys.version.split()[0]}
for pkg in packages:
    try:
        v[pkg] = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        v[pkg] = ''
print(json.dumps(v))
"""


def runtimes(root, out, bench, probe):
    py = dict(
        qsar=root / ".venv/bin/python",
        bench=bench,
        lincs=root / "models/.venv/bin/python",
        gemma=root / GEMMA / "runtime/bin/python",
        pnet=Path.home() / "miniconda3/envs/ivc-perturbnet/bin/python",
    )
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    }
    env.pop("LD_LIBRARY_PATH", None)
    rows = []
    for name, exe in py.items():
        versions = command(exe, "-I", "-B", "-c", METADATA, env=env) if exe.is_file() else ""
        status = "skipped" if versions else "unavailable"
        if probe and versions:
            message = command(
                exe, "-I", "-B", "-c", PROBES[name] + '; print("probe_ok")', env=env, timeout=90
            )
            status = "passed" if message.endswith("probe_ok") else "failed"
        rows.append(
            dict(
                runtime=name,
                executable=local(exe, root),
                import_status=status,
                import_probe=PROBES[name],
                **(json.loads(versions) if versions else {}),
            )
        )
    put(pd.DataFrame(rows), out, "runtimes")
    return {r["runtime"]: r["import_status"] for r in rows}


def matrix(out, protocol):
    # 'dose' and 'time' describe explicit model inputs, not biological validation.
    cols = [
        "model",
        "runtime",
        "local_material",
        "api",
        "input",
        "dose",
        "time",
        "output",
        "HepaRG",
        "MCF7",
        "condition",
        "source",
    ]
    rows = [
        [
            "QSAR",
            "bench",
            "library",
            "sklearn.linear_model, neighbors, svm, ensemble",
            "Parent Morgan fingerprints",
            "none",
            "none",
            "Binary assay score",
            "applicable",
            "applicable",
            "One structure per parent, context defines the comparison set.",
            "https://scikit-learn.org/",
        ],
        [
            "Chemprop",
            "bench",
            "library",
            "chemprop.nn.BondMessagePassing + MeanAggregation",
            "Parent SMILES molecular graph",
            "none",
            "none",
            "Binary assay score",
            "applicable",
            "applicable",
            "Initialize in each split. A common optimization loop trains the graph classifier.",
            "https://doi.org/10.1021/acs.jcim.3c01250",
        ],
        [
            "PRnet",
            "lincs",
            "source + base checkpoint",
            "PRnet.get_PGM().forward(x,c,n)",
            "LINCS-scaled basal, feature Morgan radius 2 / 1024 bits, Gaussian noise",
            "log10(1+uM)",
            "none",
            "978 post-treatment means plus variance channels",
            "dose only",
            "dose only",
            "Cell context from basal profile. No duration input.",
            "https://doi.org/10.5281/zenodo.14230870",
        ],
        [
            "Perturbed-GE-LDM",
            "lincs",
            "source + LDM + VAE + MoLFormer",
            "LatentDiffusionModel.sample(...)[0] then vae.decode",
            "LINCS basal, SMILES or cached 768-dimensional MoLFormer embeddings",
            "uM",
            "h",
            "978 decoded post-treatment levels",
            "dose and time",
            "dose and time",
            "Cell string is metadata. Basal profile carries the biological context.",
            "https://drive.google.com/file/d/1MBQi7eMlwe7ZICKxLw6aiF1G8KQQlFv6/view",
        ],
        [
            "CellGemma",
            "gemma",
            "base shards + tokenizer + auxiliary L1000 decoder",
            "Gemma4ForCausalLM.generate, parse signed tokens, decoder",
            "SMILES, cell, concentration, top control and global-prior genes",
            "prompt uM",
            "none",
            "Signed residual gene ranks relative to a mean-shift prior",
            "decoder required",
            "decoder required",
            "Fold-specific prior and validated decoding required for a total response.",
            "https://huggingface.co/google/cellgemma-e4b",
        ],
        [
            "WAVE",
            "lincs",
            "source + base checkpoint",
            "WAVE.forward(gene_expr,drug_fp)",
            "Basal vector, Morgan radius 2 / 2048 bits",
            "none",
            "none",
            "978 predicted levels and latent quantities",
            "fixed exposure",
            "exposure mismatch",
            "Derive delta from post minus input. Never replicate as a dose series.",
            "https://doi.org/10.6084/m9.figshare.29650832.v3",
        ],
        [
            "PerturbNet",
            "pnet",
            "source + chemical VAE + conversion + cINN manifest",
            "ConditionalFlatCouplingFlow + chemicalVAE + converted expression model",
            "Constrained SMILES, context, latent draws",
            "none",
            "none",
            "LINCS expression distribution",
            "condition agnostic",
            "condition agnostic",
            "Verify chemical alphabet, length and context transfer before comparison.",
            "https://huggingface.co/cyclopeta/PerturbNet_reproduce",
        ],
        [
            "TranSiGen",
            "unverified",
            "source + KPGT-dependent checkpoint",
            "TranSiGen.predict_profile_for_x1(loader)",
            "Basal MODZ, precomputed KPGT features",
            "none",
            "none",
            "978 expression profile",
            "feature pipeline needed",
            "feature pipeline and timing mismatch",
            "New-parent KPGT coverage and cell transfer unverified. No free dose or time input.",
            "https://github.com/myzhengSIMM/TranSiGen",
        ],
        [
            "ExPO",
            "unverified",
            "source only",
            "ExPOModel.forward(smiles,cell_indices,exposure_feats,basal_expression,device)",
            "SMILES, learned cell ID, Fourier dose-time features, optional basal expression",
            "continuous",
            "continuous",
            "Mean gene expression, optional uncertainty",
            "requires fitted context",
            "checkpoint unverified",
            "No weights staged here. Train context embeddings within training partitions.",
            "https://github.com/MLBC-lab/ExPO",
        ],
        [
            "chemCPA",
            "unverified",
            "source only",
            "ComPert.predict(genes,drugs,drugs_idx,dosages,covariates,...)",
            "Basal expression, chemical embedding, dose, context covariates",
            "dosage",
            "none",
            "Gene-wise distribution parameters",
            "context transfer unverified",
            "context transfer unverified",
            "Weight release linked upstream. Need to align gene space, chemical encoder and learned contexts.",
            "https://zenodo.org/records/24660655",
        ],
    ]
    frame = pd.DataFrame(rows, columns=cols)
    for cell, settings in protocol["settings"].items():
        frame.rename(columns={cell: f"{cell}_{settings['hours']}h"}, inplace=True)
    put(frame, out, "interfaces")


def tier_overlap(out, tiers):
    """Report all three-tier completeness separately from source-panel presence."""
    flags = pd.read_csv(out / "pretraining.tsv", sep="\t")
    t = pd.read_csv(tiers, sep="\t")
    require(set(t.parent_key) == set(flags.parent_key), "Inconsistent tier and panel membership")
    groups = ["HepaRG", "MCF7", "both", "either", "screening"]
    joined = flags.merge(
        t[["parent_key", "outer_fold", *groups]],
        on="parent_key",
        suffixes=("_panel", ""),
        validate="1:1",
    )
    require(
        all((joined[k] <= joined[k + "_panel"]).all() for k in groups), "Invalid tier inclusion"
    )
    require(
        joined.screening.equals(joined.screening_panel),
        "Unmatched rows cannot become screening rows",
    )
    put(joined, out, "pretraining_by_tier")
    counts = []
    cols = [k for k in flags.columns if k.startswith(("PRnet_", "LDM_", "union_"))]
    for k in groups:
        for primary in [False, True]:
            keep = joined[k].eq(1)
            if primary:
                keep &= joined.any_primary.eq(1)
            subset = joined.loc[keep]
            counts.append(
                dict(
                    group=k + ("_primary" if primary else ""),
                    n=len(subset),
                    **subset[cols].sum().to_dict(),
                    neither_parent_nor_scaffold=int(subset.union_parent_or_scaffold.eq(0).sum()),
                )
            )
    put(pd.DataFrame(counts), out, "pretraining_tier_counts")
    return {"tier_sha256": sha(tiers), "linked": len(joined)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("--out", type=Path, default=HERE / "models_audit")
    p.add_argument("--cache", type=Path, default=HERE.parent / "cache_models")
    p.add_argument("--bench", type=Path, default=HERE.parent / "runtime/bench/bin/python")
    p.add_argument(
        "--sha256",
        action="store_true",
        help="Also read larger artifacts as raw bytes (about 16 GB).",
    )
    p.add_argument(
        "--probe", action="store_true", help="Probe library imports in isolated subprocesses."
    )
    opt = p.parse_args()
    root, out = opt.project.resolve(), opt.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protocol = HERE / "protocol.json"
    spec = json.loads(protocol.read_text())
    summary = dict(
        protocol_sha256=sha(protocol),
        settings=spec["settings"],
        script_sha256=sha(Path(__file__)),
        rdkit=rdBase.rdkitVersion,
        pandas=pd.__version__,
        inference_run=False,
        training_run=False,
    )
    matrix(out, spec)
    summary["overlap"] = overlap(root, out, HERE / "panel/compounds.tsv")
    summary["tier_overlap"] = tier_overlap(out, HERE / "checks/tier_eligibility.tsv")
    summary["landmarks"] = landmarks(root, out, HERE / "rna/landmark_map.tsv")
    summary["artifacts"] = artifacts(root, out, opt.cache.absolute(), opt.sha256)
    summary["libraries"] = runtimes(root, out, opt.bench.absolute(), opt.probe)
    (out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ["artifacts", "libraries"]}, indent=2))
    if summary["artifacts"]["artifact_alerts"] or summary["artifacts"]["revision_alerts"]:
        sys.exit("Investigate local source or artifact mismatches before using this inventory.")


if __name__ == "__main__":
    main()
