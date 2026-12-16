"""Frozen CellGemma prefix pass. No assay outcomes and no treated profiles.
Cache two post-attention positions so a real last-block LoRA can be fitted inside scaffold folds.
"""

import os, sys, time, argparse, hashlib, json

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import Gemma4ForCausalLM, AutoTokenizer
from safetensors.torch import save_file, load_file

pr = Path(os.environ["PR"])
ms = Path(os.environ["MS"])
a = ms / "analysis"
modelpath = pr / "models/cellgemma_20261202/checkpoint"

from native_decoder import (
    build_source_sentence,
    drug_perturbation_text,
    wrap_prompt,
    PROMPT_INSTRUCTION,
)

W = Path(__file__).resolve().parents[1]
D = W / "profiles/cell"
D.mkdir(parents=True, exist_ok=True)
torch.manual_seed(20261214)
torch.set_num_threads(1)
torch.cuda.set_device(0)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def requests(tokenizer, mode):
    rows = []
    manifest = {}
    source_hash = digest(Path(__file__))
    tokenfile = D / (mode + "_tokens.npz")
    if tokenfile.exists():
        with np.load(tokenfile) as arr:
            assert arr["source_hash"].item() == source_hash
            return [
                (int(i), row[:ln].tolist(), int(p), int(lo), int(hi))
                for row, (i, ln, p, lo, hi) in zip(arr["tokens"], arr["info"])
            ]
    genes = pd.read_table(a / "rna/common_genes.tsv")
    for cell in ["HepaRG", "MCF7"]:
        meta = a / "rna" / (cell + "_reference.tsv")
        means = pd.read_table(meta).geomean.fillna(0).to_numpy()[genes[cell + "_index"].to_numpy()]
        gene_names = genes.symbol.to_numpy()
        assert np.isfinite(means).all()
        basal = build_source_sentence(means, gene_names)
        assert len(basal.split()) == 1000
        # No target-dataset prior in frozen token features. Any learned mean shift is in the fold-specific quantitative head.
        suffix = "\n\nSource: " + basal + "\n\nMean Global prediction: " + basal + "\nTarget: "
        fname = ms / "cache_inputs" / f"{mode}_{cell}.tsv"
        df = pd.read_table(fname)
        manifest[cell] = dict(
            control_hash=digest(meta),
            request_hash=digest(fname),
            genes_sha256=hashlib.sha256(basal.encode()).hexdigest(),
            n=len(df),
            tokenized_gene_length=len(tokenizer.encode(basal, add_special_tokens=False)),
        )
        # Keep the same generic name for every structure to eliminate lookup by compound name.
        for k, row in enumerate(df.itertuples()):
            txt = drug_perturbation_text(
                "compound",
                row.smiles,
                float(row.dose_uM),
                "HepaRG" if cell == "HepaRG" else "MCF-7",
            )
            prompt = wrap_prompt(PROMPT_INSTRUCTION + "\n\n" + txt + suffix)
            rows.append([cell, k, prompt])
    s = pd.DataFrame(rows, columns=["cell", "request_row", "text"])
    s["prompt_hash"] = s.text.apply(lambda p: hashlib.sha256(p.encode()).hexdigest())
    uniq = s.drop_duplicates("prompt_hash").reset_index(drop=True)
    enc = []
    for part in range(0, len(uniq), 96):
        texts = uniq.text.iloc[part : part + 96].tolist()
        packs = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        for h, (text, ids, off) in enumerate(zip(texts, packs.input_ids, packs.offset_mapping)):
            # last token of condition metadata followed by the final user prompt location
            loc = text.index("\n\nSource:")
            before = text.index("Drug SMILES: ") + len("Drug SMILES: ")
            after = text.index("\nConcentration:")
            pos = max(i for i, (_, right) in enumerate(off) if 0 < right <= loc)
            smi = [i for i, (l, r) in enumerate(off) if before < r and after > l]
            assert pos > max(smi) and ids[0] == tokenizer.bos_token_id and 1900 < len(ids) < 16384
            enc.append((part + h, ids, pos, min(smi), max(smi) + 1))
    enc.sort(key=lambda x: len(x[1]))
    s["lookup"] = pd.Index(uniq.prompt_hash).get_indexer(s.prompt_hash)
    assert s.lookup.min() == 0
    s.drop(columns="text").to_csv(D / f"rows_{mode}.tsv", sep="\t", index=False)
    manifest.update(
        n_unique=len(enc),
        min_len=len(enc[0][1]),
        max_len=len(enc[-1][1]),
        prior="zero shift in prompt, separately learned in readout",
        drug_name="compound",
        mode=mode,
    )
    print(manifest, flush=True)
    (D / f"manifest_{mode}.json").write_text(json.dumps(manifest, indent=2))
    t = np.zeros((len(enc), manifest["max_len"]), np.int32)
    info = []
    for j, (i, row, p, lo, hi) in enumerate(enc):
        t[j, : len(row)] = row
        info.append([i, len(row), p, lo, hi])
    np.savez(tokenfile, info=info, tokens=t, source_hash=source_hash)
    return enc


def suffix_check(model, z):
    layer = model.layers[-1]
    h = z["resid"] + layer.post_feedforward_layernorm(z["down"])
    e = layer.act_fn(layer.per_layer_input_gate(h)) * z["ple"]
    h = h + layer.post_per_layer_input_norm(layer.per_layer_projection(e))
    return model.norm(h * layer.layer_scalar)


def feature_batch(model, items):
    bs = len(items)
    length = max(len(item[1]) for item in items)
    pad = torch.zeros((bs, length), dtype=torch.long, device="cuda")
    mask = torch.zeros_like(pad)
    for j, (_, ids, *_) in enumerate(items):
        pad[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
        mask[j, : len(ids)] = 1
    batch = torch.arange(bs, device="cuda").unsqueeze(1)
    pos = torch.tensor([[q[2], len(q[1]) - 1] for q in items], device="cuda")
    layer = model.layers[-1]
    z = {}

    def save(name, t):
        z[name] = t[batch, pos].clone()

    def lhook(mod, args, kwargs):
        x = args[1] if len(args) > 1 else kwargs["per_layer_input"]
        save("ple", x)

    def normhook(mod, args):
        save("resid", args[0])

    def fhook(mod, args, output):
        save("act", args[0])
        save("down", output)

    h = [
        layer.register_forward_pre_hook(lhook, with_kwargs=True),
        layer.pre_feedforward_layernorm.register_forward_pre_hook(normhook),
        layer.mlp.down_proj.register_forward_hook(fhook),
    ]
    try:
        hid = model(input_ids=pad, attention_mask=mask, use_cache=False).last_hidden_state
    finally:
        for handle in h:
            handle.remove()
    save("hidden", hid)
    z["chem"] = torch.stack(
        [hid[ix, lo:hi].float().mean(0) for ix, (_, _, _, lo, hi) in enumerate(items)]
    )
    post = suffix_check(model, z)
    # Fewer rows change the bfloat16 GEMM algorithm in the per-layer gate.
    # Record relative error and retain the actual full-pass hidden state as the exact zero-LoRA anchor.
    ref = z["hidden"].float()
    z["tail_cosine"] = torch.cosine_similarity(post.float(), ref, dim=-1)
    z["tail_error"] = (post.float() - ref).norm(dim=-1) / ref.norm(dim=-1)
    assert z["tail_cosine"].min() > 0.9999 and z["tail_error"].max() < 0.012
    assert all(torch.isfinite(arr).all() for arr in z.values())
    z["idx"] = torch.tensor([it[0] for it in items])
    return {k: v.cpu().contiguous() for k, v in z.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="matched")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    args = parser.parse_args()
    start = time.time()
    files = pd.read_table(a / "models_audit/artifacts.tsv")
    for p in files.query("model=='CellGemma' and role in ['base_weight','config']").itertuples():
        assert digest(pr / p.path) == p.sha256
    tokenizer = AutoTokenizer.from_pretrained(modelpath, local_files_only=True)
    enc = requests(tokenizer, args.mode)
    model = Gemma4ForCausalLM.from_pretrained(
        modelpath,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
        local_files_only=True,
    )
    model = model.eval().requires_grad_(False).model
    layer = model.layers[-1]
    assert layer.self_attn.is_kv_shared_layer and not hasattr(layer.self_attn, "v_proj")
    print("model ready", time.time() - start, flush=True)
    sv = {
        k: v.cpu().contiguous()
        for k, v in layer.state_dict().items()
        if k.startswith(
            (
                "post_feedforward_layernorm",
                "per_layer_input_gate",
                "per_layer_projection",
                "post_per_layer_input_norm",
                "layer_scalar",
            )
        )
    }
    sv["norm.weight"] = model.norm.weight.detach().cpu().contiguous()
    if not (D / "frozen_suffix.safetensors").exists():
        save_file(sv, D / "frozen_suffix.safetensors")
    qdir = D / args.mode
    qdir.mkdir(exist_ok=True)
    t0 = time.time()
    done = 0
    with torch.inference_mode():
        for j in range(0, len(enc), 64):
            if j // 64 % args.shard[1] != args.shard[0]:
                continue
            path = qdir / f"{j:06d}.safetensors"
            if path.exists():
                assert load_file(path)["idx"].tolist() == [q[0] for q in enc[j : j + 64]]
                continue
            parts = []
            for k in range(j, min(j + 64, len(enc)), args.batch):
                z = feature_batch(model, enc[k : min(j + 64, k + args.batch)])
                if not done:
                    ref = feature_batch(model, enc[k : k + 1])
                    for col in ["chem", "hidden"]:
                        cosine = torch.cosine_similarity(
                            ref[col].float().flatten(), z[col][0].float().flatten(), dim=0
                        )
                        print("check", col, float(cosine), flush=True)
                        assert cosine > 0.995
                    print(
                        "batch loaded",
                        len(z["idx"]),
                        round(time.time() - t0, 1),
                        "peak GB",
                        torch.cuda.max_memory_allocated() / 1e9,
                        flush=True,
                    )
                parts.append(z)
                done += len(z["idx"])
            allz = {name: torch.cat([v[name] for v in parts]) for name in parts[0]}
            tmp = path.with_suffix(".tmp")
            save_file(allz, tmp)
            tmp.replace(path)
            print(
                "cache",
                j,
                done,
                len(enc),
                round(time.time() - t0, 1),
                "seconds/row",
                round((time.time() - t0) / done, 3),
                flush=True,
            )


if __name__ == "__main__":
    main()
