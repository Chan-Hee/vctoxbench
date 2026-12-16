import os, sys

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from base import *
import torch, tempfile
from expo_setup import *

cfg = expo_cfg()
torch.manual_seed(20261214)
torch.set_num_threads(1)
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

    net = ExPOModel(2, 66, cfg, n_genes=969).to("cuda").eval()
    encoder = net.chem_encoder.requires_grad_(False)
    for k in ("pooler.dense.weight", "pooler.dense.bias", "embeddings.word_embeddings.weight"):
        assert torch.equal(encoder.backbone.state_dict()[k].cpu(), raw["roberta." + k])
    print("layers", len(encoder.backbone.encoder.layer), "max length", encoder.max_length)
    mols = f.smiles.tolist()
    encs = []
    sizes = []
    unseen = []
    with torch.inference_mode():
        for i in range(0, N, 128):
            b = mols[i : i + 128]
            ts = encoder.tokenizer(b, truncation=False, return_length=True)
            sizes.extend(ts.length)
            unseen.extend(
                [sum(t == encoder.tokenizer.unk_token_id for t in l) for l in ts.input_ids]
            )
            out = encoder(b, device=torch.device("cuda"))
            assert torch.isfinite(out).all()
            encs.append(out.cpu().numpy())
    t = np.concatenate(encs)
    save_npz(W / "profiles/chembert.npz", ids=ids, features=t, sizes=sizes, unknown=unseen)
    print(t.shape, np.max(sizes), np.sum(np.array(sizes) > encoder.max_length), sum(unseen))
