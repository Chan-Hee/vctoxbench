"""Apply both original public models to the external study at the recorded concentrations, using only the discovery vehicle baseline."""

from frozen import *


@torch.inference_mode()
def pair_emb(smi):
    ff = np.stack([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(q)) for q in smi])
    e = []
    check = []
    for j in range(0, len(smi), 96):
        s = smi[j : j + 96]
        a = ldm.tokenizer(s, padding=True, return_tensors="pt", truncation=False)
        valid = (a.attention_mask.sum(1).numpy() <= ldm.tokenizer.model_max_length) & (
            (a.input_ids == ldm.tokenizer.unk_token_id).sum(1).numpy() == 0
        )
        check.extend([v and "".join(ldm.tokenizer.tokenize(q)) == q for v, q in zip(valid, s)])
        e.append(ldm.molformer(**a.to(dev)).pooler_output.float().cpu().numpy())
    return (
        torch.tensor(ff, dtype=torch.float, device=dev),
        torch.tensor(np.concatenate(e), device=dev),
        np.asarray(check),
    )


def main():
    p = W / "raw/external_HepaRG.tsv"
    x = pd.read_table(p)
    u = x.drop_duplicates("parent_key").sort_values("parent_key")
    f, m, valid = pair_emb(u.smiles.tolist())
    print("token check", len(u), valid.sum(), flush=True)
    j = pd.Index(u.parent_key).get_indexer(x.parent_key)
    assert min(j) >= 0
    for name, feat, base in [("PRnet", f, "PRnet"), ("Perturbed-GE-LDM", m, "LDM")]:
        chunks = []
        for k in range(0, len(x), 256):
            sl = slice(k, k + 256)
            a = x.iloc[sl]
            y, _ = gen(
                name,
                data["HepaRG_" + base].to_numpy(),
                "HepaRG",
                a.dose_uM.values,
                24,
                a.smiles.tolist(),
                feat[j[sl]],
                a.seed.values,
            )
            chunks.append(y[:, keep])
        store(
            W / "profiles/external" / ("PR.npz" if base == "PRnet" else "LDM.npz"),
            ids=x.parent_key.to_numpy(str),
            genes=data.gene_symbol.to_numpy(str)[keep],
            delta=np.concatenate(chunks),
            valid=valid[j],
            request_sha256=sha(p),
        )
        print(name, len(x), flush=True)


if __name__ == "__main__":
    main()
