"""Restricted XPert comparison. Use native public inputs and the final drug embeddings before any cell interaction."""

from xpert import *
from models.model_XPert import get_unimol_drug_feat


def pool(a, mask):
    assert a.shape[:2] == mask.shape and mask.sum(1).min() > 0
    n = mask.sum(1)[:, None]
    return [
        a.masked_fill(~mask[..., None], 0.0).sum(1) / n,
        a.masked_fill(~mask[..., None], -torch.inf).amax(1),
    ]


@torch.inference_mode()
def run_one(cell):
    table = pd.read_table(D / (cell + ".tsv"))
    base = basals[cell + "_LDM"].to_numpy()[order]
    src = D / "all_drugs_unimol_arr.npy"
    data = np.load(src, allow_pickle=False, mmap_mode="r")
    orig = np.load(W / "profiles/xpert" / (cell + ".npz"))["outputs"]
    assert orig.shape == (len(table), 3, int(keep.sum()))
    result = {s: [] for s in ["Unimol", "HG", "BothXP", "DrugXP"]}
    call = []

    def capture(module, args):
        call.append(args[1].detach().cpu())

    h = net.attnEncoder_trt.register_forward_pre_hook(capture)
    err = []
    try:
        for j in range(0, len(table), 8):
            z = table.iloc[j : j + 8]
            b = np.tile(base, (len(z), 1)).astype("f4")
            ix = z.drug_id.to_numpy()
            features = np.asarray(data[ix], dtype="f4")
            dose = z.dose_id.to_numpy()
            hour = z.time_id.to_numpy()
            raw = predict(b, features, ix, dose, hour)
            y = orig[j : j + len(z)]
            discrepancy = np.max(abs(raw[:, :, np.argsort(order)][:, :, keep] - y))
            assert discrepancy < 1.0e-5
            err.append(discrepancy)
            assert len(call) == 1
            native = call.pop()
            ti = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
            a = torch.as_tensor(features, device=device)
            token, atomic, mask = get_unimol_drug_feat(a)
            assert torch.all(mask[:, :, 0, :2] == 0.0) and torch.all(atomic[:, 1] == 1)
            valid = mask[:, 0, 0, 2:].eq(0)
            world = net.drug_HG_embed[ti(ix)]
            vec = net.drug_emb(token, world, atomic, ti(dose), ti(hour))
            assert torch.equal(native, vec.cpu())
            assert vec.size(1) == token.size(1) + 2
            glob = token[:, 1]
            atom = pool(token[:, 2:], valid)
            un = [glob] + atom
            features0 = {
                "Unimol": un,
                "HG": [world],
                "BothXP": [world] + un,
                "DrugXP": [vec[:, :4, :].flatten(1)] + pool(vec[:, 4:], valid),
            }
            for k, parts in features0.items():
                result[k].append(torch.cat(parts, 1).cpu().numpy())
    finally:
        h.remove()
    proof = dict(
        cell=cell,
        rows=len(table),
        exact_drug_tokens=True,
        max_change_outputs=float(max(err)),
        dimensions={},
    )
    for k, chunks in result.items():
        mat = np.vstack(chunks)
        parents, v = reduce_rows(table, mat, [4, 6, 8])
        ii = pos(parents)
        assert np.array_equal(ii, np.flatnonzero(cohort_mask("xp" + cell)))
        if k != "DrugXP":
            assert np.allclose(v, v[:, :1], rtol=2e-5, atol=1.0e-6)
        assert np.isfinite(v).all()
        store(matpath(short[cell] + k), ii, v.mean(1).astype("f4"))
        proof["dimensions"][k] = v.shape[-1]
    print(proof, flush=True)
    return proof


if __name__ == "__main__":
    data = [run_one(c) for c in cells]
    save_json(W / "validation/xp_encoder.json", data)
