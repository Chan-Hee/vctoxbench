"""The release multi-dose, multi-time L1000 XPert checkpoint on exact dictionary support.
No extrapolation to an unknown compound. Require the native predictor, gene crosswalk, HG embedding and verified Uni-Mol array.
"""

from base import *
import yaml, logging, types, time
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.nn import functional as F
from pack_profiles import reduce_rows
from matrices import matpath, store, short

torch.set_num_threads(1)
torch.manual_seed(101)
M = P / "models/additional_20261201/XPert"
O = P / "outputs/model_reassessment_20261201/XPert"
D = W / "raw/xpert"
sys.path[:0] = [str(O / "deps"), str(M)]
os.chdir(M)


def sdpa(q, k, v, dropout_p=0.0):
    return (
        F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=dropout_p
        )
        .transpose(1, 2)
        .contiguous()
    )


flash = types.ModuleType("flash_attn")
intf = types.ModuleType("flash_attn.flash_attn_interface")
intf.flash_attn_func = sdpa
sys.modules["flash_attn"] = flash
sys.modules["flash_attn.flash_attn_interface"] = intf
from models.model_XPert import XPertNet

state = M / "saved_model/l1000_mdmt_warm_split.pth"
assert sha(state) == "ecaebb05ea01298836a83737cd276998d55c1a9b22fc606c2b577e66c1cddcd3"
cfgx = yaml.safe_load((M / "configs/config_l1000.yaml").read_text())
weights = torch.load(state, map_location="cpu", weights_only=True)["model_state_dict"]
args = SimpleNamespace(
    dataset="l1000_mdmt",
    drug_feat="unimol",
    pretrained_mode="global",
    include_cell_idx="cls_token" in weights,
    wo_HG=False,
    wo_atom=False,
    wo_atom_HG=False,
    wo_unimol=False,
    wo_ppi=False,
    use_gene_pos_emed=False,
    output_attention=False,
    mode="test",
)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
np_load = np.load


def numeric(*a, **kw):
    kw["allow_pickle"] = False
    return np_load(*a, **kw)


with patch.object(np, "load", numeric):
    net = XPertNet(args, cfgx, device, logging.getLogger("XPert")).to(device)
net.load_state_dict(weights, strict=True)
net.eval()
print("strict load, device", device, "class token", args.include_cell_idx, flush=True)
bins = np.quantile(
    [cfgx["dataset"]["min_value"], cfgx["dataset"]["max_value"]],
    np.linspace(0, 1, cfgx["dataset"]["n_bins"] - 1),
)
cross = pd.read_table(O / "gene_crosswalk.tsv")
order = cross.canonical_index.to_numpy()
assert sorted(order) == list(range(978))
info = pd.read_csv(M / "processed_data/l1000_gene_info_978.csv").sort_values("gene_idx")
assert np.array_equal(cross.gene_id, info.gene_id)
basals = pd.read_table(A / "models_audit/vehicle_primary.tsv")
assert np.array_equal(cross.canonical_symbol, basals.gene_symbol.values[order])
keep = basals.both_observed.values
rs = np.random.default_rng(20261214)


@torch.inference_mode()
def predict(ctl, features, ids, dose, hour, alt=False, head=False):
    n = len(ids)
    trt = np.zeros_like(ctl) if not alt else rs.uniform(1.0, 14.0, size=(n, 978)).astype("f4")
    tc = lambda x: torch.as_tensor(x, dtype=torch.float32)
    ti = lambda x: torch.as_tensor(x, dtype=torch.long)
    batch = (
        tc(trt),
        tc(ctl),
        ti(np.digitize(trt, bins)),
        ti(np.digitize(ctl, bins)),
        tc(features),
        ti(dose),
        ti(hour),
        ti(ids),
        ti(np.full(n, 7 if alt else 0)),
        ti(np.full(n, 2 if alt else 0)),
    )
    z = net(batch)
    return np.stack([q.detach().cpu().numpy() for q in z[:3]], axis=1)


def test():
    ids = [0, 1]
    features = np.stack([np.load(O / f"unimol_{j}.npy", allow_pickle=False) for j in ids])
    x = np.tile(basals.HepaRG_LDM.to_numpy()[order], (2, 1)).astype("f4")
    params = (x, features, ids, [3, 8], [2, 1])
    base = predict(*params)
    target = predict(*params, alt=True)
    assert np.array_equal(base, target)
    args.output_attention = True
    ref = predict(*params)
    args.output_attention = False
    err = np.max(abs(ref - base))
    diff = np.max(abs(predict(x, features, ids, [8, 9], [2, 1]) - base))
    dt = np.max(abs(predict(x, features, ids, [3, 8], [1, 2]) - base))
    assert base.shape == (2, 3, 978) and err < 1e-4 and min(diff, dt) > 1e-6
    print(
        "SDPA-vs-reference max",
        err,
        "dose",
        diff,
        "time",
        dt,
        "target and cell_index dependency",
        np.max(abs(base - target)),
        flush=True,
    )


def actual():
    src = D / "all_drugs_unimol_arr.npy"
    h = hashlib.md5()
    with src.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 25), b""):
            h.update(chunk)
    assert h.hexdigest() == "40b90e90b95bd2646e23edabec4a53e6"
    vec = np.load(src, allow_pickle=False, mmap_mode="r")
    assert vec.shape == (8981, 122, 514)
    for path in O.glob("unimol_*.npy"):
        j = int(path.stem.rsplit("_", 1)[1])
        assert np.array_equal(vec[j], np.load(path, allow_pickle=False))
    for cell in cells:
        tab = pd.read_table(D / (cell + ".tsv"))
        x = basals[cell + "_LDM"].to_numpy()[order]
        out = []
        start = time.time()
        for j in range(0, len(tab), 8):
            tx = tab.iloc[j : j + 8]
            b = np.tile(x, (len(tx), 1)).astype("f4")
            ix = tx.drug_id.to_numpy()
            features = np.asarray(vec[ix], dtype="f4")
            assert np.isfinite(features).all()
            a = tx.dose_id.to_numpy()
            h = tx.time_id.to_numpy()
            y = predict(b, features, ix, a, h)
            assert np.isfinite(y).all()
            if j == 0:
                one = predict(b[:1], features[:1], ix[:1], a[:1], h[:1])
                assert np.max(abs(y[:1] - one)) < 1e-4
            out.append(y)
        v = np.concatenate(out)[:, :, np.argsort(order)][:, :, keep]
        keys, z = reduce_rows(tab, v[:, 2], [4, 6, 8])
        assert (np.max(abs(z[:, 0] - z[:, 2]), axis=1) > 1.0e-7).all()
        print(cell, v.shape, z.shape, time.time() - start, flush=True)
        store(matpath(short[cell] + "XP"), pos(keys), ranked_delta(z).mean(1))
        save_npz(
            W / "profiles/xpert" / (cell + ".npz"),
            ids=keys,
            delta=z,
            genes=basals.gene_symbol.values[keep].astype(str),
            outputs=v,
        )


if __name__ == "__main__":
    test()
    if "--test" not in sys.argv:
        actual()
