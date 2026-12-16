"""TranSiGen at 10 µM for 24 h. Use the released SMILES dictionary and never impute a missing embedding."""

from matrices import *
from rdkit import Chem, RDLogger
import pickle, pickletools, collections

root_t = P / "models/additional_v4/TranSiGen"
D = W / "raw/tsg"
from scipy.stats import rankdata


class Arrays(pickle.Unpickler):
    def find_class(self, module, name):
        mapping = {
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
        }
        if (module, name) not in mapping:
            raise pickle.UnpicklingError("Unsupported type")
        return mapping[(module, name)]


def get(p):
    with p.open("rb") as f:
        return Arrays(f).load()


def canon(s):
    mol = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


def dictionary():
    path = D / "KPGT_emb2304.pickle"
    assert sha(path) == "61b2a1337c8313ecbcb95e9f797ea12caeb5d94fefc2697af810c5955ae962f4"
    RDLogger.DisableLog("rdApp.*")
    source = {}
    for key, tag in [(path, "LINCS"), (root_t / "data/PRISM/KPGT_emb2304.pickle", "PRISM")]:
        dic = get(key)
        for s, x in dic.items():
            assert x.shape == (2304,) and x.dtype == np.float32 and np.isfinite(x).all()
        print(tag, len(dic), flush=True)
        for s, v in dic.items():
            g = canon(s)
            if g is None:
                continue
            if g in source:
                orig = source[g]
                if not np.allclose(orig[0], v, atol=1e-5):
                    orig[2] += 1
            else:
                source[g] = [v, tag, 1, s]
    x = (
        pd.read_table(W / "raw/exact_HepaRG.tsv")
        .drop_duplicates("parent_key")
        .sort_values("parent_key")
    )
    keys = x.smiles.apply(canon)
    support = keys.map(lambda s: s in source and source[s][2] == 1)
    assert keys.is_unique and not keys.isna().any()
    y = x.loc[support].copy()
    keys = keys.loc[support]
    y["source"] = [source[t][1] for t in keys]
    y["matched"] = [source[t][3] for t in keys]
    y.to_csv(D / "rows.tsv", sep="\t", index=False)
    arr = np.stack([source[t][0] for t in keys])
    save_npz(D / "lookup.npz", arr=arr, keys=y.parent_key.to_numpy(str))
    print(y.source.value_counts(), flush=True)
    idx = pos(y.parent_key)
    for e in eps:
        ii = idx[f.loc[idx, e].notna().values]
        yy = f.loc[ii, e].astype(int).values
        small = min(
            min(np.bincount(yy[folds[ii, i] == j], minlength=2))
            for i in range(1, 6)
            for j in range(1, 5)
        )
        print(e, len(ii), yy.sum(), small, flush=True)


def cell():
    tg = root_t / "data/LINCS2020"
    l = pd.read_csv(tg / "landmark_geneinfo.csv")
    a = pd.read_csv(tg / "geneinfo_processed.csv").query("pr_is_lm==1 and pr_is_bing==1")
    assert len(l) == len(a) == 978 and np.array_equal(l.gene_id, a.pr_gene_id)
    h = pd.read_table(
        P / "data/ndma/hgnc_complete_set_google.tsv", usecols=["hgnc_id", "symbol", "entrez_id"]
    )
    q = pd.read_table(A / "models_audit/landmark_order.tsv").sort_values("model_gene_index")
    s = h.set_index("hgnc_id").loc[q.hgnc_id]
    order = pd.Index(l.gene_id).get_indexer(s.entrez_id)
    assert np.array_equal(np.sort(order), np.arange(978))
    m = get(tg / "modz_x1.pickle")
    atlas = np.stack([np.asarray(z).ravel() for z in m.values()])
    assert atlas.shape[1] == 978 and np.isfinite(atlas).all()
    b = pd.read_table(A / "models_audit/vehicle_primary.tsv")
    vehicle = b.HepaRG_vehicle_linear.values
    ok = np.isfinite(vehicle)
    template = atlas[:, order]
    ref = np.median(np.sort(template, axis=1), axis=0)
    base = np.median(template, axis=0)
    base[ok] = np.interp(
        (rankdata(vehicle[ok]) - 0.5) / ok.sum(), (np.arange(978) + 0.5) / 978, ref
    )
    assert not np.any(~np.isfinite(base))
    print("cells", len(m), "landmarks", len(order), "vehicle", ref[[0, 489, -1]], flush=True)
    return (
        base[np.argsort(order)].astype("f4"),
        order[q.both_observed],
        q.loc[q.both_observed, "prnet_gene_symbol"].to_numpy(str),
    )


def fit():
    import torch
    from torch import nn

    torch.set_num_threads(1)
    weights = next(
        root_t.glob(
            "results/trained_models_164_cell_smiles_split/364039/feature_KPGT_init_pretrain_shRNA/best_model.pt"
        )
    )
    assert sha(weights) == "c4cf0cf0f68a7f423eef8d0ddd3ba197b51260cd7d5a3f598fc4dbc8f699514f"

    # No execution of serialized source. Only standard torch layers and this inference-only class.
    class TranSiGen(nn.Module):
        def forward(self, x, features):
            x1 = self.encoder_x1(x)

            def draw(mu, lv):
                return torch.randn_like(mu) * torch.exp(0.5 * lv) + mu

            z1 = draw(self.mu_z1(x1), self.logvar_z1(x1))
            feat = self.feat_embeddings(features) if self.feat_embed_dim is not None else features
            z = torch.cat([z1, feat], 1)
            z2 = draw(self.mu_z2Fz1(z), self.logvar_z2Fz1(z))
            return self.decoder_x2(z2)

    TranSiGen.__module__ = "model"
    TranSiGen.__qualname__ = "TranSiGen"
    # Legacy archives used a 'module' persistent identifier. Parse numeric storages and
    # the twelve known symbols only. Embedded module source and file names are discarded.
    allowed = {
        (v.__module__, v.__name__): v
        for v in [
            TranSiGen,
            nn.Sequential,
            nn.Linear,
            nn.Dropout,
            nn.BatchNorm1d,
            nn.ReLU,
            collections.OrderedDict,
            torch.device,
            torch._utils._rebuild_tensor_v2,
            torch._utils._rebuild_parameter,
        ]
    }
    allowed.update(
        {("torch", "FloatStorage"): torch.float32, ("torch", "LongStorage"): torch.int64}
    )
    stores = {}

    class Layers(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) not in allowed:
                raise pickle.UnpicklingError((mod, name))
            return allowed[(mod, name)]

        def persistent_load(self, item):
            kind = item[0]
            if kind == "module":
                assert item[1] in [
                    TranSiGen,
                    nn.Sequential,
                    nn.Linear,
                    nn.Dropout,
                    nn.BatchNorm1d,
                    nn.ReLU,
                ]
                return item[1]
            assert kind == "storage"
            _, dtype, k, location, num, view = item
            assert view is None and 0 <= num <= 15000000
            if k not in stores:
                stores[k] = torch.empty(num, dtype=dtype)
            return stores[k]._typed_storage()

    with weights.open("rb") as file:
        magic, protocol, meta = [Layers(file).load() for _ in range(3)]
        assert (
            protocol == 1001 and meta["little_endian"] and magic == torch.serialization.MAGIC_NUMBER
        )
        model = Layers(file).load()
        order0 = Layers(file).load()
        assert set(order0) == set(stores)
        for raw in order0:
            tensor = stores[raw]
            n = int.from_bytes(file.read(8), "little")
            assert n == tensor.numel()
            data = file.read(n * tensor.element_size())
            tensor.copy_(torch.frombuffer(bytearray(data), dtype=tensor.dtype))
        assert not file.read(1)
    model.cpu().requires_grad_(False).eval()
    print("parameters", sum(v.numel() for v in model.parameters()), flush=True)
    # Validate against reviewed, original class methods with the same two normal draws.
    import ast

    assert (
        sha(root_t / "src/model.py")
        == "c328864a040a3c1a1e69b040f31a27572513b1974a93d722e3ff00d4cdd940c7"
    )
    src = ast.parse((root_t / "src/model.py").read_text())
    cls = next(v for v in src.body if isinstance(v, ast.ClassDef) and v.name == "TranSiGen")
    body = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ["sample_latent", "encode_x1", "decode_x1", "decode_x2", "forward"]
    ]
    assert len(body) == 5
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=body, type_ignores=[]), "<reviewed_forward>", "exec"), namespace)
    for n in body:
        if n.name != "forward":
            setattr(model, n.name, namespace[n.name].__get__(model))
    model.dev = torch.device("cpu")
    with np.load(D / "lookup.npz") as z:
        keys = z["keys"]
        inp = torch.from_numpy(z["arr"])
    basal, order, genes = cell()
    t = torch.from_numpy(basal)
    with torch.inference_mode():
        torch.manual_seed(101)
        ref = namespace["forward"](model, t[None, :].expand(7, -1), inp[:7])[3]
        torch.manual_seed(101)
        test = model(t[None, :].expand(7, -1), inp[:7])
        error = (test - ref).abs().max().item()
        assert error < 1e-5, error
        torch.manual_seed(20261214)
        y = []
        for i in range(8):
            pt = model(t[None].expand(len(keys), -1), inp)
            y.append((pt - t).numpy()[:, order])
    z = np.stack(y)
    assert z.shape == (8, len(keys), 969) and np.isfinite(z).all()
    save_npz(root / "tsg/TSG.npz", ids=keys, delta=z.mean(0), genes=genes, draws=z)
    store(matpath("THTSG"), pos(keys), ranked_delta(z.mean(0)))
    store(matpath("THKPGT"), pos(keys), inp.numpy())
    print("validated", z.shape, error, flush=True)


if __name__ == "__main__":
    if "--dict" in sys.argv:
        dictionary()
    if "--fit" in sys.argv:
        fit()
