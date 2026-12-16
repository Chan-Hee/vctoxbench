"""Paired DeepCE experiment. Replace only the static gene input using public scLong weights.
Two measured contexts and three nominal exposure ranks are learned categories in both runs.
A graph is processed once per response series. The time- and dose-independent drug/gene
attention therefore has the same dropout mask at all three doses of a single series.
"""

from rna_train import *
import types, warnings
from rdkit import RDLogger

CODE = P / "models/additional_20261201/drug-perturbation-benchmark/models/DeepCE/DeepCE"
sys.path.insert(0, str(CODE))
from models import DeepCE
from utils.molecule_utils import atom_features, bond_features
from utils.data_utils import convert_smile_to_feature, create_mask_feature
from models.multi_head_attention import MultiHeadAttention
from pathlib import Path

D = W / "raw/sclong"
model_archive = "gocont_4096_48m_pretrain_1b_mix_2024-02-05_16-23-37.pth"


def genes():
    g = pd.read_table(A / "models_audit/landmark_order.tsv").sort_values("model_gene_index")
    g = g.loc[g.both_observed].copy()
    h = pd.read_table(
        P / "data/ndma/hgnc_complete_set_google.tsv",
        usecols=["hgnc_id", "symbol", "ensembl_gene_id", "entrez_id"],
    ).set_index("hgnc_id")
    for k in ["ensembl_gene_id", "entrez_id"]:
        g[k] = g.hgnc_id.map(h[k])
    m = pd.Index((D / "selected_genes_27k.txt").read_text().splitlines())
    assert len(m) == len(m.unique()) == 27874
    g["scLong"] = m.get_indexer(g.ensembl_gene_id)
    assert g.scLong.nunique() == len(g) == 969 and g.scLong.min() >= 0
    ppifile = D / "deepce_gene.csv"
    contents = ppifile.read_bytes()
    assert (
        hashlib.sha1(b"blob " + str(len(contents)).encode() + b"\0" + contents).hexdigest()
        == "df7fc6ac8ed3506afe53b82e529fe0a315857408"
    )
    z = pd.read_csv(ppifile, header=None, index_col=0)
    g["STRING"] = z.index.get_indexer(g.prnet_gene_symbol)
    assert g.STRING.nunique() == len(g) and g.STRING.min() >= 0
    for c in cells:
        with np.load(C / f"{c}.npz") as ar:
            assert np.array_equal(ar["genes"], g.prnet_gene_symbol.values)
    g.to_csv(W / "validation/gene_model_map.tsv", index=False, sep="\t")
    x = z.to_numpy()
    assert x.shape == (978, 128) and np.isfinite(x).all()
    save_npz(D / "ppi.npz", names=g.prnet_gene_symbol.to_numpy(str), x=x[g.STRING].astype("f4"))
    p = D / "static_1b.f64"
    if p.exists():
        meta = json.loads((D / "static_1b.json").read_text())
        assert meta["source"] == model_archive and meta["table"] == "pos_emb.emb.weight"
        assert meta["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        z = np.fromfile(p, dtype=meta["dtype"]).reshape(meta["rows"], meta["dim"]).astype("f4")
        assert z.ndim == 2 and z.shape[0] == len(m) + 1 and np.isfinite(z).all() and z.shape[1] > 0
        out = z[g.scLong]
        assert np.unique(out, axis=0).shape[0] == 969
        save_npz(D / "sclong.npz", names=g.prnet_gene_symbol.to_numpy(str), x=out)
        print("Verified static scLong table", z.shape, out.shape, flush=True)


def prep():
    RDLogger.DisableLog("rdApp.*")
    ii = np.flatnonzero(cohort_mask(cells[0]) | cohort_mask(cells[1]))
    m = [Chem.MolFromSmiles(x) for x in f.smiles.iloc[ii]]
    maxlen = max(s.GetNumAtoms() for s in m)
    assert len(m) == 1964 and maxlen == 90
    z = (len(ii), maxlen)
    mask = np.zeros(z, bool)
    degree = np.zeros(z, dtype="u1")
    atom = np.zeros(z + (62,), dtype="u1")
    edge = np.zeros(z + (6,), dtype="u1")
    adj = np.zeros(z + (maxlen,), dtype="u1")
    for i, x in enumerate(m):
        mask[i, : x.GetNumAtoms()] = 1
        for a in x.GetAtoms():
            j = a.GetIdx()
            atom[i, j] = atom_features(a)
            degree[i, j] = a.GetDegree()
        for b in x.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            y = np.asarray(bond_features(b), dtype="u1")
            for j, k in [(u, v), (v, u)]:
                edge[i, j] += y
                adj[i, j, k] = 1
    assert np.array_equal(adj.sum(2), degree) and degree.max() <= 4
    save_npz(D / "graphs.npz", index=ii, atom=atom, edge=edge, adj=adj, degree=degree, mask=mask)
    genes()


class GraphData(Data):
    def __init__(self, kind="DeepCE", rep=None, dev="cuda"):
        super().__init__(kind, dev=dev)
        p = rep or ("sclong" if kind == "scLong" else "ppi")
        self.levels = torch.eye(3, device=dev)
        with np.load(D / (p + ".npz")) as z:
            with np.load(C / "HepaRG.npz") as a:
                assert np.array_equal(a["genes"], z["names"])
            self.x = t(z["x"], dev)
        with np.load(D / "graphs.npz") as z:
            v = np.searchsorted(z["index"], self.mol)
            assert np.array_equal(z["index"][v], self.mol)
            self.mask = t(z["mask"][v], dev, torch.bool)
            self.atoms = t(z["atom"][v], dev)
            self.edges = t(z["edge"][v], dev)
            self.adj = t(z["adj"][v], dev)
            self.degree = t(z["degree"][v], dev, torch.long)
        self.use_amp = True
        self.smiles = f.smiles.iloc[self.mol].to_numpy()
        self.fields = ["atoms", "edges", "adj", "levels", "x", "nc"]

    def precision(self, dt):
        for k in self.fields:
            setattr(self, k, getattr(self, k).to(dt))


def sdpa(att, query, key, value, mask=None):
    shape = (query.shape[0], -1, att.n_heads, att.head_dim)
    u, v, w = [
        f(x).view(*shape).transpose(1, 2)
        for f, x in [(att.fc_q, query), (att.fc_k, key), (att.fc_v, value)]
    ]
    y = F.scaled_dot_product_attention(
        u,
        v,
        w,
        attn_mask=mask,
        scale=1.0 / float(np.float32(np.sqrt(att.head_dim))),
        dropout_p=att.dropout.p if att.training else 0.0,
    )
    return att.fc_o(y.transpose(1, 2).reshape(query.shape[0], -1, att.hid_dim)), None


def native(d):
    return DeepCE(
        drug_input_dim={"atom": 62, "bond": 6},
        drug_emb_dim=128,
        conv_size=[16, 16],
        degree=list(range(6)),
        gene_input_dim=d.x.shape[1],
        gene_emb_dim=128,
        num_gene=969,
        hid_dim=128,
        dropout=0.1,
        loss_type="point_wise_mse",
        device=d.dev,
        initializer=nn.init.xavier_uniform_,
        cell_id_input_dim=2,
        cell_id_emb_dim=4,
        pert_idose_input_dim=3,
        pert_idose_emb_dim=4,
        use_cell_id=True,
        use_pert_idose=True,
    ).to(d.dev)


class Decoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = native(d)
        for layer in self.net.modules():
            if isinstance(layer, MultiHeadAttention):
                layer.forward = types.MethodType(sdpa, layer)

    def graph(self, d, ix):
        # Cached adjacency/bond sums and the native degree-specific transforms. Exclude all padding from BN.
        x = d.atoms[ix]
        b = d.edges[ix]
        adj = d.adj[ix]
        mask = d.mask[ix]
        deg = d.degree[ix]
        n = x.shape[1]
        z = self.net.drug_fp
        res = F.softmax(z.out_layers[0](x), dim=-1)
        for l, layer in enumerate(z.conv_layers):
            a = torch.cat([torch.bmm(adj, x), b], dim=2)
            h = layer.linear(x) + layer.bias
            # The original degree-zero response has no neighbor term.
            for j in range(1, 5):
                h = h + layer.degree_layer_list[j](a) * (deg == j).unsqueeze(-1)
            valid = h[mask]
            norm = layer.normalize
            if norm.training and valid.shape[0] == 1:
                # A final batch can contain a single monatomic parent. Keep its
                # gradients and the parent order. Only use prior training moments.
                if l == 0:
                    print("single atom, using running moments", int(d.mol[ix.item()]), flush=True)
                assert norm.track_running_stats and norm.num_batches_tracked.item() > 0
                y = F.batch_norm(
                    valid,
                    norm.running_mean,
                    norm.running_var,
                    norm.weight,
                    norm.bias,
                    False,
                    0.0,
                    norm.eps,
                )
            else:
                y = norm(valid)
            x = torch.zeros_like(h).masked_scatter(mask.unsqueeze(-1), F.relu(y))
            res = res + F.softmax(z.out_layers[l + 1](x), dim=-1)
        return res * mask.unsqueeze(-1), mask

    def forward(self, d, ix):
        z = self.net
        atoms, mask = self.graph(d, ix)
        n = atoms.size(0)
        with torch.autocast(device_type="cuda", enabled=d.use_amp, dtype=torch.bfloat16):
            g = z.gene_embed(d.x)[None].expand(n, -1, -1)
            pair, _ = z.drug_gene_attn(g, atoms, None, mask)
            # Algebraically distribute the linear map across shared, context and dose blocks.
            core = z.linear_1
            o = F.linear(F.relu(pair), core.weight[:, :128], core.bias)
            flat = torch.cat([atoms.sum(1), z.cell_id_embed(d.nc[ix])], dim=1)
            h = F.linear(F.relu(flat), core.weight[:, 128:260])
            v = F.linear(F.relu(z.pert_idose_embed(d.levels)), core.weight[:, 260:])
            hidden = o + h[:, None, :]
            result = torch.stack(
                [z.linear_2(F.relu(hidden + a)).squeeze(-1) for a in v.unbind()], dim=1
            )
        return result.to(d.x.dtype)


class Control:
    def __init__(self, name):
        self.name = name

    def kwargs(self, *args):
        return dict(build=Decoder, epoch0=False)


def reference_check(d):
    d.use_amp = False
    seedall(742)
    d.precision(torch.float64)
    z = Decoder(d).double().eval()
    ref = native(d).double().eval()
    ref.load_state_dict(z.net.state_dict(), strict=True)
    ii = np.r_[
        np.argmax(d.mask.sum(1).cpu().numpy()), np.argmin(d.mask.sum(1).cpu().numpy()), [123, 2403]
    ]
    ix = t(ii, d.dev, torch.long)
    x = convert_smile_to_feature(d.smiles[ii].tolist(), d.dev)
    mask = create_mask_feature(x, d.dev)
    actual = z(d, ix)
    xs = []
    for k in range(3):
        target = ref(x, d.x, mask, None, d.nc[ix], d.levels[k].expand(len(ii), -1))
        xs.append(target)
    expected = torch.stack(xs, dim=1)
    diff = float((actual - expected).detach().abs().max())
    print("Maximum prediction difference", diff, flush=True)
    torch.testing.assert_close(actual, expected, atol=1.0e-8, rtol=1.0e-8)
    (actual**2).mean().backward()
    (expected**2).mean().backward()
    grad = 0.0
    for (name, p), (other, q) in zip(z.net.named_parameters(), ref.named_parameters()):
        assert name == other
        if p.grad is None and q.grad is None:
            continue
        a = torch.zeros_like(p) if p.grad is None else p.grad
        b = torch.zeros_like(q) if q.grad is None else q.grad
        grad = max(grad, (a - b).abs().max().item())
        torch.testing.assert_close(a, b, atol=1.0e-8, rtol=1.0e-8)
    print("Maximum gradient difference", grad, flush=True)
    d.precision(torch.float32)
    d.use_amp = True


def timings(d):
    d.train_parts(np.flatnonzero(folds[d.mol, 0] != 1))
    train = np.arange(96)
    regen = []
    for run in range(2):
        seedall(822)
        z = Decoder(d).train()
        opt = torch.optim.AdamW(z.parameters(), lr=0.0003, weight_decay=1.0e-4, fused=True)
        losses = []
        t0 = time.time()
        for i in range(7):
            ix = t(train + 100 * i, dev=d.dev, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            y = d.output(z(d, ix), ix)
            loss = (y - d.response[ix]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(z.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            if i == 1:
                t0 = time.time()
        regen.append(losses)
        print(
            "Time per step, s",
            round((time.time() - t0) / 5, 4),
            "max memory, GB",
            round(torch.cuda.max_memory_allocated() / 1.0e9, 2),
            losses,
            flush=True,
        )
        assert np.isfinite(losses).all()
    assert regen[0] == regen[1], regen
    print("Repeat seed exact.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["prep", "checkpoint", "DeepCE", "scLong", "check"])
    parser.add_argument("--features", default=None)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--slice", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--start", type=int, default=0, help="skip this many tasks before taking a slice"
    )
    a = parser.parse_args()
    if a.model == "prep":
        prep()
    elif a.model == "checkpoint":
        genes()
    else:
        RDLogger.DisableLog("rdApp.*")
        d = GraphData(a.model, rep=a.features)
        if a.model == "check" or a.timing:
            reference_check(d)
            timings(d)
        else:
            ctrl = Control(d.name)
            exl = [v for k in range(3) for v in itertools.combinations(range(1, 5), k)]
            jobs = [(o, e) for e in exl for o in range(1, 6)][a.start :][a.slice[0] :: a.slice[1]][
                : a.limit
            ]
            for o, ex in jobs:
                nest(d, o, ex, control=ctrl)
