"""Frozen graph model on the common measured-dose support, plus a native MCF7 basal sensitivity."""

from base import *
import time, random, argparse
from scipy.stats import rankdata, spearmanr

repo = P / "models/additional_v4/DeepICER"
os.environ.update(DGLBACKEND="pytorch", CUDA_VISIBLE_DEVICES="")
sys.path[:0] = [str(repo), str(repo.parent / "python_deps")]
import torch, dgl, dgllife

args0 = sys.argv[:]
try:
    sys.argv = ["prediction.py", "-i", "unused", "-o", "unused"]
    from prediction import ICERDataset, graph_collate_func
finally:
    sys.argv = args0
from configs import get_cfg_defaults
from models import DeepICER
from pack_profiles import reduce_rows

torch.set_num_threads(1)
seed = 101
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
dgl.seed(seed)
conf = get_cfg_defaults()
conf.merge_from_file(str(repo / "DeepICER.yaml"))
modelpath = repo / "data/best_model.pth"
assert sha(modelpath) == "1032ebb24ccdd4fbe031b984deeebf730480f03f774536eabcf1463ee575e90b"
model = DeepICER(**conf).cpu()
model.load_state_dict(torch.load(modelpath, map_location="cpu", weights_only=True), strict=True)
model.eval().requires_grad_(False)
go = pd.read_csv(repo / "data/gene_feature_revised.csv", header=None, index_col=0)
cc = pd.read_csv(repo / "data/ccle_filtered.csv", index_col="cell_line")
syms = sorted(go.index)
assert len(set(syms)) == len(syms) == 978 and set(cc.columns) == set(syms)
audit = pd.read_table(A / "models_audit/landmark_order.tsv").sort_values("model_gene_index")
veh = pd.read_table(A / "models_audit/vehicle_primary.tsv")
assert audit.hgnc_id.tolist() == veh.hgnc_id.tolist()
assert set(audit.prnet_gene_symbol) == set(syms)
keep = audit.both_observed.to_numpy(bool)
ref = audit.prnet_gene_symbol.to_numpy(str)
ix = pd.Index(syms).get_indexer(ref[keep])
assert min(ix) >= 0
q = cc.loc[:, ref].values
assert np.isfinite(q).all()
qref = np.median(np.sort(q, axis=1), axis=0)
arr = {}
for cell in cells:
    raw = veh[cell + "_vehicle_linear"].values
    obs = np.isfinite(raw)
    z = np.median(q, axis=0)
    z[obs] = np.interp(
        (rankdata(raw[obs]) - 0.5) / obs.sum(), (np.arange(len(qref)) + 0.5) / len(qref), qref
    )
    arr[cell] = z
cc0 = pd.DataFrame.from_dict(arr, orient="index", columns=ref)
cc0.loc["native"] = cc.loc["MCF7", ref]
print(
    "CCLE vehicle MCF-7 rank correlation",
    spearmanr(cc0.loc["MCF7", ref[keep]], cc0.loc["native", ref[keep]]).statistic,
)
cc0.to_csv(W / "validation/deepicer_basals.tsv", sep="\t")
train = pd.read_csv(repo / "data/cp_cc05_filter_cell_splited.csv").query('random_column=="train"')
print(
    "training conditions",
    train.pert_time.value_counts().to_dict(),
    train.pert_dose.describe().to_dict(),
    flush=True,
)


def main(cell):
    start = time.time()
    ctx = {"native": "MCF7", "exact": "HepaRG", "external": "HepaRG"}.get(
        cell, cell.removeprefix("screen")
    )
    path = C / f"matched_{ctx}.tsv"
    if cell == "exact":
        path = W / "raw/exact_HepaRG.tsv"
    if cell.startswith("screen"):
        path = C / f"screening_{ctx}.tsv"
    if cell == "external":
        path = W / "raw/external_HepaRG.tsv"
    meta = pd.read_table(path)
    if cell.startswith("screen"):
        # Native software excludes molecules with >200 atoms. Never remove atoms to force a fit.
        from rdkit import Chem

        size = (
            meta.drop_duplicates("smiles")
            .set_index("smiles")
            .index.to_series()
            .map(lambda s: Chem.MolFromSmiles(s).GetNumAtoms())
        )
        large = meta.smiles.map(size).gt(200)
        unsupported = meta.loc[large, "parent_key"].unique().tolist()
        assert unsupported == ["NSQLIUXCMFBZME"] and np.flatnonzero(large).min() >= 16896
        meta = meta[~large].reset_index(drop=True)
        print("Excluded native 200-atom limit", unsupported, flush=True)
    assert meta.exposure_h.nunique() == 1
    inp = pd.DataFrame(
        dict(
            cell_iname="native" if cell == "native" else ctx,
            i_SMILES=meta.smiles,
            pert_dose=meta.dose_uM,
            pert_time=meta.exposure_h,
        )
    )
    ds = ICERDataset(inp.index.to_numpy(), inp, go, cc0)

    def run(n, rows):
        dl = torch.utils.data.DataLoader(
            torch.utils.data.Subset(ds, rows),
            batch_size=n,
            shuffle=False,
            num_workers=0,
            collate_fn=graph_collate_func,
        )
        values = []
        keys = []
        with torch.no_grad():
            for graph, features, k in dl:
                scores = model(graph, torch.stack(features), mode="eval")[2]
                assert torch.isfinite(scores).all()
                values.append(scores.cpu().numpy()[:, ix])
                keys.extend(k)
                if len(keys) % 512 == 0:
                    print(cell, len(keys), round(time.time() - start, 1), flush=True)
        assert keys == list(rows), "missing chemical graph"
        return np.concatenate(values)

    cache = W / "tmp" / ("deepicer_" + cell)
    if cell.startswith("screen") or cell == "external":
        cache.mkdir(exist_ok=True)
        parts = []
        h = sha(path)
        for j in range(0, len(inp), 512):
            partial = cache / (str(j) + ".npz")
            if partial.exists():
                with np.load(partial) as z:
                    assert z["sha"].item() == h
                    parts.append(z["y"])
            else:
                parts.append(run(16, range(j, min(j + 512, len(inp)))))
                save_npz(partial, sha=h, y=parts[-1])
                print(cell, j, len(inp), time.time() - start, flush=True)
        y = np.concatenate(parts)
    else:
        y = run(16, range(len(inp)))
    solo = run(1, range(8))
    assert np.max(abs(solo - y[:8])) < 1e-4
    if cell.startswith("screen"):
        from matrices import store, matpath, short

        keys, z = reduce_rows(meta, y, [4, 6, 8])
        assert np.array_equal(pos(keys), np.flatnonzero(cohort_mask("graphscreening")))
        store(matpath("S" + short[ctx] + "DIC"), pos(keys), ranked_delta(z).mean(1))
        save_npz(
            W / "profiles/main" / f"screening_{ctx}_DeepICER.npz",
            model="DeepICER",
            context=ctx,
            scope="screening",
            ids=keys,
            genes=ref[keep],
            levels=[4, 6, 8],
            delta=z,
            request_sha256=sha(path),
            frozen_external=True,
        )
        return
    if cell == "external":
        save_npz(
            W / "profiles/external/DIC.npz",
            ids=meta.parent_key.to_numpy(str),
            genes=ref[keep],
            delta=y,
            request_sha256=sha(path),
        )
        return
    if cell == "exact":
        from matrices import store, matpath

        keys, z = reduce_rows(meta, y, [6])
        store(matpath("EHDIC"), pos(keys), ranked_delta(z[:, 0]))
        save_npz(W / "profiles/exact/DIC.npz", ids=keys, delta=z[:, 0], genes=ref[keep])
        print("exact", len(keys), np.max(abs(solo - y[:8])), flush=True)
        return
    keys, z = reduce_rows(meta, y, [4, 6, 8])
    assert np.isfinite(z).all() and np.all(np.max(np.abs(z[:, 2] - z[:, 0]), axis=1) > 0)
    dest = (
        W / "profiles" / ("native" if cell == "native" else "main") / f"matched_{ctx}_DeepICER.npz"
    )
    save_npz(
        dest,
        model="DeepICER",
        context=ctx,
        scope="matched",
        ids=keys,
        genes=ref[keep],
        levels=[4, 6, 8],
        delta=z,
        request_sha256=sha(path),
        frozen_external=True,
    )
    print("saved", dest, z.shape, "difference at 1 vs 16", np.max(abs(solo - y[:8])), flush=True)


if __name__ == "__main__":
    for arg in args0[1:] or (cells + ["native"]):
        main(arg)
