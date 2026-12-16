"""Run the public MultiDCP ensemble on the exact HepaRG 10 µM, 24 h overlap.
Training and example dose encoders are deliberately kept separate. See the pre-inference note.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from matrices import *
import torch, ast, collections, collections.abc, itertools
from scipy.stats import rankdata
from unittest.mock import patch
from rdkit import RDLogger

D = W / "raw/multidcp"
source = P / "models/additional_v4/MultiDCP"
release = source / "MultiDCP"
sys.path[:0] = [str(release / "models"), str(release / "utils")]
import multidcp

with patch.object(collections, "Iterable", collections.abc.Iterable, create=True):
    import data_utils
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(20261214)
RDLogger.DisableLog("rdApp.*")
files = ["1013rand1.pt", "1013rand2.pt", "1013rand4.pt"]
levels = ["0.04 um", "0.12 um", "0.37 um", "1.11 um", "3.33 um", "10.0 um"]


def registry():
    path = release / "utils/multidcp_ae_utils.py"
    fn = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "initialize_model_registry"
    )
    symbols = {"defaultdict": collections.defaultdict, "torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), symbols)
    params = symbols["initialize_model_registry"]()
    params.update(num_gene=978, pert_idose_input_dim=6, dropout=0.3, linear_encoder_flag=False)
    return params


def models(device):
    params = registry()
    nets = []
    for filename in files:
        p = source / "trained_models" / filename
        sd = torch.load(p, map_location="cpu", weights_only=True)
        model = multidcp.MultiDCP_AE(device=device, model_param_registry=params).double().to(device)
        model.load_state_dict(sd, strict=True)
        model.eval()
        assert all(torch.equal(model.state_dict()[k].cpu(), v) for k, v in sd.items())
        print(filename, sha(p), len(sd), "tensors", flush=True)
        nets.append(model)
    return nets


def axes():
    gem = D / "gene_vector.csv"
    genes = pd.read_csv(gem, index_col=0, header=None)
    assert genes.shape == (978, 128) and genes.index.is_unique
    b = pd.read_table(A / "models_audit/vehicle_primary.tsv").sort_values("model_gene_index")
    assert len(b) == 978 and b.both_observed.sum() == 969
    need = b.loc[b.both_observed, "gene_symbol"].to_numpy(str)
    idx = genes.index.get_indexer(need)
    assert idx.min() >= 0 and len(np.unique(idx)) == 969
    base = D / "adjusted_ccle_tcga_ad_tpm_log2.csv"
    ref = pd.read_csv(base, index_col=0)
    assert ref.shape[1] == 978 and ref.columns.is_unique and set(b.gene_symbol) == set(genes.index)
    # Reference and prediction axes use different generations of HGNC symbols. Resolve by stable IDs.
    hgnc = pd.read_table(
        P / "data/ndma/hgnc_complete_set_google.tsv", usecols=["symbol", "hgnc_id"]
    ).set_index("hgnc_id")
    approved = hgnc.loc[b.hgnc_id, "symbol"].to_numpy()
    names = np.where(b.gene_symbol.isin(ref.columns), b.gene_symbol, approved)
    assert len(set(names)) == 978 and set(names) == set(ref.columns)
    assert sum(names != b.gene_symbol) == 17
    cell_axis = b.assign(cell_column=names).set_index("cell_column").loc[ref.columns]
    assert (D / "signature_train_cell_1.csv.header").exists()
    header = (D / "signature_train_cell_1.csv.header").read_text().strip().split(",")
    assert len(header) == 983 and list(genes.index) == header[5:], (
        header[:7],
        list(genes.index[:2]),
    )
    # Use the same column order as the network's cell input (distinct from the gene attention order).
    r = ref.to_numpy()
    assert np.isfinite(r).all()
    rr = np.median(np.sort(r, axis=1), axis=0)
    raw = cell_axis.HepaRG_vehicle_linear.values
    known = np.isfinite(raw)
    basal = np.median(r, axis=0)
    basal[known] = np.interp(
        (rankdata(raw[known]) - 0.5) / known.sum(), (np.arange(len(rr)) + 0.5) / len(rr), rr
    )
    assert known.sum() >= 969 and np.isfinite(basal).all()
    pd.DataFrame(
        {
            "cell_column": ref.columns,
            "HepaRG": basal,
            "observed": known,
            "gene_row": genes.index.get_indexer(cell_axis.gene_symbol),
            "response_symbol": cell_axis.gene_symbol.to_numpy(),
            "hgnc_id": cell_axis.hgnc_id.to_numpy(),
        }
    ).to_csv(W / "validation/mdcp_basal.tsv", index=False, sep="\t")
    # Recreate the training one-hot under the exact source function with two known cells and all doses.
    ft = np.array([["row", "trt_cp", str(ref.index[j % 2]), c] for j, c in enumerate(levels)])
    raw, t0, *_ = data_utils.transform_to_tensor_per_dataset(
        ft, np.ones((len(ft), 978)), {"row": "C"}, torch.device("cpu"), str(base)
    )
    assert torch.equal(raw["cell_id"][0], torch.from_numpy(r[0].astype("f8")))
    hot = raw["pert_idose"].numpy()
    assert np.array_equal(hot, np.eye(6)[[sorted(levels).index(c) for c in levels]])
    assert int(np.argmax(hot[-1])) == 4
    train = pd.read_table(D / "training_keys.tsv", header=None)
    assert set(levels) <= set(train[4])
    return basal, gem, need, idx


def graphs(smiles, dev):
    mol = data_utils.convert_smile_to_feature([smiles], dev)
    mask = data_utils.create_mask_feature(mol, dev)
    assert mask.shape[0] == 1 and (mask > 0).all()
    return mol, mask


@torch.inference_mode()
def call(models, basal, gene, smiles, device, place):
    graph, mask = graphs(smiles, device)
    v = torch.eye(6, dtype=torch.float64, device=device)[[place]]
    a = []
    for model in models:
        result, state = model(
            input_cell_gex=basal,
            input_drug=graph,
            input_gene=gene,
            mask=mask,
            input_pert_idose=v,
            job_id="perturbed",
        )
        a.append(result)
    return torch.cat(a).cpu().numpy()


def main(test):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = models(device)
    data = pd.read_table(W / "raw/exact_HepaRG.tsv").sort_values("parent_key")
    assert (data.dose_uM == 10.0).all() and (data.exposure_h == 24).all()
    assert data.groupby("parent_key").smiles.nunique().max() == 1
    rows = data.drop_duplicates("parent_key")
    assert len(rows) == 1000 and np.array_equal(
        pos(rows.parent_key), np.flatnonzero(cohort_mask("exact"))
    )
    if test:
        # A guard for single-atom graphs used in some EPA records. No measurements or scores are written.
        for s in rows.smiles:
            graphs(s, torch.device("cpu"))
        print("All molecular graphs valid", len(rows))
        return
    baseline, gem, need, idx = axes()
    gene = data_utils.read_gene(gem, device)
    assert gene.shape == (978, 128)
    base = torch.as_tensor(baseline, device=device, dtype=torch.float64)[None, :]
    with np.load(root / "exact/M.npz") as truth:
        assert np.array_equal(truth["ids"], rows.parent_key) and np.array_equal(
            truth["genes"], need
        )
    i = 0
    for name, code in [("MDCP", 4), ("MDCPdemo", 5)]:
        chunks = []
        for j, s in enumerate(rows.smiles):
            r = call(nets, base, gene, s, device, code)
            assert r.shape == (3, 978) and np.isfinite(r).all()
            if j in [0, 119, 646]:
                assert np.array_equal(r, call(nets, base, gene, s, device, code))
            if (j + 1) % 100 == 0:
                print(name, j + 1, flush=True)
            chunks.append(r[:, idx])
        array = np.stack(chunks)
        avg = array.mean(axis=1).astype("f4")
        assert avg.shape == (1000, 969) and (np.std(avg, axis=0) > 0).all()
        if i:
            assert np.min(np.max(abs(avg - prior), axis=1)) > 0
        prior = avg
        i += 1
        save_npz(
            root / "exact" / (name + ".npz"),
            ids=rows.parent_key.to_numpy(str),
            delta=avg,
            genes=need,
            checkpoints=np.array(files),
            position=code,
            per_checkpoint=array.astype("f4"),
        )
        store(matpath("EH" + name), pos(rows.parent_key), ranked_delta(avg))


if __name__ == "__main__":
    main("--test" in sys.argv)
