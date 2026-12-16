"""Common selection and refit rules. All arrays are indexed by compound, not well."""

import copy, json, math, random
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

D = Path(__file__).resolve().parent
P = json.loads((D / "protocol.json").read_text())
OPT = P["fit"]


def split_indices(frame, outer, inner=None):
    """Separate fit/validation and outer evaluation before any data-dependent transform."""
    if outer not in range(1, 6) or (inner is not None and inner not in range(1, 5)):
        raise ValueError("fold index")
    if not frame.parent_key.is_unique:
        raise ValueError("duplicate compound")
    if frame.parent_key.isna().any() or frame.split_group.isna().any():
        raise ValueError("missing parent or group")
    test = (frame.outer_fold == outer).to_numpy()
    if not frame.outer_fold.isin(range(1, 6)).all():
        raise ValueError("invalid outer fold assignment")
    if inner is not None or "inner_" + str(outer) in frame:
        codes = frame["inner_" + str(outer)]
        if not codes.isin(range(5)).all() or not np.array_equal(codes.eq(0).to_numpy(), test):
            raise ValueError("invalid inner fold assignment")
    val = (
        (frame["inner_" + str(outer)] == inner).to_numpy() if inner else np.zeros(len(frame), bool)
    )
    if (test & val).any():
        raise ValueError("outer/inner row overlap")
    sets = [np.flatnonzero(s) for s in (~(test | val), val, test)]
    g = [set(frame.iloc[i].split_group) for i in sets]
    if (g[0] & g[1]) or (g[0] & g[2]) or (g[1] & g[2]):
        raise ValueError("scaffold in multiple partitions")
    return tuple(sets)


def response_readout():
    return make_pipeline(StandardScaler(), LogisticRegression(**P["fixed_readout"]))


def tanimoto(a, b):
    # Casting avoids overflow in binary fingerprint products.
    a, b = np.asarray(a, dtype="f4"), np.asarray(b, dtype="f4")
    cross = a @ b.T
    return np.clip(cross / np.maximum(a.sum(1)[:, None] + b.sum(1)[None, :] - cross, 1), 0, 1)


def structural_scores(name, x, y, train, query, value, seed=101):
    """Base scores. Never pass the evaluation fold to a fitted transform."""
    tr, te = x[train], x[query]
    labels = y[train]
    if len(np.unique(labels)) != 2:
        raise ValueError("single-class training data")
    if name == "LR":
        m = make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=3000))
    elif name == "kNN":
        m = KNeighborsClassifier(n_neighbors=value, metric="precomputed")
        tr, te = 1 - tanimoto(tr, tr), 1 - tanimoto(te, tr)
    elif name == "SVM":
        m = SVC(C=value, kernel="precomputed")
        tr, te = tanimoto(tr, tr), tanimoto(te, tr)
    elif name == "RF":
        m = RandomForestClassifier(
            n_estimators=P["qsar_grid"]["rf_trees"],
            min_samples_leaf=value,
            n_jobs=1,
            random_state=seed,
        )
    else:
        raise KeyError(name)
    m.fit(tr, labels)
    return m.decision_function(te) if name == "SVM" else m.predict_proba(te)[:, 1]


def rna_baseline(name, fp, delta, train, query):
    """delta has one row per compound. One call per exposure context/level."""
    train, query = np.asarray(train), np.asarray(query)
    if set(train) & set(query):
        raise ValueError("RNA leakage")
    x, xt = fp[train].astype("f4"), fp[query].astype("f4")
    t = delta[train]
    if name == "zero":
        return np.zeros((len(query), t.shape[1]))
    if name == "mean":
        return np.repeat(t.mean(0, keepdims=True), len(query), axis=0)
    if name == "1NN":
        return t[tanimoto(xt, x).argmax(1)]
    if name == "ridge":
        return (
            Ridge(alpha=P["features"]["rna_ridge_alpha"], solver="cholesky").fit(x, t).predict(xt)
        )
    raise KeyError(name)


class Adapter(nn.Module):
    """Rank-32 identity-initialized correction of one signed-rank profile per parent."""

    def __init__(self, width):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Linear(width, OPT["bottleneck"]), nn.ReLU(), nn.Linear(OPT["bottleneck"], width)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        z = x + self.residual(x)
        return self.head(z).flatten(), z


class Direct(nn.Module):
    """For a fold-specific structure/basal/condition matrix, no RNA target."""

    def __init__(self, width):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(width, OPT["bottleneck"]), nn.ReLU(), nn.Linear(OPT["bottleneck"], 1)
        )

    def forward(self, x):
        return self.head(x).flatten(), None


class GraphClassifier(nn.Module):
    """Chemprop v2 directed bond encoder and mean pooling with the common loop."""

    def __init__(self):
        from chemprop import nn as cn

        super().__init__()
        cfg = P["qsar_grid"]
        self.enc = cn.BondMessagePassing(d_h=cfg["dmpnn_hidden"], depth=cfg["dmpnn_depth"])
        self.pool = cn.MeanAggregation()
        self.head = nn.Linear(cfg["dmpnn_hidden"], 1)

    def forward(self, b):
        return self.head(self.pool(self.enc(b), b.batch)).flatten(), None


def graph_table(smiles):
    import chemprop as cp
    from rdkit import Chem

    feat = cp.featurizers.SimpleMoleculeMolGraphFeaturizer()
    return [feat(Chem.MolFromSmiles(s)) for s in smiles]


def batches(x, device):
    if isinstance(x, list):
        from chemprop.data import BatchMolGraph

        def select(ix):
            b = BatchMolGraph([x[i] for i in ix])
            b.to(device)
            return b
    else:

        def select(ix):
            return torch.as_tensor(x[ix], dtype=torch.float32, device=device)

    return select


def loss_value(pred, kind, labels, measured, ids, device):
    logits, response = pred
    if kind not in ("rna", "label", "joint"):
        raise ValueError("unknown objective")
    if kind in ("label", "joint"):
        y = torch.as_tensor(labels[ids], dtype=torch.float32, device=device)
        if not torch.isfinite(y).all() or not ((y == 0) | (y == 1)).all():
            raise ValueError("invalid assay labels")
        bce = F.binary_cross_entropy_with_logits(logits, y)
        if kind == "label":
            return bce
    if measured is None or response is None:
        raise ValueError("RNA target required")
    target = torch.as_tensor(measured[ids], dtype=torch.float32, device=device)
    if target.shape != response.shape:
        raise ValueError("RNA shape mismatch")
    if not torch.isfinite(target).all():
        raise ValueError("nonfinite RNA target")
    mse = F.mse_loss(response, target)
    if kind == "rna":
        return mse
    return OPT["alpha_rna"] * mse + (1 - OPT["alpha_rna"]) * bce


@dataclass
class Stop:
    """Track the true minimum separately from improvements resetting patience.

    update() keeps the historical (patience_reset, done) return signature.
    A strict new minimum always wins the checkpoint, including the last epoch.
    The patience anchor moves only when the cumulative gain exceeds min_delta.
    """

    best: float = math.inf
    epoch: int = 0
    stale: int = 0
    anchor: float = math.inf

    def update(self, val, epoch):
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite objective")
        if val < self.best:
            self.best, self.epoch = val, epoch
        reset = val < self.anchor - OPT["min_delta"]
        if reset:
            self.anchor, self.stale = val, 0
        else:
            self.stale += 1
        return reset, self.stale >= OPT["patience"]


def _ids(ids, size):
    ids = np.asarray(ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("require one-dimensional integer row indices")
    if np.any(ids < 0) or np.any(ids >= size) or len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate or out-of-range row index")
    return ids.astype(np.intp, copy=False)


def _group_set(groups, idx):
    keys = set()
    for i in idx:
        g = groups[i]
        if (
            g is None
            or (isinstance(g, (float, np.floating)) and not np.isfinite(g))
            or str(g).strip() in ("", "<NA>", "NaT")
        ):
            raise ValueError("missing group key")
        keys.add(g)
    return keys


def _budget():
    # The configured 100 is the *initial* ceiling. There are two extensions.
    block = OPT["max_epochs"]
    if (
        isinstance(block, bool)
        or not isinstance(block, (int, np.integer))
        or block <= 0
        or OPT["patience"] <= 0
        or not math.isfinite(OPT["min_delta"])
        or OPT["min_delta"] < 0
    ):
        raise ValueError("invalid early stopping policy")
    return int(block), int(block) * 3


def fit_neural(
    build, x, labels, measured, kind, train, val, groups, seed, device="cpu", refit_epochs=None
):
    """Select on the supplied validation group or refit for an exact fixed budget.

    Only training and validation indices may supply data. For RNA-only fits,
    labels may be None and are never inspected. No validation for fixed refits.
    """
    if kind not in ("rna", "label", "joint"):
        raise ValueError("unknown objective")
    block, cap = _budget()
    n = len(x)
    train, val = _ids(train, n), _ids(val, n)
    selecting = refit_epochs is None
    if selecting != bool(len(val)):
        raise ValueError("validation only for inner selection")
    if not selecting and (
        isinstance(refit_epochs, bool)
        or not isinstance(refit_epochs, (int, np.integer))
        or not 0 <= refit_epochs <= cap
    ):
        raise ValueError("invalid refit epoch")
    groups = np.asarray(groups, dtype=object)
    if not len(train) or groups.shape != (n,):
        raise ValueError("training rows or group count")
    tg, vg = _group_set(groups, train), _group_set(groups, val)
    if tg & vg:
        raise ValueError("scaffold overlap")
    if kind != "rna":
        if labels is None or len(labels) != n:
            raise ValueError("labels required")
        for idx in (train, val):
            y = np.asarray(labels[idx])
            if y.shape != (len(idx),) or not np.isin(y, [0, 1]).all():
                raise ValueError("invalid assay labels")
        if len(np.unique(labels[train])) != 2:
            raise ValueError("one training class")
    if kind != "label" and (measured is None or len(measured) != n):
        raise ValueError("RNA target required")
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    net = build().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=OPT["lr"], weight_decay=OPT["weight_decay"])
    take = batches(x, device)

    def run(ids, fit):
        net.train(fit)
        total = 0.0
        step = OPT["batch_compounds"]
        if fit:
            ids = rng.permutation(ids)
        with torch.set_grad_enabled(fit):
            for j in range(0, len(ids), step):
                idx = ids[j : j + step]
                batch = take(idx)
                if isinstance(batch, torch.Tensor) and not torch.isfinite(batch).all():
                    raise FloatingPointError("nonfinite model input")
                pred = net(batch)
                if any(t is not None and not torch.isfinite(t).all() for t in pred):
                    raise FloatingPointError("nonfinite model output")
                value = loss_value(pred, kind, labels, measured, idx, device)
                if not torch.isfinite(value):
                    raise FloatingPointError("nonfinite objective")
                if fit:
                    opt.zero_grad(set_to_none=True)
                    value.backward()
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), OPT["clip_norm"], error_if_nonfinite=True
                    )
                    opt.step()
                total += value.detach().item() * len(idx)
        if not math.isfinite(total):
            raise FloatingPointError("nonfinite epoch sum")
        return total / len(ids)

    stop = Stop()
    history = []  # (epoch, mean online training objective, mean validation objective)
    checkpoints = []
    resets = []
    extensions = []
    best = None
    if selecting and isinstance(net, Adapter):
        initial = run(val, False)
        stop.update(initial, 0)
        best = copy.deepcopy(net.state_dict())
        history.append((0, None, initial))
        checkpoints.append(0)
        resets.append(0)
    epochs_run = 0
    limit = block if selecting else int(refit_epochs)
    reason = "hard_cap" if selecting else "fixed_refit"
    while epochs_run < limit:
        epochs_run += 1
        tr = run(train, True)
        loss = run(val, False) if selecting else None
        history.append((epochs_run, tr, loss))
        if selecting:
            reset, done = stop.update(loss, epochs_run)
            if reset:
                resets.append(epochs_run)
            if stop.epoch == epochs_run:
                best = copy.deepcopy(net.state_dict())
                checkpoints.append(epochs_run)
            if done:
                reason = "patience"
                break
            if epochs_run == limit and limit < cap:
                limit += block
                extensions.append(limit)
    restored = None
    if selecting:
        if best is None:
            raise RuntimeError("missing checkpoint")
        net.load_state_dict(best, strict=True)
        restored = run(val, False)
        if not math.isclose(restored, stop.best, rel_tol=0, abs_tol=1e-6):
            raise RuntimeError("checkpoint restore failed")
    if any(not torch.isfinite(t).all() for t in net.state_dict().values()):
        raise FloatingPointError("nonfinite parameters or buffers")
    objective = {"rna": "MSE", "label": "BCEWithLogits", "joint": "weighted MSE + BCEWithLogits"}[
        kind
    ]
    return net.eval(), dict(
        selected_epoch=stop.epoch if selecting else int(refit_epochs),
        best_loss=stop.best if selecting else None,
        history=history,
        seed=seed,
        objective=objective,
        kind=kind,
        alpha_rna=OPT["alpha_rna"] if kind == "joint" else None,
        mode="selection" if selecting else "refit",
        stop_reason=reason,
        unresolved=reason == "hard_cap",
        train_n=len(train),
        val_n=len(val),
        train_groups=len(tg),
        val_groups=len(vg),
        epochs_run=epochs_run,
        initial_ceiling=block,
        hard_cap=cap,
        extensions=extensions,
        patience=OPT["patience"],
        min_delta=OPT["min_delta"],
        stale=stop.stale if selecting else None,
        checkpoint_epochs=checkpoints,
        patience_reset_epochs=resets,
        restored_loss=restored,
    )


def median_epoch(epochs):
    if len(epochs) != P["split"]["inner"]:
        raise ValueError("need all inner folds")
    if any(
        isinstance(e, bool) or not isinstance(e, (int, np.integer)) or not 0 <= e <= _budget()[1]
        for e in epochs
    ):
        raise ValueError("invalid epoch in median")
    return math.ceil(float(np.median(epochs)))


def stack(oof, labels, raw, groups, source_fold, fold_by_row):
    """Fit score fusion using aligned out-of-fold (OOF) probabilities/scores."""
    if not (np.asarray(source_fold) == np.asarray(fold_by_row)).all():
        raise ValueError("invalid OOF assignment")
    if np.asarray(source_fold).min() < 1 or not np.isfinite(oof).all():
        raise ValueError("invalid OOF")
    if len(groups) != len(labels) or len(labels) != len(source_fold):
        raise ValueError("length")
    if any(
        len(np.unique(np.asarray(source_fold)[np.asarray(groups) == g])) != 1 for g in set(groups)
    ):
        raise ValueError("group split")
    return response_readout().fit(oof, labels).predict_proba(raw)[:, 1]
