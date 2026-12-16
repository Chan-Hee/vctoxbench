"""Drug response training nested below the cross-fitted assay readout.
Every output prediction has an explicit fitting and query assignment.
"""

import os, sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from rna_models import *
import argparse, time, gc, itertools, random, copy, hashlib
from training import Stop

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def seedall(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def subkey(ex):
    return "x" + "".join(map(str, sorted(ex)))


def anchors(x):
    return hashlib.sha256(x.astype("<i8").tobytes()).hexdigest()


def batched_indices(d, ix):
    # Same shuffle unit across models. All contexts of each parent remain in one batch.
    unique = d.scope(ix)
    by = d.positions[unique]
    assert np.array_equal(np.sort(by[by < d.n]), ix)
    return by


def block_indices(d, ix, by, rng):
    p = by[rng.permutation(len(by))]
    # Pre-pack row indices on device once per epoch. Empty positions are removed, never imputed.
    n = (p < d.n).sum(1)
    offsets = np.cumsum(n)[63::64].tolist()
    if not offsets or offsets[-1] != len(ix):
        offsets.append(len(ix))
    sel = torch.as_tensor(p[p < d.n], device=d.dev)
    return [sel[k:j] for k, j in zip([0] + offsets[:-1], offsets)]


@torch.no_grad()
def infer(net, d, te):
    net.eval()
    ix = torch.as_tensor(te, device=d.dev)
    return torch.cat([d.output(net(d, take), take) for take in ix.split(256)], dim=0)


@torch.no_grad()
def objective(net, d, va):
    pred = infer(net, d, va)
    y = d.train_y[va]
    v = (pred - y).square().flatten(1).mean(1)
    return ((v * d.weight[va]).sum() / d.weight[va].sum()).item()


def learn(d, tr, va, seed, lr, refit=None, build=None, epoch0=None):
    sel = refit is None
    assert (sel == bool(len(va))) and len(tr) > 0
    assert not np.intersect1d(groups[d.mol[tr]], groups[d.mol[va]]).size
    seedall(seed)
    rng = np.random.default_rng(seed)
    d.train_parts(tr)
    net = (build or make)(d)
    pars = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=lr, weight_decay=1e-4, fused=True)
    stop = Stop()
    hist = []
    warm = d.integrated if epoch0 is None else epoch0
    cap = 1500 if sel else int(refit)
    restore = None
    best = None
    if sel and warm:
        val = objective(net, d, va)
        stop.update(val, 0)
        hist.append([0, None, val])
        best = copy.deepcopy(net.state_dict())
    by = batched_indices(d, tr)
    ep = 0
    for ep in range(1, cap + 1):
        net.train()
        tot = torch.zeros(2, device=d.dev)
        normlist = []
        for ix in block_indices(d, tr, by, rng):
            opt.zero_grad(set_to_none=True)
            z = d.output(net(d, ix), ix)
            v = (z - d.train_y[ix]).square().flatten(1).mean(1)
            w = d.weight[ix]
            err = (v * w).sum()
            loss = err / w.sum()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(pars, 1.0)
            normlist.append(norm.detach())
            opt.step()
            tot += torch.stack([err.detach(), w.sum()])
        peak = torch.stack(normlist).max()
        val = objective(net, d, va) if sel else None
        trace = torch.stack([tot[0] / tot[1], tot[1], peak]).cpu().numpy()
        assert np.isfinite(trace).all() and abs(trace[1] - len(by)) < 1e-4
        hist.append([ep, float(trace[0]), val, float(trace[2])])
        if sel:
            _, done = stop.update(val, ep)
            if stop.epoch == ep:
                best = copy.deepcopy(net.state_dict())
            if done:
                break
    if sel:
        assert done and best is not None
        net.load_state_dict(best, strict=True)
        restore = objective(net, d, va)
        assert abs(restore - stop.best) <= 1e-6
    assert torch.stack([torch.isfinite(p).all() for p in net.parameters()]).all()
    info = dict(
        seed=seed,
        train_n=len(tr),
        val_n=len(va),
        n_parents=len(by),
        tr_hash=anchors(tr),
        va_hash=anchors(va),
        lr=lr,
        history=hist,
        best_loss=stop.best if sel else None,
        restored=restore,
        epoch=stop.epoch if sel else refit,
        actual=ep,
        mode=("patience" if done else "hard_cap") if sel else "refit",
    )
    return net.eval(), info


def rgrid(name):
    if name in ("PRnet", "Perturbed-GE-LDM", "DeepICER"):
        return [3e-4]
    if name == "LoRA":
        return [1e-5, 2e-5, 5e-5]
    center = 1e-3 if name == "chemCPA" else 3e-4
    return [center / 3, center, center * 3]


def split(d, o, ex):
    code = folds[d.mol, o]
    tr = np.flatnonzero((code > 0) & ~np.isin(code, ex))
    te = np.flatnonzero(code == 0 if not ex else np.isin(code, ex))
    assert not np.intersect1d(groups[d.mol[tr]], groups[d.mol[te]]).size
    return code, tr, te, [j for j in range(1, 5) if j not in ex]


def model_path(name, o, ex, perm=False):
    return W / "rna" / ("perm" if perm else "main") / name / str(o) / subkey(ex)


def nest(d, o, ex, save_state=False, control=None):
    name = d.name if control is None else control.name
    path = model_path(name, o, ex, d.permuted)
    path.mkdir(parents=True, exist_ok=True)
    code, tr, te, blocks = split(d, o, ex)
    if (path / "response.npz").exists() and (path / "selection.json").exists():
        with np.load(path / "response.npz") as z:
            assert np.array_equal(z["tr"], tr) and np.array_equal(z["te"], te)
        return
    perf = []
    times = []
    trials = {}
    tic = time.time()
    rates = rgrid(name)

    def cv(lr, idx):
        reports = []
        for j in blocks:
            a = tr[code[tr] != j]
            b = tr[code[tr] == j]
            assert len(a) > 0 and len(b) > 0 and not set(a) & set(te)
            for seed in seeds:
                p = path / f"cv_{idx}_{j}_{seed}.json"
                if p.exists():
                    rec = json.loads(p.read_text())
                    assert (
                        rec["tr_hash"] == anchors(a)
                        and rec["va_hash"] == anchors(b)
                        and rec["lr"] == lr
                    )
                else:
                    args = control.kwargs(d, o, ex, j, seed) if control is not None else {}
                    net, rec = learn(d, a, b, seed, lr, **args)
                    if save_state:
                        torch.save(net.state_dict(), path / f"cv_{idx}_{j}_{seed}.pt")
                    save_json(p, rec)
                    del net
                reports.append(rec)
        trials[idx] = reports
        perf.append(float(np.mean([r["best_loss"] for r in reports])))
        times.append(np.array([r["epoch"] for r in reports]).reshape(-1, len(seeds)))

    for idx, lr in enumerate(rates):
        cv(lr, idx)
    if len(rates) > 1:
        win = np.argmin(perf)
        extra = None
        if win == 0 and perf[0] < perf[1]:
            extra = rates[0] / (2 if name == "LoRA" else 3)
        if win == len(rates) - 1 and perf[-1] < perf[-2]:
            extra = rates[-1] * (2 if name == "LoRA" else 3)
        if extra:
            rates.append(extra)
            cv(extra, len(rates) - 1)
    best = int(np.argmin(perf))
    selected = np.ceil(np.median(times[best], axis=0)).astype(int)
    y = []
    reruns = []
    for z, seed in enumerate(seeds):
        args = control.kwargs(d, o, ex, None, seed) if control is not None else {}
        net, rec = learn(
            d, tr, np.array([], dtype=int), seed, rates[best], refit=int(selected[z]), **args
        )
        reruns.append(rec)
        if save_state:
            torch.save(net.state_dict(), path / f"refit_{seed}.pt")
        pred = d.deploy(net, te) if hasattr(d, "deploy") else infer(net, d, te).cpu().numpy()
        assert np.isfinite(pred).all() and pred.shape == d.response[te].shape
        y.append(pred)
        del net
    if save_state:
        # Only the chosen decoder is needed to test the matched LoRA. Preserve selection logs for all.
        for idx in range(len(rates)):
            if idx != best:
                for p in path.glob(f"cv_{idx}_*.pt"):
                    p.unlink()
    score = dict(
        name=name,
        outer=o,
        ex=list(ex),
        tr_hash=anchors(tr),
        te_hash=anchors(te),
        rates=rates,
        mse=perf,
        selected=best,
        refit_epochs=selected,
        refits=reruns,
        n_capped=sum(r["mode"] == "hard_cap" for v in trials.values() for r in v),
        seconds=round(time.time() - tic, 2),
        perm=d.permuted,
    )
    save_json(path / "selection.json", score)
    save_npz(
        path / "response.npz",
        tr=tr,
        te=te,
        ctx=d.ctx[te],
        mol=d.mol[te],
        mean=np.mean(y, axis=0),
        dispersion=np.std(y, axis=0).mean(-1),
        prior=d.prior.cpu().numpy(),
    )
    print(
        name,
        o,
        subkey(ex),
        len(te),
        "select",
        best,
        "epochs",
        selected.tolist(),
        "capped",
        score["n_capped"],
        score["seconds"],
        "s",
        flush=True,
    )


def run():
    cli = argparse.ArgumentParser()
    cli.add_argument("models", nargs="+")
    cli.add_argument("--perm", action="store_true")
    cli.add_argument("--slice", nargs=2, type=int, default=[0, 1])
    cli.add_argument("--limit", type=int)
    cli.add_argument(
        "--start", type=int, default=0, help="skip this many tasks before taking a slice"
    )
    a = cli.parse_args()
    exlist = [e for size in (0, 1, 2) for e in itertools.combinations(range(1, 5), size)]
    # Full training partition first to make all outer-retrieval diagnostics available before cross-fitting finishes.
    jobs = [(o, e) for e in exlist for o in range(1, 6)][a.start :][a.slice[0] :: a.slice[1]][
        : a.limit
    ]
    for name in a.models:
        if name == "LoRA":
            from cell_weight import Controller

            control = Controller()
            d = Data("CellGemma")
        else:
            control = None
            d = Data(name, permuted=a.perm)
        print("begin", name, len(jobs), flush=True)
        for o, ex in jobs:
            nest(d, o, ex, save_state=name == "CellGemma" and not a.perm, control=control)
        del d
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
