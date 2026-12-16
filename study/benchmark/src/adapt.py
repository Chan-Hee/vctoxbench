"""Assay-specific residual adaptation within paired assessment and calibration partitions."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from readout import *
import torch, copy, random
from torch.nn import functional as F
from training import Stop, Adapter, Direct
import hashlib

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
modes = {"rna": "RNA", "label": "Label", "joint": "Joint", "direct": "Direct", "head": "Head"}


def fitone(d, tr, va, seed, steps=None):
    validate = steps is None
    assert len(tr) > 0 and validate == bool(len(va))
    assert not np.intersect1d(groups[tr], groups[va]).size
    assert np.all(d.split.y[np.r_[tr, va]] != -1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = (Direct if d.mode == "direct" else Adapter)(d.x.shape[1])
    if d.mode == "head":
        net.residual.requires_grad_(False)
        with torch.no_grad():
            ix = torch.as_tensor(tr[:8])
            assert torch.equal(net(d.x[ix])[1], d.x[ix])
    pars = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=3e-4, weight_decay=1e-4, fused=True)
    stop = Stop()
    hist = []
    done = False

    def loss(ix):
        h, v = net(d.x[ix])
        m = d.mode
        if m != "rna":
            bce = F.binary_cross_entropy_with_logits(h, d.y[ix])
        if m in ["label", "direct", "head"]:
            return bce
        mse = F.mse_loss(v, d.t[ix])
        if m == "joint":
            return 0.5 * mse + 0.5 * bce
        return mse

    va0 = torch.from_numpy(va)

    @torch.no_grad()
    def val():
        net.eval()
        return loss(va0).item()

    if validate and d.mode != "direct":
        z = val()
        stop.update(z, 0)
        best = copy.deepcopy(net.state_dict())
        hist.append([0, None, z])
    k = 0
    for k in range(1, 1 + (1500 if validate else steps)):
        order = torch.from_numpy(rng.permutation(tr))
        net.train()
        total = 0.0
        gmax = 0.0
        for ix in order.split(64):
            opt.zero_grad(set_to_none=True)
            z = loss(ix)
            total += z.detach().item() * len(ix)
            z.backward()
            gmax = max(
                gmax, torch.nn.utils.clip_grad_norm_(pars, 1.0, error_if_nonfinite=True).item()
            )
            opt.step()
        mse = val() if validate else None
        hist.append([k, total / len(tr), mse, gmax])
        if validate:
            _, done = stop.update(mse, k)
            if stop.epoch == k:
                best = copy.deepcopy(net.state_dict())
            if done:
                break
    if validate:
        assert done, "nonconvergent validation"
        net.load_state_dict(best)
        recovered = val()
        assert abs(recovered - stop.best) < 1e-6
    log = dict(
        seed=seed,
        history=hist,
        n=len(tr),
        nv=len(va),
        best=stop.best if validate else None,
        restored=recovered if validate else None,
        epochs=k,
        selected=stop.epoch if validate else steps,
        status=("patience" if done else "hard_cap") if validate else "refit",
    )
    return net.eval(), log


@lru_cache(maxsize=24)
def shared(key):
    v = getmat(key)
    return torch.from_numpy(v)


class Set:
    def __init__(self, spl, context, model, mode):
        self.split = spl
        self.context = context
        self.mode = mode
        self.model = model
        self.y = torch.from_numpy(spl.y.astype("f4"))
        self.t = shared(context + "M") if mode in ["rna", "joint"] else None
        if mode != "direct":
            self.x = shared(context + model)
        else:
            self.x = torch.cat([shared(model), shared(context + "Dose")], dim=1)
        assert torch.isfinite(self.x[spl.sel]).all()
        if self.t is not None:
            assert torch.isfinite(self.t[spl.sel]).all()
        self.col = context + modes[mode] + model
        self.path = W / "local" / self.col / spl.key

    def nest(self, ex):
        s = self.split
        path = self.path / (key(ex) + ".npz")
        rec = path.with_suffix(".json")
        tr, te = s.parts(ex)
        if path.exists() and rec.exists():
            with np.load(path) as z:
                assert np.array_equal(z["ix"], te) and np.array_equal(z["train"], tr)
            return
        cv = []
        inner = []
        folds = []
        for j, va in s.blocks.items():
            if j in ex:
                continue
            a = tr[s.fold[tr] != j]
            n = []
            assert not np.intersect1d(groups[va], groups[te]).size
            for seed in seeds:
                net, log = fitone(self, a, va, seed)
                n.append(log["selected"])
                cv.append(dict(log, val=j))
            inner.append(n)
            folds.append(j)
        selected = np.ceil(np.median(inner, axis=0)).astype(int)
        fts = []
        scores = []
        refits = []
        for steps, seed in zip(selected, seeds):
            net, record = fitone(self, tr, np.array([], dtype="i8"), seed, int(steps))
            refits.append(record)
            with torch.no_grad():
                h, v = net(self.x[te])
                if self.mode != "rna":
                    scores.append(h.sigmoid().numpy())
                if self.mode not in ["direct", "head"]:
                    fts.append(v.numpy())
        z = dict(ix=te, train=tr)
        if fts:
            z["z"] = np.mean(fts, axis=0)
        if scores:
            z["head"] = np.mean(scores, axis=0)
        assert all(np.isfinite(v).all() for v in z.values())
        save_json(
            rec,
            dict(
                branch=self.col,
                key=s.key,
                ex=ex,
                refit=refits,
                validation=cv,
                inner=folds,
                epochs=selected,
            ),
        )
        save_npz(path, **z)

    def finish(self):
        s = self.split
        if self.mode not in ["direct", "head"]:
            cache = {}

            def fetch(_, col, ex):
                k = key(ex)
                if k not in cache:
                    with np.load(self.path / (k + ".npz")) as v:
                        cache[k] = (v["ix"], v["z"])
                return cache[k]

            fit_fold_feature(s, fetch, [self.col], self.col)
        if self.mode != "rna":
            p = np.full((N, 1), np.nan)
            for ex in exclusions[:5]:
                with np.load(self.path / (key(ex) + ".npz")) as v:
                    p[v["ix"], 0] = v["head"]
            tag = self.col + ("head" if self.mode not in ["direct", "head"] else "")
            u = np.full((5, 1), -1.0)
            u[0] = np.mean([roc_auc_score(s.y[v], p[v, 0]) for v in s.blocks.values()])
            commit(s, tag, [tag], p, u)


def tasks(sets, models, objectives):
    return [
        (c, e, i, h, model, mode)
        for c, e, i in tasklist(sets)
        for h in contexts(c)
        for model in models
        for mode in objectives
    ]


def run_local(args):
    c, e, i, h, m, k = args
    d = Set(Split(c, e, i), h, m, k)
    now = time.time()
    for ex in exclusions if k not in ["direct", "head"] else exclusions[:5]:
        d.nest(ex)
    d.finish()
    return (d.col, d.split.key, round(time.time() - now, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cohorts", nargs="+", default=cells)
    p.add_argument("--models", nargs="+", default=list(fixed))
    p.add_argument("--modes", nargs="+", default=["rna", "label", "joint"])
    p.add_argument("-j", type=int, default=5)
    p.add_argument("--slice", nargs=2, type=int, default=(0, 1))
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    jobs = tasks(a.cohorts, a.models, a.modes)[a.slice[0] :: a.slice[1]][: a.limit]
    assert all(bool(z[-1] == "direct") == bool(z[-2] in structs) for z in jobs)
    t0 = time.time()
    print("tasks", a, len(jobs), flush=True)
    if a.j == 1:
        for job in jobs:
            print(run_local(job), flush=True)
    else:
        with mp.get_context("fork").Pool(a.j) as pool:
            for k, v in enumerate(pool.imap_unordered(run_local, jobs, chunksize=1)):
                print(k + 1, len(jobs), round(time.time() - t0, 1), v, flush=True)
