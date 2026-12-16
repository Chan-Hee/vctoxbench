"""Chemprop D-MPNN with cached bond inputs. No mixing of graph nodes across compounds.
The calculation is checked against the native graph implementation before every run.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from base import *
import time, math, copy, random, argparse, gc
from itertools import combinations
import torch
from torch import nn
from torch.nn import functional as F
import training
from training import GraphClassifier, Stop
from chemprop.data import BatchMolGraph

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
B = cfg["fit"]["batch_compounds"]
assert B == 64
DEV = "cuda"


class GraphData:
    def __init__(self, gs):
        self.gs = gs
        nv = np.array([len(g.V) for g in gs])
        ne = np.array([len(g.E) for g in gs])
        self.nv, self.ne = nv, ne
        self.osv = np.cumsum(nv) - nv
        self.ose = np.cumsum(ne) - ne
        self.src, self.dst = np.hstack([g.edge_index for g in gs]).astype(np.int64)
        self.rev = np.concatenate([g.rev_edge_index for g in gs]).astype(np.int64)
        V = np.concatenate([g.V for g in gs])
        E = np.concatenate([np.concatenate([g.V[g.edge_index[0]], g.E], axis=1) for g in gs])
        self.V = torch.tensor(V, dtype=torch.float, device=DEV)
        self.E = torch.tensor(E, dtype=torch.float, device=DEV)

    def pack(self, ix, v, e):
        # Reserve one trailing dummy vertex, edge and pool. None belongs to a real parent.
        n = len(ix)
        assert n <= B
        nv, ne = self.nv[ix], self.ne[ix]
        N, K = nv.sum(), ne.sum()
        assert N < v and K < e
        vo = np.cumsum(nv) - nv
        eo = np.cumsum(ne) - ne
        nodes = np.repeat(np.arange(n), nv)
        edges = np.repeat(np.arange(n), ne)
        vi = np.arange(N) + (self.osv[ix] - vo)[nodes]
        ei = np.arange(K) + (self.ose[ix] - eo)[edges]
        w = vo[edges]
        a = np.empty(2 * v + 4 * e + 2 * B, dtype=np.int64)
        cols = np.split(
            a, [v, 2 * v, 2 * v + e, 2 * v + 2 * e, 2 * v + 3 * e, 2 * v + 4 * e, 2 * v + 4 * e + B]
        )
        for c, x, pad in zip(
            cols,
            [vi, nodes, ei, self.src[ei] + w, self.dst[ei] + w, self.rev[ei] + eo[edges], nv, ix],
            [0, B, 0, v - 1, v - 1, e - 1, 1, len(self.gs)],
        ):
            c[: len(x)] = x
            c[len(x) :] = pad
        return torch.from_numpy(a)


def fast(graph, net, i, v, e):
    vi, mb, ei, s, d, r, n, ix = i.split([v, v, e, e, e, e, B, B])
    enc = net.enc
    assert not enc.undirected and enc.dropout.p == 0
    initial = enc.W_i(graph.E[ei])
    h = enc.tau(initial)
    for _ in range(enc.depth - 1):
        m = h.new_zeros((v, h.shape[1]))
        m.index_add_(0, d, h)
        h = enc.update(m[s] - h[r], initial)
    m = h.new_zeros((v, h.shape[1]))
    m.index_add_(0, d, h)
    h = enc.finalize(m, graph.V[vi], None)
    t = h.new_zeros((B + 1, h.shape[1]))
    t.index_add_(0, mb, h)
    return net.head(t[:B] / n[:, None]).flatten(), ix


class Runner:
    def __init__(self, graph):
        self.g = graph
        self.net = GraphClassifier().to(DEV)
        self.y = torch.full((len(graph.gs) + 1,), -1.0, device=DEV)
        self.optim = torch.optim.AdamW(
            self.net.parameters(),
            lr=cfg["fit"]["lr"],
            weight_decay=cfg["fit"]["weight_decay"],
            capturable=True,
            fused=True,
        )
        self.templates = {}
        self.cap = False

    def reset(self, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net.load_state_dict(GraphClassifier().state_dict(), strict=True)
        for s in self.optim.state.values():
            for x in s.values():
                x.zero_()

    def capture(self, v, e, ix):
        a = self.g.pack(ix, v, e).to(DEV)
        self.net.train()

        def train_step():
            self.optim.zero_grad(set_to_none=True)
            pred, idx = fast(self.g, self.net, a, v, e)
            y = self.y[idx]
            mask = idx != len(self.g.gs)
            err = F.binary_cross_entropy_with_logits(pred, y.clamp_min(0), reduction="none")
            loss = (err * mask).sum() / mask.sum()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.net.parameters(), cfg["fit"]["clip_norm"])
            self.optim.step()
            return torch.stack((loss.detach(), norm.detach()))

        def ev():
            with torch.no_grad():
                return fast(self.g, self.net, a, v, e)[0]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                train_step()
                ev()
        torch.cuda.current_stream().wait_stream(stream)
        u, j = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(u):
            tr = train_step()
        with torch.cuda.graph(j):
            out = ev()
        self.templates[v, e] = (a, u, tr, j, out)

    def prep(self, ix):
        g = self.g
        # The last shape is a guaranteed upper bound for any batch.
        maxv = int(np.sort(g.nv[ix])[-B:].sum() + 1)
        maxe = int(np.sort(g.ne[ix])[-B:].sum() + 1)
        caps = [(896, 1920), (1600, 3520), (2432, 5376), (3328, 7168), (5120, 11264), (8192, 16384)]
        if maxv > 8192 or maxe > 16384:
            caps.append((maxv, maxe))
        for v, e in caps:
            if (v, e) not in self.templates:
                self.capture(v, e, np.array([ix[0]]))
            if v >= maxv and e >= maxe:
                break

    def execute(self, ix, fit=False):
        g = self.g
        v, e = next((v, e) for v, e in self.templates if g.nv[ix].sum() < v and g.ne[ix].sum() < e)
        a, u, tr, j, out = self.templates[v, e]
        a.copy_(g.pack(ix, v, e), non_blocking=True)
        if fit:
            u.replay()
            return tr.clone()
        j.replay()
        return out[: len(ix)].clone()

    def logits(self, ix):
        return torch.cat([self.execute(ix[i : i + B]) for i in range(0, len(ix), B)])

    def predict(self, ix):
        return self.logits(ix).sigmoid().cpu().numpy()

    def check(self, ix):
        self.prep(ix)
        self.reset(101)
        x = ix[:57]
        self.y.fill_(-1)
        self.y[x] = torch.arange(len(x), device=DEV).float() % 2
        b = BatchMolGraph([self.g.gs[z] for z in x])
        b.to(DEV)
        ref = copy.deepcopy(self.net)
        expected = ref(b)[0]
        observed = self.logits(x)
        torch.testing.assert_close(expected.detach(), observed, rtol=1e-5, atol=1e-6)
        op = torch.optim.AdamW(
            ref.parameters(),
            lr=cfg["fit"]["lr"],
            weight_decay=cfg["fit"]["weight_decay"],
            fused=True,
        )
        for j in range(3):
            op.zero_grad(set_to_none=True)
            logit = ref(b)[0]
            loss = F.binary_cross_entropy_with_logits(logit, self.y[x])
            loss.backward()
            nn.utils.clip_grad_norm_(ref.parameters(), cfg["fit"]["clip_norm"])
            op.step()
            step = self.execute(x, True)
            torch.testing.assert_close(loss, step[0], rtol=1e-5, atol=1e-6)
        p = ref(b)[0].detach()
        q = self.logits(x)
        torch.testing.assert_close(p, q, rtol=2e-4, atol=1e-5)
        print(
            "native equivalence max_abs",
            float((p - q).abs().max()),
            "templates",
            list(self.templates),
            flush=True,
        )
        tic = time.time()
        for i in range(250):
            self.execute(ix[i : i + 64], True)
        torch.cuda.synchronize()
        print("step ms", round((time.time() - tic) * 4, 4), flush=True)
        self.reset(101)
        torch.testing.assert_close(expected.detach(), self.logits(x), rtol=1e-5, atol=1e-6)
        for j in range(3):
            self.execute(x, True)
        torch.testing.assert_close(q, self.logits(x), rtol=0, atol=0)
        self.y.fill_(-1)

    def learn(self, a, b, seed, retrain=None):
        assert not np.intersect1d(groups[a], groups[b]).size
        sel = retrain is None
        self.reset(seed)
        stop = Stop()
        history = []
        best = None
        opt = cfg["fit"]
        budget = opt["max_epochs"] * 15 if sel else retrain
        for ep in range(1, budget + 1):
            order = self.rng.permutation(a)
            sums = torch.stack(
                [self.execute(order[i : i + B], True) for i in range(0, len(order), B)]
            )
            weights = np.array([min(B, len(order) - i) for i in range(0, len(order), B)])
            if sel:
                val = F.binary_cross_entropy_with_logits(self.logits(b), self.y[b]).item()
            else:
                val = None
            trace = sums.cpu().numpy()
            assert np.isfinite(trace).all()
            history.append(
                [ep, float(np.average(trace[:, 0], weights=weights)), val, float(trace[:, 1].max())]
            )
            if sel:
                _, done = stop.update(val, ep)
                if stop.epoch == ep:
                    best = [x.detach().clone() for x in self.net.parameters()]
                if done:
                    break
        if sel:
            assert done, "unresolved validation"
            with torch.no_grad():
                for old, new in zip(self.net.parameters(), best):
                    old.copy_(new)
            restored = F.binary_cross_entropy_with_logits(self.logits(b), self.y[b]).item()
            assert abs(restored - stop.best) <= 1e-6
        return dict(
            seed=seed,
            train_n=len(a),
            val_n=len(b),
            history=history,
            best_loss=stop.best if sel else None,
            restored_loss=restored if sel else None,
            selected_epoch=stop.epoch if sel else retrain,
            epochs_run=ep,
            reason=("patience" if done else "hard_cap") if sel else "refit",
        )


def job(run, cohort, assay, i):
    spl = Split(cohort, assay, i)
    path = W / "qfit" / (spl.key + "_graph")
    if path.with_suffix(".npz").exists() and path.with_suffix(".json").exists():
        return
    path.mkdir(parents=True, exist_ok=True)
    run.y[:-1].copy_(torch.as_tensor(spl.y, dtype=torch.float32))
    assert np.isin(spl.y[spl.tr], [0, 1]).all() and (spl.y[spl.test] == -1).all()
    runs = {}
    matrices = {}
    for leave in [0, 1, 2, 3, 4]:
        valid = [j for j in range(1, 5) if j != leave]
        a, b = spl.parts([] if leave == 0 else [leave])
        key = "x" + (str(leave) if leave else "")
        out = path / (key + ".npz")
        rec = path / (key + ".json")
        if out.exists() and rec.exists():
            runs[key] = json.loads(rec.read_text())
            with np.load(out) as d:
                for name in d.files:
                    matrices[name] = d[name]
            assert np.array_equal(matrices[key + "_ix"], b)
            continue
        records = []
        steps = []
        block = {}
        for j in valid:
            val = spl.blocks[j]
            tr = a[spl.fold[a] != j]
            ep = []
            pp = []
            for seed in seeds:
                log = run.learn(tr, val, seed)
                ep.append(log["selected_epoch"])
                pp.append(run.predict(val))
                records.append(dict(log, validation_fold=j))
            steps.append(ep)
            block[key + "v" + str(j)] = np.stack(pp)
        times = np.ceil(np.median(steps, axis=0)).astype(int)
        pp = []
        for seed, n in zip(seeds, times):
            records.append(run.learn(a, np.array([], int), seed, int(n)))
            pp.append(run.predict(b))
        block[key] = np.stack(pp)
        block[key + "_ix"] = b
        assert all(np.isfinite(arr).all() for arr in block.values())
        runs[key] = records
        matrices.update(block)
        save_npz(out, **block)
        save_json(rec, records)
    save_npz(path.with_suffix(".npz"), **matrices, key=spl.key)
    save_json(path.with_suffix(".json"), runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice", nargs=2, type=int, default=(0, 1))
    parser.add_argument("--test", action="store_true")
    parser.add_argument("cohorts", nargs="+")
    args = parser.parse_args()
    jobs = [
        (c, e, i)
        for c in args.cohorts
        for e in (eps[2:] if c.startswith("ncats") else ["Ames"] if c == "graphscreening" else eps)
        for i in range(1, 6)
    ]
    jobs = jobs[args.slice[0] :: args.slice[1]]
    tic = time.time()
    run = Runner(GraphData(training.graph_table(f.smiles)))
    run.check(np.random.default_rng(1234).permutation(N))
    if not args.test:
        for j, args in enumerate(jobs):
            now = time.time()
            job(run, *args)
            print(
                j + 1,
                len(jobs),
                args,
                round(time.time() - now, 2),
                round(time.time() - tic, 2),
                flush=True,
            )
