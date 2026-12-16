"""Weight-level tuning of original terminal projections on paired transcriptomes.
The frozen upstream calls are cached in native_cache.py. Always preserve each decoder's original activation.
"""

from rna_train import *
from matrices import fixed

D = W / "profiles/native_ft"


def scale_rms(y):
    factor = np.sqrt((G + 1) * (2 * G + 1) / (6.0 * G * G))
    return y * (factor * torch.rsqrt(y.square().mean(-1, keepdim=True).clamp_min(1.0e-16)))


class Native(Data):
    def __init__(self, shorttag, dev="cuda"):
        super().__init__("Tune" + shorttag, dev=dev)
        self.which = shorttag
        self.bnk = []
        look = []
        raw = []
        v = []
        L = 0
        gene = None
        for i, cell in enumerate(cells):
            with np.load(D / (cell + "_" + fixed[shorttag] + ".npz")) as z:
                assert np.array_equal(pos(z["ids"]), self.mol[self.ctx == i])
                p = z["lookup"]
                assert p.ndim == 2 and np.array_equal(np.sort(p[p >= 0]), np.arange(len(z["H"])))
                assert len(p) == len(z["ids"]) * 3
                self.bnk.append(z["H"])
                look.append(np.where(p >= 0, p + L, p))
                L += len(z["H"])
                raw.append(z["raw"])
                v.append(z["basal"])
                w, b = z["k"], z["b"]
                if i == 0:
                    ref = (w, b)
                assert np.array_equal(ref[0], w) and np.array_equal(ref[1], b)
        self.bnk = t(np.concatenate(self.bnk), dev)
        self.lookup = t(np.vstack(look).reshape(self.n, 3, -1), dev, torch.long)
        self.raw = t(np.vstack(raw), dev)
        self.K = t(w, dev)
        self.b = t(b, dev)
        self.reference = t(np.asarray(v), dev)
        assert self.K.shape == (G, self.bnk.shape[-1]) and self.b.shape == (G,)
        assert self.which != "PR" or self.lookup.shape[-1] == 4
        self.response = scale_rms(self.rna)
        self.prior = torch.zeros_like(self.response[:2])
        # Frozen pre-activation values, including every PRnet draw before ReLU.
        if self.which == "PR":
            self.pre = F.linear(self.bnk, self.K, self.b)
        self.validate()

    def output(self, raw, ix):
        return scale_rms(raw)

    @torch.no_grad()
    def deploy(self, net, te):
        net.eval()
        ix = torch.as_tensor(te, device=self.dev)
        res = torch.cat([net(self, a) for a in ix.split(128)], 0).cpu().numpy()
        return ranked_delta(res)

    def validate(self):
        net = LastProjection(self)
        # Entire zero-step delta must agree. Include every multi-stock dose.
        tested = self.deploy(net, np.arange(self.n))
        assert np.array_equal(tested, ranked_delta(self.raw.cpu().numpy()))
        direct = []
        e1 = []
        e2 = []
        with torch.no_grad():
            for ix in torch.arange(self.n, device=self.dev).split(128):
                direct.append(net.absolute(self, ix))
            e0 = (torch.cat(direct) - self.raw).abs().max().item()
        assert e0 < 1e-4, e0
        # Deterministic, nonzero increment, check the direct forward pass and both gradients.
        seedall(427)
        with torch.no_grad():
            for param in net.parameters():
                param.add_(torch.randn_like(param) * 0.001)
        ix = torch.cat(
            [torch.arange(7, device=self.dev), torch.arange(2400, 2410, device=self.dev)]
        )
        if self.which == "PR":
            ix = torch.cat([ix, torch.where((self.lookup >= 0).sum(-1).max(-1).values > 1)[0][:14]])
        grads = []
        tgt = self.response[ix]
        for k in (0, 1):
            net.zero_grad(set_to_none=True)
            y = net.absolute(self, ix) if k == 0 else net(self, ix)
            F.mse_loss(self.output(y, ix), tgt).backward()
            grads.append((y.detach(), torch.cat([x.grad.flatten() for x in net.parameters()])))
        e1 = (grads[0][0] - grads[1][0]).abs().max().item()
        e2 = (grads[0][1] - grads[1][1]).abs().max().item()
        rel = (grads[0][1] - grads[1][1]).norm().item() / grads[0][1].norm().item()
        assert e1 < 1.0e-4 and rel < 0.001, (e1, e2, rel)
        proof = dict(
            model=self.which,
            parents=int(len(np.unique(self.mol))),
            series=self.n,
            initial_exact=True,
            n_parameters=sum(p.numel() for p in net.parameters()),
            anchored_max_discrepancy=e0,
            nonzero_max_discrepancy=e1,
            gradient_max_discrepancy=e2,
            gradient_relative=rel,
        )
        print(proof, flush=True)
        save_json(W / "validation" / ("tune_" + self.which + ".json"), proof)


class LastProjection(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(d.K.clone())
        self.bias = nn.Parameter(d.b.clone())

    def pr(self, d, ix, absolute):
        q = d.lookup[ix].reshape(-1, 4)
        valid = q >= 0
        bank = q[valid]
        h = d.bnk[bank]
        if absolute:
            y = F.relu(F.linear(h, self.weight, self.bias))
        else:
            # Equivalent to updating W and b in place. This keeps the original prediction
            # bit-identical at initialization even when a batch has a different size.
            initial = d.pre[bank]
            y = F.relu(initial + F.linear(h, self.weight - d.K, self.bias - d.b)) - F.relu(initial)
        val = y.mean(1)
        k = valid.long().sum(1)
        loc = (valid.flatten().long().cumsum(0) - 1).reshape_as(valid)
        return ((val[loc] * valid.unsqueeze(-1)).sum(1) / k.unsqueeze(1)).reshape(len(ix), 3, G)

    def absolute(self, d, ix):
        if d.which == "PR":
            y = self.pr(d, ix, True)
        else:
            y = F.linear(d.bnk[d.lookup[ix].squeeze(-1)], self.weight, self.bias)
        return y - d.reference[d.c[ix], None]

    def forward(self, d, ix):
        if d.which == "PR":
            delta = self.pr(d, ix, False)
        else:
            delta = F.linear(d.bnk[d.lookup[ix].squeeze(-1)], self.weight - d.K, self.bias - d.b)
        return d.raw[ix] + delta


class Control:
    def __init__(self, d):
        self.name = d.name

    def kwargs(self, *args):
        return dict(build=LastProjection, epoch0=True)


def train():
    cli = argparse.ArgumentParser()
    cli.add_argument("models", nargs="+", choices=list(fixed))
    cli.add_argument("--limit", type=int)
    cli.add_argument("--slice", nargs=2, type=int, default=[0, 1])
    a = cli.parse_args()
    exclusions = [e for size in (0, 1, 2) for e in itertools.combinations(range(1, 5), size)]
    jobs = [(o, e) for e in exclusions for o in range(1, 6)][a.slice[0] :: a.slice[1]][: a.limit]
    for tag in a.models:
        d = Native(tag)
        for o, ex in jobs:
            nest(d, o, ex, control=Control(d))
        del d
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    train()
