from cell_weight import *
from collate import mapping, load_file
from types import SimpleNamespace
from rna_train import seedall

seedall(101)
dev = "cpu"
mp = mapping()
print("map length", len(mp["mol"]), flush=True)
cg = load_file(W / "profiles/cell/matched/000000.safetensors")
suffix_w = {
    k: v.float() for k, v in load_file(W / "profiles/cell/frozen_suffix.safetensors").items()
}
inp = {k: cg[k].float() for k in ["act", "down", "resid", "ple", "hidden"]}
pred = suffix(suffix_w, inp["down"], inp["resid"], inp["ple"])
cos = F.cosine_similarity(pred, inp["hidden"], dim=-1)
print("shape", [list(v.shape) for v in inp.values()], "cosine", float(cos.min()), float(cos.mean()))
assert cos.min() > 0.9995
inp["m1"] = torch.arange(60).reshape(20, 3)
inp["m2"] = torch.arange(60, 64)
inp["lookup"] = torch.full((20, 3), -1, dtype=torch.long)
inp["lookup"][-2, :] = torch.arange(3)
inp["lookup"][-1, -1] = 3
w = (inp["lookup"] >= 0).float() * 0.5
inp["wt"] = w
h = inp["hidden"]
inp["hidden"] = h[inp["m1"]] + w[..., None, None] * (h[inp["m2"][inp["lookup"]]] - h[inp["m1"]])
std, mu = torch.std_mean(inp["hidden"].flatten(0, 1), dim=0, unbiased=False)
d = SimpleNamespace(cg=inp, suffix=suffix_w, dev=dev, cent=(mu, std.clamp_min(0.001)))
base = CellReadout(d).eval()
net = Update(d, base).eval()
n = sum(p.numel() for p in net.parameters() if p.requires_grad)
assert n == 102400
for ii in [torch.arange(8), torch.arange(16, 20), torch.arange(20)]:
    with torch.no_grad():
        assert torch.equal(net(d, ii), base(d, ii))
net.train()
assert not net.base.training
ii = torch.arange(20)
net(d, ii).square().mean().backward()
assert net.B.weight.grad.abs().max() > 0 and net.A.weight.grad.abs().max() == 0
assert all(p.grad is None for p in net.base.parameters())
net.zero_grad()
with torch.no_grad():
    net.B.weight.normal_(0.0, 0.005)
net.eval()


def check():
    for ii in [torch.arange(8), torch.arange(16, 20), torch.arange(20)]:
        pred = net(d, ii)
        dy = net.increment(d, torch.arange(64))
        raw = h + dy
        target = raw[inp["m1"]] + w[..., None, None] * (
            raw[inp["m2"][inp["lookup"]]] - raw[inp["m1"]]
        )
        pp = net.base.decode(d, target[ii])
        torch.testing.assert_close(pred, pp, atol=0.001, rtol=0.001)
    pred.square().mean().backward()
    assert net.A.weight.grad.abs().max() > 0 and net.B.weight.grad.abs().max() > 0
    print("gradients and aggregation OK", flush=True)


check()
