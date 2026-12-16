"""Localized LoRA on the last actual down projection. All later transformations are applied with their original weights.
Cached, causal prompt activations are independent of this projection. The reference is the full bfloat16 forward pass.
"""

from rna_models import *


def normalize(x, w):
    q = x.float()
    return (q * (q.square().mean(-1, keepdim=True) + 1.0e-6).pow(-0.5)) * w


def suffix(s, down, resid, ple):
    h = resid + normalize(down, s["post_feedforward_layernorm.weight"])
    gate = F.linear(h, s["per_layer_input_gate.weight"])
    act = F.gelu(gate, approximate="tanh") * ple
    h = h + normalize(
        F.linear(act, s["per_layer_projection.weight"]), s["post_per_layer_input_norm.weight"]
    )
    return normalize(h * s["layer_scalar"], s["norm.weight"])


class Update(nn.Module):
    def __init__(self, d, decoder):
        super().__init__()
        self.base = decoder.eval().requires_grad_(False)
        self.dropout = nn.Dropout(0.05)
        self.A = nn.Linear(d.cg["act"].shape[-1], 8, bias=False, device=d.dev)
        self.B = nn.Linear(8, d.cg["down"].shape[-1], bias=False, device=d.dev)
        self.scale = 16.0 / 8.0
        nn.init.zeros_(self.B.weight)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def increment(self, d, uu):
        cg = d.cg
        act = cg["act"][uu]
        inc = self.B(self.A(self.dropout(act))) * self.scale
        down, resid, ple = [cg[k][uu] for k in ["down", "resid", "ple"]]
        return suffix(d.suffix, down + inc, resid, ple) - suffix(d.suffix, down, resid, ple)

    def forward(self, d, ix):
        h = d.cg
        uu = h["m1"][ix]
        # Use the distinct concentration in each of the 64 requests with multiple prompts.
        # The remaining 8,276 requests have precisely zero second weight.
        code = h["lookup"][ix].reshape(-1)
        aux = h["m2"][code[code >= 0]]
        allq = torch.cat([uu.reshape(-1), aux])
        dy = self.increment(d, allq)
        a = dy[: uu.numel()].reshape(*uu.shape, *dy.shape[1:])
        loc = (code >= 0).long().cumsum(0) + uu.numel() - 1
        b = dy[loc].reshape_as(a)
        shift = a + h["wt"][ix].unsqueeze(-1).unsqueeze(-1) * (b - a)
        return self.base.decode(d, h["hidden"][ix] + shift)


class Controller:
    name = "LoRA"

    def kwargs(self, d, o, ex, j, seed):
        folder = W / "rna/main/CellGemma" / str(o) / ("x" + "".join(map(str, sorted(ex))))
        rec = json.loads((folder / "selection.json").read_text())
        assert rec["outer"] == o and tuple(rec["ex"]) == ex and not rec["perm"]
        cv = j is not None
        idx = rec["selected"]
        path = folder / (f"cv_{idx}_{j}_{seed}.pt" if cv else f"refit_{seed}.pt")

        def build(d):
            base = CellReadout(d).to(d.dev)
            base.load_state_dict(
                torch.load(path, map_location=d.dev, weights_only=True), strict=True
            )
            net = Update(d, base)
            assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 8 * (10240 + 2560)
            return net

        return {"build": build, "epoch0": True}
