"""Verify the trained-response interface and prediction path on a small training block."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from rna_models import *
import gc, time

torch.use_deterministic_algorithms(True)
torch.manual_seed(101)
torch.set_num_threads(1)
for name in sys.argv[1:] or ["LPM", "chemCPA", "ExPO", "PRnet", "Perturbed-GE-LDM"]:
    d = Data(name)
    tr = np.where(folds[d.mol, 1] > 1)[0]
    d.train_parts(tr)
    net = make(d)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4, fused=True)
    batches = d.batches(tr, np.random.default_rng(101))
    print(name, sum(p.numel() for p in net.parameters()), len(batches), flush=True)
    tic = time.time()
    for ep in range(3):
        for a in batches:
            b = torch.as_tensor(a, device="cuda")
            opt.zero_grad(set_to_none=True)
            pred = d.output(net(d, b), b)
            assert pred.shape == d.train_y[b].shape
            loss = (
                (pred - d.train_y[b]).square().flatten(1).mean(1) * d.weight[b]
            ).sum() / d.weight[b].sum()
            loss.backward()
            n = nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
    assert np.isfinite(float(loss)) and n > 0
    print(
        "OK",
        name,
        "ms/step",
        round((time.time() - tic) * 1000 / (ep + 1) / len(batches), 3),
        flush=True,
    )
    del d, net, opt
    gc.collect()
