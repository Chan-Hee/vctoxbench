"""Training diagnostics use validation and refit logs. No outer performance is used to choose examples."""

from supstyle import *
from base import cfg

root = W / (
    "validation" if stage == "all" or os.environ.get("VC_FROM_ARCHIVE") == "1" else "tmp/audit"
)
ranklist = [
    ("D-MPNN", "QSAR", "D-MPNN"),
    ("DirectFP", "Direct MLP", "Fingerprint"),
    ("PRnet", "RNA adapter", "PRnet"),
    ("Perturbed-GE-LDM", "RNA adapter", "LDM"),
    ("DeepICER", "RNA adapter", "DeepICER"),
    ("PRnetPerm", "Shuffled RNA", "PRnet"),
    ("Perturbed-GE-LDMPerm", "Shuffled RNA", "LDM"),
    ("DeepICERPerm", "Shuffled RNA", "DeepICER"),
    ("chemCPA", "RNA model", "chemCPA"),
    ("ExPO", "RNA model", "ExPO"),
    ("LPM", "RNA model", "LPM"),
    ("LPMscaled", "RNA model", "Scaled LPM"),
    ("CellGemma", "RNA model", "CellGemma"),
    ("DeepCE", "RNA model", "DeepCE"),
    ("scLong", "RNA model", "DeepCE + scLong"),
    ("TunePR", "Fine-tuning", "PRnet"),
    ("TuneLDM", "Fine-tuning", "LDM"),
    ("TuneDIC", "Fine-tuning", "DeepICER"),
    ("LoRA", "Fine-tuning", "CellGemma"),
    *[
        (j + k, a, mods[k])
        for j, a in [
            ("RNA", "Matched RNA"),
            ("Joint", "Joint loss"),
            ("Label", "Labels only"),
            ("Head", "Head only"),
        ]
        for k in ["PR", "LDM", "DIC"]
    ],
]


def traces(p):
    u = W / "rna/main/TunePR/1/x"
    rate = json.loads((u / "selection.json").read_text())["selected"]
    series = [
        (
            json.loads((W / "qfit/HepaRG_ARE_1_graph.json").read_text())["x"][0],
            "D-MPNN",
            "selected_epoch",
            "Cross-entropy",
            15,
            (0.39, 0.61),
            [0.4, 0.45, 0.5, 0.55, 0.6],
            [0, 4, 8, 12],
        ),
        (
            json.loads((u / f"cv_{rate}_1_101.json").read_text()),
            "PRnet projection",
            "epoch",
            "Mean squared error",
            73,
            (0.57, 0.69),
            [0.58, 0.6, 0.62, 0.64, 0.66, 0.68],
            [0, 5, 10, 15],
        ),
        (
            json.loads((W / "local/HRNADIC/HepaRG_ARE_1/x.json").read_text())["validation"][0],
            "DeepICER adapter",
            "selected",
            "Mean squared error",
            130.5,
            (0.12, 0.38),
            [0.15, 0.2, 0.25, 0.3, 0.35],
            [0, 30, 60, 90, 120],
        ),
    ]
    tt = []
    for data, title, epoch, kind, x, rg, ticks, xs in series:
        z = np.array([a[:3] for a in data["history"]], float)
        assert data["seed"] == 101
        assert np.nanmin(z[:, 1:]) >= rg[0] and np.nanmax(z[:, 1:]) <= rg[1], (
            title,
            z.min(0),
            z.max(0),
        )
        b = np.argmin(z[:, 2])
        assert z[b, 0] == data[epoch]
        ax = p.axes((14.4, 72.4, 130.4)[len(tt)], 12.1, 41.65, 31.8)
        ax.set(
            xlim=(0, max(xs[-1], z[-1, 0]) * 1.035),
            xticks=xs,
            ylim=rg,
            yticks=ticks,
            xlabel="Epoch",
            ylabel=kind,
            title=title,
        )
        ax.yaxis.set_major_formatter(decimals(2))
        for k, col in [(1, DARK), (2, sea)]:
            ax.plot(z[:, 0], z[:, k], c=col, lw=0.82)
        ax.vlines(
            z[b, 0], rg[0], z[b, 2], lw=0.41, linestyles=(0, (3, 2.75)), color="0.4", zorder=1
        )
        ax.plot(*z[b, [0, 2]], "o", ms=4.3, mew=0.26, mec=white, color=persimmon, zorder=5)
        if len(tt) == 1:
            legend(
                ax,
                [linekey(DARK), linekey(sea), pointkey(persimmon)],
                ["Training", "Validation", "Minimum validation loss"],
                lh=1.85,
                cw=1.6,
                y=1.224,
            )
        tt.append(
            pd.DataFrame(
                dict(
                    model=title,
                    epoch=z[:, 0].astype(int),
                    train=z[:, 1],
                    validation=z[:, 2],
                    best=z[:, 0] == z[b, 0],
                    outer=1,
                    inner=1,
                    seed=101,
                    loss=kind,
                )
            )
        )
    p.panel(0.6, 2.7, "a")
    p.data("a", pd.concat(tt))


def distributions(p):
    t = pd.read_table(root / "training_summary.tsv", keep_default_na=False)
    logs = pd.concat(
        [
            pd.read_table(root / ("training_" + m + ".tsv.gz"))
            for m in ["structure", "response", "assay"]
        ]
    )
    assert (
        set(t.model) == {i[0] for i in ranklist}
        and not t.hard_caps.any()
        and t.max_error.max() < 1e-6
    )
    assert (t.validations == t.patience).all()
    p.panel(0.6, 57.33, "b")
    # Dual distributions with 5th and 95th percentile whiskers, including zero-epoch refits.
    start = 66.7
    ticks = np.array([0, 2, 5, 10, 25, 50, 100, 250, 500])
    pitch = 4.14
    y = 0.0
    rows = []
    for i, (_, grp, name) in enumerate(ranklist):
        if i and grp != ranklist[i - 1][1]:
            y += 1.14
        rows.append(y + pitch / 2)
        y += pitch
    ax = p.axes(70.5, start, 77.1, y)
    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ax.set(
        xlim=(0, 800),
        ylim=(y, 0),
        xticks=ticks,
        xticklabels=ticks,
        yticks=[],
        xlabel="Epochs completed",
    )
    ax.spines.left.set_visible(False)
    vzero(ax, 100, "0.5", 0.32)
    xcol = [1.4, 22.42, 54.76, 66.53, 161.06, 172.3]
    for j, nm in enumerate(["Objective", "Model", "Fits", "Refits", ">100 (%)", "Max."]):
        p.label(xcol[j], start - 3.1, nm, 6.32, ha="left" if j < 2 else "right")
    dark1, dark2 = "#525D8A", "#318C82"
    pairs = [(dark1, "#ABB5E1"), (dark2, "#88D7CB")]
    legend(
        ax,
        [Patch(ec=co, fc=bg, lw=0.4) for co, bg in pairs],
        ["Validation stop", "Refit"],
        lh=1.56,
        cw=1.7,
        y=1.009,
    )
    summaries = []
    for j, (m, grp, name) in enumerate(ranklist):
        yy = rows[j]
        u = t.loc[t.model.eq(m)].iloc[0]
        per = 100 * u.above_100 / u.validations
        if not j or ranklist[j - 1][1] != grp:
            p.label(xcol[0], yy + start, grp, 6.05, ha="left")
        items = [
            name,
            f"{u.validations:,}",
            f"{u.refits:,}",
            f"{per:.1f}" if per >= 0.1 else ("0" if per == 0 else "<0.1"),
            str(int(u.all_stop_max)),
        ]
        for k, nm in enumerate(items, 1):
            p.label(xcol[k], yy + start, nm, 5.97, ha="left" if k == 1 else "right")
        for k, (col, bg) in enumerate(pairs):
            d = logs[(logs.model == m) & (logs.validation.eq(0) if k else logs.validation.ne(0))]
            a, q, md, b, e = np.quantile(d.epochs_completed, [0.05, 0.25, 0.5, 0.75, 0.95])
            nm = "refit" if k else "all_stop"
            assert md == u[nm + "_med"] and d.epochs_completed.max() == u[nm + "_max"] and e <= 800
            summaries.append(
                dict(
                    model=m,
                    description=name,
                    objective=grp,
                    phase="refit" if k else "stop",
                    n=len(d),
                    p05=a,
                    p25=q,
                    p50=md,
                    p75=b,
                    p95=e,
                    minimum=d.epochs_completed.min(),
                    maximum=d.epochs_completed.max(),
                    over_100=sum(d.epochs_completed > 100),
                    initialization=sum(d.best_epoch == 0),
                    caps=sum(d.status == "hard_cap"),
                )
            )
            v = yy + (k - 0.5) * 1.48
            ax.plot([a, e], [v] * 2, c=col, lw=0.41, zorder=2)
            ax.add_patch(
                pat.Rectangle((q, v - 0.514), b - q, 1.028, ec=col, fc=bg, lw=0.41, zorder=3)
            )
            ax.plot([md] * 2, [v - 0.57, v + 0.57], lw=0.56, c=K, zorder=4)
    p.data("b", summaries)
    p.data("audit", t)


def main():
    p = page(2, 218.2)
    traces(p)
    distributions(p)
    p.save()


if __name__ == "__main__":
    main()
