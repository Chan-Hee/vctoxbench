"""Pathway agreement for disjoint genes and separate replicate choices."""

from supstyle import *

names = {
    "TNFA_SIGNALING_VIA_NFKB": "TNFα signalling via NF-κB",
    "G2M_CHECKPOINT": "G2/M checkpoint",
    "E2F_TARGETS": "E2F targets",
    "DNA_REPAIR": "DNA repair",
    "MYC_TARGETS_V1": "MYC targets v1",
    "MYC_TARGETS_V2": "MYC targets v2",
    "TGF_BETA_SIGNALING": "TGFβ signalling",
    "HEME_METABOLISM": "Haem metabolism",
    "IL6_JAK_STAT3_SIGNALING": "IL-6–JAK–STAT3 signalling",
    "IL2_STAT5_SIGNALING": "IL-2–STAT5 signalling",
    "MTORC1_SIGNALING": "mTORC1 signalling",
    "INTERFERON_ALPHA_RESPONSE": "Interferon α response",
    "INTERFERON_GAMMA_RESPONSE": "Interferon γ response",
    "KRAS_SIGNALING_DN": "KRAS signalling down",
    "KRAS_SIGNALING_UP": "KRAS signalling up",
    "P53_PATHWAY": "p53 pathway",
    "PI3K_AKT_MTOR_SIGNALING": "PI3K–AKT–mTOR signalling",
    "ESTROGEN_RESPONSE_EARLY": "Oestrogen response, early",
    "ESTROGEN_RESPONSE_LATE": "Oestrogen response, late",
    "EPITHELIAL_MESENCHYMAL_TRANSITION": "Epithelial–mesenchymal transition",
    "REACTIVE_OXYGEN_SPECIES_PATHWAY": "Reactive oxygen species",
    "UV_RESPONSE_DN": "UV response down",
    "UV_RESPONSE_UP": "UV response up",
    "WNT_BETA_CATENIN_SIGNALING": "WNT–β-catenin signalling",
    "JAK-STAT": "JAK–STAT",
    "TGFb": "TGFβ",
    "TNFa": "TNFα",
    "NFkB": "NF-κB",
    "Estrogen": "Oestrogen",
}


def display(s):
    return names.get(
        s,
        s
        if s != s.upper() or "_" not in s and len(s) < 6
        else s.replace("_", " ").capitalize().replace("signaling", "signalling"),
    )


observed = ["M1shared", "M1other", "M2shared", "M2"]
models = [
    "kNN",
    "Ridge",
    "PR",
    "LDM",
    "DIC",
    "CPA",
    "ExPO",
    "LPM",
    "sLPM",
    "CG",
    "DCE",
    "sL",
    "RPR",
    "RLDM",
    "RDIC",
    "TunePR",
    "TuneLDM",
    "TuneDIC",
    "LoRA",
]
model_names = {
    **mods,
    "RPR": "PRnet + adapter",
    "RLDM": "LDM + adapter",
    "RDIC": "DeepICER + adapter",
    "TunePR": "PRnet tuned",
    "TuneLDM": "LDM tuned",
    "TuneDIC": "DeepICER tuned",
    "LoRA": "LoRA",
    "sL": "DeepCE + scLong",
    "sLPM": "Scaled LPM",
}


def full(p):
    q = (
        table("signature_profiles.tsv")
        .query(
            "scope=='triplicate' and reference=='Comp1' and footprint==500 and cell=='combined' and source!='Mean'"
        )
        .copy()
    )
    ix = ["collection", "signature", "landmarks", "complement"]
    z = q.pivot(index=ix, columns="source", values="rho").reset_index()
    assert len(q) == 62 * (19 + 4) and not z.isna().any().any()
    z = z.sort_values(["collection", "M2"], ascending=[True, False]).reset_index(drop=True)
    assert z.collection.eq("Hallmark").sum() == 49
    q["row"] = q.signature.map({k: i for i, k in enumerate(z.signature, 1)})
    p.data("a", q[q.source.isin(observed)].sort_values(["row", "source"]))
    p.data("b", q[q.source.isin(models)].sort_values(["row", "source"]))
    left, top, height = 39.31, 28.42, 179.59
    p.panel(0.66, 3.12, "a")
    p.panel(82.65, 3.12, "b")
    cm = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.018, vmin=-0.74, vmax=0.74)
    assert q.rho.abs().max() < 0.74
    for y, y1, t in [(0, 49, "Hallmark"), (49, 62, "PROGENy")]:
        p.line(4.9, top + height * y / 62 + 0.19, 4.9, top + height * y1 / 62 - 0.19, K, 0.26)
        p.label(2.0, top + height * (y + y1) / 124, t, 6.01, rot=90)
    a = p.axes(left, top, 13.1, height)
    blanks = np.full((len(z), 2), np.nan)
    show_matrix(
        a,
        blanks,
        ["Landmark", "Other"],
        [display(v) for v in z.signature],
        norm,
        cm,
        yticksize=5.89,
        rotation=54,
        top=True,
        missing="",
        pad=2.1,
    )
    for i, d in z.iterrows():
        for j, k in enumerate(["landmarks", "complement"]):
            a.text(j, i, str(int(d[k])), fontsize=5.65, va="center", ha="center")
    p.label(left + 6.2, 4.44, "Genes", 6.32)
    p.line(left, 7.26, left + 12.98, 7.26, K, 0.25)
    a = p.axes(52.79, top, 29.27, height)
    show_matrix(
        a,
        z[observed],
        ["1, shared", "1, separate", "2, shared", "2, separate"],
        [""] * len(z),
        norm,
        cm,
        lambda v: fmt(v, 2),
        rotation=54,
        top=True,
        annot_size=5.48,
        ydivisions=[49],
        xdivisions=[2],
        stroke=0.156,
        pad=2.53,
    )
    p.label(67.43, 4.44, "Measured", 6.47)
    p.line(52.79, 7.26, 82.06, 7.26, K, 0.25)
    a = p.axes(84.26, top, 83.33, height)
    show_matrix(
        a,
        z[models],
        [model_names[v] for v in models],
        [""] * len(z),
        norm,
        cm,
        rotation=64,
        top=True,
        ydivisions=[49],
        xdivisions=[2, 5, 12, 15],
        stroke=0.151,
        pad=2.78,
    )
    p.label(126.61, 4.44, "Predicted", 6.47)
    p.line(87.51, 7.26, 167.59, 7.26, K, 0.25)
    p.line(left, top + 49 * height / 62, 52.19, top + 49 * height / 62, "#AAAAAA", 0.23)
    p.label(69.53, 213.14, "Mean rank correlation (ρ)", 6.33, ha="right")
    ramp(p, 72.01, 211.94, 72.86, 2.4, cm, norm, [-0.7, -0.3, -0.1, -0.02, 0, 0.02, 0.1, 0.3, 0.7])


if __name__ == "__main__":
    p = page(20, 219.84)
    full(p)
    p.save()
