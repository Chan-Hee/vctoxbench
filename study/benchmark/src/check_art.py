"""Audit editable graphics and composited proofs of the same plot. The comparison performs no image editing."""

from pathlib import Path
import os, sys, subprocess, re, hashlib, csv
from collections import Counter
import numpy as np
from PIL import Image
import pymupdf as pdf
import xml.etree.ElementTree as ET

W = Path(__file__).resolve().parents[1]
out = W / "validation/art"
dest = Path(os.environ.get("DM", W / "deliverables"))


def describe(array):
    ink = 255 - np.asarray(array, dtype="i2")
    y, x = np.where(ink.max(axis=2) > 30)
    h, w = ink.shape[:2]
    assert min(x.min(), y.min()) >= 0 and max(x) < w and max(y) < h
    edges = np.array([min(x) / w, min(y) / h, 1 - (max(x) + 1) / w, 1 - (max(y) + 1) / h])
    # The sum in each RGB channel is stable to different antialiasing and rendering backends.
    # A second summary measures the distribution of ink in a fixed set of equal-area regions.
    wt = ink.max(axis=2).astype("f4")
    y0 = np.rint(np.linspace(0, h, 11)).astype(int)
    x0 = np.rint(np.linspace(0, w, 11)).astype(int)
    masses = np.add.reduceat(np.add.reduceat(wt, y0[:-1], axis=0), x0[:-1], axis=1)
    return edges, masses / masses.sum(), ink.mean((0, 1))


def check(path):
    tag = path.stem
    ext = ["eps", "pdf", "png", "svg", "tif"]
    files = {k: path.with_suffix("." + k) for k in ext}
    assert all(v.stat().st_size > 2000 for v in files.values())
    d = pdf.open(path)
    assert len(d) == 1
    p = d[0]
    width, height = p.rect.width, p.rect.height
    assert abs(width - 174 * 72 / 25.4) < 0.78 and height <= 234.2 * 72 / 25.4
    fonts = p.get_fonts(full=True)
    assert len(fonts) and all(len(d.extract_font(x[0])[-1]) > 0 for x in fonts)
    assert not any("Type3" in x[2] for x in fonts)
    txt = p.get_text("dict", flags=pdf.TEXTFLAGS_TEXT)
    spans = [
        s
        for b in txt["blocks"]
        if "lines" in b
        for l in b["lines"]
        for s in l["spans"]
        if s["text"].strip()
    ]
    pts = min(s["size"] for s in spans)
    errors = [s["text"] for s in spans if chr(65533) in s["text"] or chr(0) in s["text"]]
    from type_audit import placement

    audit = placement(path)
    assert (
        pts >= 3.75 and audit["min_body_pt"] >= 5.39 and audit["issues"] == "[]" and not errors
    ), (tag, pts, errors, audit)
    visible = p.get_drawings()
    fades = [
        round(v[k], 3)
        for v in visible
        for k in ("fill_opacity", "stroke_opacity")
        if v.get(k) != None and 0 < v[k] < 1
    ]
    svg = files["svg"].read_text()
    ET.fromstring(svg)
    assert "<text" in svg
    has_opacity = bool(re.search(r'opacity:\s*0\.\d+|opacity=[\'"]0\.\d+', svg))
    if fades:
        assert has_opacity, tag
    p0 = p.get_pixmap(dpi=220, alpha=False, colorspace=pdf.csRGB)
    ref, block, avg = describe(np.frombuffer(p0.samples, "u1").reshape(p0.height, p0.width, 3))
    result = dict(
        figure=tag,
        width_mm=width * 25.4 / 72,
        height_mm=height * 25.4 / 72,
        pdf_min_pt=pts,
        pdf_min_body_pt=audit["min_body_pt"],
        pdf_text_margin_mm=audit["text_margin_mm"],
        embedded_fonts=len(fonts),
        pdf_text_spans=len(spans),
        pdf_rasters=len(p.get_images()),
        transparent_ops=len(fades),
        opacity=" ".join(map(str, sorted(set(fades)))),
        svg_opacity=has_opacity,
    )
    eps = out / (tag + "_eps.png")
    subprocess.run(
        [
            "gs",
            "-q",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-dEPSCrop",
            "-sDEVICE=png16m",
            "-dGraphicsAlphaBits=4",
            "-dTextAlphaBits=4",
            "-r220",
            "-sOutputFile=" + str(eps),
            str(files["eps"]),
        ],
        check=True,
        timeout=90,
    )
    for kind, src in [("tif", files["tif"]), ("eps", eps), ("png", files["png"])]:
        with Image.open(src) as im:
            if kind == "tif":
                assert im.mode == "RGB" and all(abs(val - 600) < 0.1 for val in im.info["dpi"])
                result.update(tiff_width=im.width, tiff_height=im.height, tiff_mode=im.mode)
            if kind == "png" and im.mode == "RGBA":
                assert im.getextrema()[-1] == (255, 255)
            dpi = dict(eps=220, tif=600, png=360)[kind]
            err = max(abs(im.width * 72 / dpi - width), abs(im.height * 72 / dpi - height))
            assert err < 1.6, (tag, err)
            edges, parts, total = describe(np.asarray(im)[:, :, :3])
            ed = max(abs(edges - ref)) * max(width, height) * 25.4 / 72
            tv = 0.5 * abs(parts - block).sum()
            rgb = max(abs(total - avg))
            result.update({kind + "_edge_mm": ed, kind + "_tv": tv, kind + "_ink": rgb})
            assert ed < 0.96 and tv < 0.099 and rgb < 4.5, (tag, kind, ed, tv, rgb, edges, ref)
    result.update(
        {k + "_sha256": hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()}
    )
    return result


if __name__ == "__main__":
    args = sys.argv[1:]
    paths = sorted(
        [
            p
            for sub in ["Figures", "Supplementary_Figures"]
            for p in (dest / sub).glob("Fig*.pdf")
            if not args or p.stem in args
        ],
        key=lambda p: ("S" in p.stem, int(p.stem.strip("FigS"))),
    )
    assert paths
    res = []
    for p in paths:
        u = check(p)
        res.append(u)
        print(
            u["figure"],
            round(u["pdf_min_pt"], 2),
            u["transparent_ops"],
            u["opacity"],
            [round(u[x + "_tv"], 4) for x in ["eps", "tif", "png"]],
            flush=True,
        )
    with open(out / ("output_checks" + ("_trial" if args else "") + ".tsv"), "w") as g:
        w = csv.DictWriter(g, fieldnames=res[0], delimiter="\t")
        w.writeheader()
        w.writerows(res)
