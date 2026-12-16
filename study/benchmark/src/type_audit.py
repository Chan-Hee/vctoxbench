"""Check label placement in the final PDF coordinate system, including native plot labels."""

import pymupdf as fitz
from pathlib import Path
import csv, sys, re

W = Path(__file__).resolve().parents[1]


def placement(path):
    doc = fitz.open(path)
    page = doc[0]
    glyphs = []
    spans = []
    risks = []
    for num, trace in enumerate(page.get_texttrace()):
        st = "".join(chr(c[0]) for c in trace["chars"]).strip()
        if not st:
            continue
        if any(a in st for a in ("\u00ad", "\ufffd", "\x00", "☐")):
            risks.append(("missing character", st))
        size = trace["size"]
        if size < 5.39 and not (
            size >= 3.75 and len(st) <= 3 and all(s in "0123456789.+-−×eμρab" for s in st)
        ):
            risks.append(("small text", st, round(size, 3)))
        spans.append((size, st))
        dx, dy = trace["dir"]
        for c, g, o, box in trace["chars"]:
            if chr(c).isspace():
                continue
            x0, y0, x1, y1 = box
            if min(x0, y0, page.rect.width - x1, page.rect.height - y1) < -0.21:
                risks.append(("off page", st))
            if abs(dx * dy) > 0.001:
                continue
            glyphs.append((x0, y0, x1, y1, num, chr(c), st))
    glyphs.sort()
    for i, (l, t, r, b, ix, letter, s) in enumerate(glyphs):
        for j in range(i + 1, len(glyphs)):
            x0, y0, x1, y1, k, c, v = glyphs[j]
            if x0 >= r - 0.1:
                break
            if k == ix:
                continue
            a = min(x1, r) - x0
            h = min(b, y1) - max(t, y0)
            if a > 0.39 and h > 0.62 and a * h > 1.06 and h > 0.15 * min(b - t, y1 - y0):
                risks.append(("overlapping text", s, v))
    pix = page.get_pixmap(dpi=192)
    # Identify clipped strokes and panels. White edges at every side are expected.
    view = pix.samples_mv
    margin = min(
        [x[0] for x in glyphs]
        + [x[1] for x in glyphs]
        + [page.rect.width - x[2] for x in glyphs]
        + [page.rect.height - x[3] for x in glyphs]
    )
    for j in (0, pix.width - 1):
        if min(view[j * 3 :: pix.stride]) < 215:
            risks.append(("ink at vertical edge", j))
    for i in (0, pix.height - 1):
        if min(view[i * pix.stride : (i + 1) * pix.stride]) < 215:
            risks.append(("ink at horizontal edge", i))
    return dict(
        figure=path.stem,
        labels=len(spans),
        glyphs=len(glyphs),
        min_pt=round(min(s[0] for s in spans), 2),
        min_body_pt=round(min(s[0] for s in spans if len(s[1]) > 3), 2),
        text_margin_mm=round(margin * 25.4 / 72, 2),
        issues=repr(list(dict.fromkeys(risks))),
    )


if __name__ == "__main__":
    patterns = sys.argv[1:]
    paths = [
        (W / "proofs" / (v + ".pdf")) if "/" not in v and ".pdf" not in v else Path(v)
        for v in patterns
    ]
    if not paths:
        paths = sorted((W / "proofs").glob("Fig*.pdf"))
    rows = []
    for p in paths:
        r = placement(p)
        print(r["figure"], r["min_body_pt"], r["text_margin_mm"], r["issues"][:460])
        rows.append(r)
    with open(
        W / "validation/art" / ("type_trial.tsv" if patterns else "type_audit.tsv"), "w"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(r), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
