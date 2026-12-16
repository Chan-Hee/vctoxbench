"""Restore PDF links, add local reference/figure navigation and check the render is unaltered.

Run with the document environment after publish.py.
Local figure references stay in the current document. No file launch actions.
"""

from pathlib import Path
import collections, csv, docx, hashlib, json, os, re, sys
from docx.oxml.ns import qn
import pymupdf as pdf

P = Path(__file__).resolve().parent
D = Path(os.environ.get("AOT_OUT",P.parents[1]/"work/edition")).resolve()
F = D / "final"
badge = "PDF destinations verified"


def pixel(pg):
    p = pg.get_pixmap(dpi=108, alpha=False)
    return hashlib.sha256(p.samples_mv).hexdigest()


def txt(j):
    return re.sub(r"\s+", " ", j).strip()


def uri_list(w):
    for e in w.part.element.xpath(".//w:hyperlink[@r:id]"):
        yield "".join(q.text for q in e.xpath(".//w:t")), w.part.rels[e.get(qn("r:id"))].target_ref


def nav(path):
    stem = path.stem
    paper = stem.startswith("Manuscript")
    si = stem.startswith("Online_Resource_1")
    titlemap = json.loads(
        (P / ("supplementary_legends.json" if si else "legends.json")).read_text()
    )
    w = docx.Document(path.with_suffix(".docx"))
    uris = dict(uri_list(w))
    d = pdf.open(path)
    toc = d.get_toc(simple=False)
    # Convert nonbreaking spaces in office bookmarks to plain spaces before PDFDocEncoding.
    for entry in toc:
        entry[1] = entry[1].replace("\xa0", " ").replace("€", " ")
    src = [p.get_textpage() for p in d]
    whole = [a.extractText() for a in src]
    tables = {}
    figures = {}
    notes = {}
    cites = {}
    if si or paper:
        rows = list(
            csv.DictReader(
                (F / ("References_SI.tsv" if si else "References.tsv")).open(), delimiter="\t"
            )
        )
        assert not {r["URL"] for r in rows} - set(uris.values())
        for n, a in enumerate(whole):
            for m in re.finditer(r"^Table\s+(S?\d+) {2,}(.+)", a, flags=re.M):
                tables[m[1]] = (n, txt(m[0]))
        inventory = json.loads(path.with_suffix(".counts.json").read_text())
        assert len(tables) == inventory["n_tables"], tables
        assert len(tables) in ((17, 19) if si else (0, 2))
        assert len(set(tables) & {"1", "2"}) in (0,2)
        geometry = json.loads(path.with_suffix(".geometry.json").read_text())
        for f in geometry:
            key = f["figure"]
            title = "Fig. " + key + "   " + titlemap[key][0].split("**")[1].rstrip(".")
            figures[key] = (f["page"] - 1, title)
        for g in toc:
            if mm := re.search(r"^Supplementary Note\s+(\d+)\s", g[1]):
                notes[mm[1]] = (g[2] - 1, txt(g[1]))
        assert len(notes) == (22 if si else 0)
    clean_toc = []
    for t in toc:
        if t[1] in ("Main tables", "Main figures", "Supplementary tables", "Supplementary figures"):
            break
        clean_toc.append(t)
    for what, group in [("tables", tables), ("figures", figures)]:
        if group:
            clean_toc.append(
                [1, ("Supplementary " if si else "Main ") + what, next(iter(group.values()))[0] + 1]
            )
            for page, label in group.values():
                clean_toc.append([2, label, page + 1])
    old = [pixel(pg) for pg in d]
    if clean_toc:
        d.set_toc(clean_toc, collapse=1)
    links = [{} for n in d]
    counts = collections.Counter()

    def add(n, box, target, kind):
        box = pdf.Rect(box)
        key = tuple(round(x, 1) for x in box)
        if key in links[n]:
            assert links[n][key][0] == target, (links[n][key][0], target)
            return
        assert d[n].rect.contains(box) and not box.is_empty
        links[n][key] = (target, box)
        counts[kind] += 1

    for label, url in uris.items():
        assert url.startswith(("https://", "mailto:"))
        assert not re.search(r"\s", url), url
        matches = [(n, h) for n, s in enumerate(src) for h in s.search(label, quads=False)]
        assert matches, (stem, label)
        for n, h in matches:
            add(n, h, url, "external")
        for r in rows if si or paper else []:
            if r["URL"] == url:
                cited = r["Citation"]
                # Anchor at the beginning of each bibliography entry.
                pn, h = matches[0]
                anchor = src[pn].search(r["Citation"].split(" ")[0], quads=False)
                ys = [b.y0 for b in anchor if b.y0 <= h.y0 + 1 and b.x0 < 65]
                y = max(ys) if ys else h.y0 - 30
                cites[cited] = (pn, max(0, y - 30))
    for n, s in enumerate(src):
        a = whole[n]
        for acc in set(re.findall(r"\bGSE\d{5,9}\b", a)):
            for b in s.search(acc, quads=False):
                add(n, b, "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + acc, "GEO")
        for cited, dest in cites.items():
            if n < dest[0] and cited.split()[0] in a:
                for box in s.search(cited, quads=False):
                    add(n, box, dest, "citation")
        # Use the boxes of the matched characters. This disambiguates S1, S10
        # and S11, and supports references that wrap onto the next printed line.
        if not (paper or si):
            continue
        chars = []
        text = ""
        for block in s.extractRAWDICT()["blocks"]:
            for line in block.get("lines", []):
                arr = [c for span in line["spans"] for c in span["chars"]]
                text += "".join(c["c"] for c in arr) + "\n"
                chars.extend(arr + [None])

        def link_span(i, j, dest):
            box = None
            for c in chars[i:j] + [None]:
                if c is None:
                    if box:
                        add(n, box, dest, "display")
                    box = None
                elif box is None:
                    box = pdf.Rect(c["bbox"])
                else:
                    box.include_rect(c["bbox"])

        for prefix, dests in [("Tables?", tables), (r"Figs?\.", figures), ("Notes?", notes)]:
            if not dests:
                continue
            item = r"(S?\d+)(?:[a-j](?:[,–][a-j])*)?\b"
            pattern = r"\b" + prefix + r"\s+" + item
            for m in re.finditer(pattern, text):
                if m[1] not in dests or dests[m[1]][0] == n:
                    continue
                link_span(m.start(), m.end(), (dests[m[1]][0], 0))
                pos = m.end()
                if m[0].startswith(("Figs.", "Tables", "Notes")):
                    while True:
                        more = re.match(
                            r"(?:,\s*(?:and\s+)?|\s+and\s+|–)(" + item + ")", text[pos:]
                        )
                        if not more or more[2] not in dests:
                            break
                        if dests[more[2]][0] != n:
                            link_span(
                                pos + more.start(1), pos + more.end(1), (dests[more[2]][0], 0)
                            )
                        pos += more.end()
    for n, items in enumerate(links):
        pg = d[n]
        for link in pg.get_links():
            pg.delete_link(link)
        for target, b in items.values():
            if isinstance(target, str):
                pg.insert_link(dict(kind=pdf.LINK_URI, uri=target, **{"from": b}))
            else:
                pg.insert_link(
                    dict(
                        kind=pdf.LINK_GOTO,
                        page=target[0],
                        to=pdf.Point(0, target[1]),
                        **{"from": b},
                    )
                )
    tmp = path.with_suffix(".linking.pdf")
    d.save(tmp, garbage=4, deflate=True)
    d.close()
    with pdf.open(tmp) as out:
        assert len(out) == len(old) and len(out.get_toc()) == len(clean_toc)
        assert all("€" not in title and "�" not in title for _,title,_ in out.get_toc())
        have = set()
        for n, pg in enumerate(out):
            assert pixel(pg) == old[n], (stem, n)
            targetlist = pg.get_links()
            assert len(targetlist) == len(links[n]), (stem, n)
            for get in targetlist:
                assert get["kind"] in [pdf.LINK_URI, pdf.LINK_GOTO]
                if get["kind"] == pdf.LINK_URI:
                    have.add(get["uri"])
                else:
                    assert 0 <= get["page"] < len(out)
        assert set(uris.values()) <= have, (stem, set(uris.values()) - have)
    tmp.replace(path)
    print(
        stem,
        len(old),
        "pages,",
        len(clean_toc),
        "bookmarks,",
        dict(counts),
        sum(counts.values()),
        "targets.",
        badge,
        flush=True,
    )


if __name__ == "__main__":
    files = [F/(key+".pdf") for key in ["Manuscript","Online_Resource_1"]]
    for name in files:
        if not sys.argv[1:] or name.stem in sys.argv[1:]:
            nav(name)
