"""Make accessible Word manuscripts and replace the PDF proof's raster plots with the print originals.

Run after the artwork and text have been compiled. Each inline picture has a caption, an alternative description
and the same geometry as the PDF master. The DOCX remains the editable submission.
"""

import io, json, os, re, subprocess, sys, tempfile, argparse, shutil, zipfile
from pathlib import Path
from functools import lru_cache
from docx import Document
from docx.shared import Pt, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align, WD_TAB_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from lxml import etree
import pymupdf as pdf
from bibliography import Citations
from tables import main_tables

P = Path(__file__).resolve().parent
W = P.parent
D = Path(os.environ.get("AOT_OUT",P.parents[1]/"work/edition")).resolve()
INK = "151B23"
TEXT = "343F49"
SUB = "506073"
PALE = "D3DCE3"
BLUE = "1B4F73"
DARK = "1A2B3A"
SANS = "Arial"
SERIF = "Times New Roman"
TEMPLATE_TITLE = (P / "main.md").read_text().splitlines()[0].removeprefix("# ")
meta = json.loads((P / "metadata.json").read_text())
names = [a["given"] + " " + a["family"] for a in meta["authors"]]
corr = [a for a in meta["authors"] if a.get("corresponding")][0]
byline = ", ".join(names)
params = {"width": 174, "margin": 18, "top": 18.0, "bottom": 17.5}
TABLES = os.environ.get("AOT_TABLES", "online")
if TABLES not in {"article", "online"}:
    raise ValueError("AOT_TABLES must be article or online")
COLORS = {"L": Align.LEFT, "C": Align.CENTER, "R": Align.RIGHT}


def tag(name, **fields):
    node = OxmlElement(name)
    for k, v in fields.items():
        node.set(qn(k.replace("_", ":", 1)), str(v))
    return node


def setfont(element, name, size=None, bold=None, color=None):
    ft = element.font
    ft.name = name
    if size:
        ft.size = Pt(size)
    if color:
        ft.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        ft.bold = bool(bold)
    rpr = element.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is not None:
        for t in ["w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"]:
            fonts.attrib.pop(qn(t), None)
        fonts.set(qn("w:eastAsia"), name)
    return element


def style(doc, id, font, size, space, after, before=0, bold=False, color=INK, keep=False):
    sty = doc.styles[id] if id in doc.styles else doc.styles.add_style(id, WD_STYLE_TYPE.PARAGRAPH)
    if id != "Normal":
        sty.base_style = doc.styles["Normal"]
    setfont(sty, font, size, bold, color)
    st = sty.paragraph_format
    st.space_after = Pt(after)
    st.space_before = Pt(before)
    st.line_spacing = Pt(space)
    st.widow_control = True
    st.keep_with_next = keep
    st.keep_together = keep
    st.alignment = Align.LEFT
    for t in sty.element.xpath('.//w:jc[@w:val="both"]'):
        t.set(qn("w:val"), "left")
    return sty


def setup(doc, kind):
    si = kind == "supp"
    cp = doc.core_properties
    cp.author = byline
    cp.last_modified_by = ""
    cp.title = TEMPLATE_TITLE
    cp.subject = "Online Resource 1" if si else "Original article"
    cp.keywords = "Toxicogenomics, chemical screening, QSAR, perturbation prediction, transcriptomics"
    cp.comments = ""
    cp.language = "en-GB"
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = sec.right_margin = Mm(params["margin"])
    sec.top_margin = Mm(params["top"] if si else 15)
    sec.bottom_margin = Mm(params["bottom"] if si else 15)
    sec.footer_distance = Mm(8.0)
    if not doc.settings.element.xpath('./w:doNotAutoCompressPictures'):
        doc.settings.element.append(tag("w:doNotAutoCompressPictures"))
    sty = style(doc, "Normal", SERIF, 10, 13.7 if si else 13.2, 5.8 if si else 5.0)
    sty.element.get_or_add_rPr().append(tag("w:lang", w_val="en-GB"))
    style(doc, "Article title", SANS, 15.5, 18.9, 7.3, 0, True, INK, True)
    style(doc, "Byline", SANS, 10.7, 13.3, 2.7, 0, True, DARK, True)
    style(doc, "Affiliation", SANS, 8.9, 11.5, 1.8, 0, False, TEXT, True)
    style(doc, "Article subtitle", SANS, 11, 14.2, 8, 0, False, TEXT, True)
    style(doc, "Heading 1", SANS, 13, 16.4, 5.5, 8.6, True, INK, True)
    style(doc, "Heading 2", SANS, 11.2, 14.2, 4.4, 6.5, True, INK, True)
    style(doc, "Heading 3", SANS, 9.7, 12, 3.3, 5.4, True, TEXT, True)
    style(doc, "Index terms", SANS, 9.0, 12.3, 7, 1, color=TEXT)
    style(doc, "Display title", SANS, 10, 13, 4, 7, False, INK, True)
    style(doc, "Display part", SANS, 9.2, 11.8, 2.4, 4.6, True, TEXT, True)
    style(doc, "Table cell", SANS, 9, 11.3, 0, 0)
    style(doc, "Legend text", SANS, 9.0, 11.9 if si else 11.55, 8, 2, False, INK)
    style(doc, "Table note", SERIF, 9.2, 11.2, 2.3, 2.8, False, TEXT)
    style(doc, "Reference", SERIF, 9.5, 11.9 if si else 11.7, 3.5 if si else 2.05)
    style(doc, "Folio", SERIF, 10, 12, 0, 0)
    style(doc, "Section flag", SANS, 10.5, 13.5, 7, 0, True, INK, True)
    foot = sec.footer.paragraphs[0]
    foot.style = doc.styles["Folio"]
    foot.alignment = Align.RIGHT
    # PAGE is the only dynamic field.
    foot._p.append(tag("w:fldSimple", w_instr="PAGE"))


def link(par, target, display):
    run = par.add_run(display)
    run.font.color.rgb = RGBColor.from_string(BLUE)
    run.underline = False
    loc = par.part.relate_to(target, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    h = tag("w:hyperlink", r_id=loc)
    h.append(run._r)
    par._p.append(h)


def emphasize(p, s):
    s = re.sub(r"(\d) (µM|h|mM|min|µg|mL|µL|s)\b", r"\1 \2", s)
    s = re.sub(r"\b(Fig\.|Figs\.|Table|Note) ([S\d])", r"\1 \2", s)
    for x in re.split(r"(\^\{[a-z]\}|\*\*[^*]+\*\*|\*[^*]+\*|\[[^]]+\]\(https?://[^)]+\))", s):
        if x.startswith("^{") and x.endswith("}"):
            p.add_run(x[2:-1]).font.superscript = True
        elif x.startswith("**") and x.endswith("**"):
            p.add_run(x[2:-2]).bold = True
        elif x.startswith("*") and x.endswith("*"):
            p.add_run(x[1:-1]).italic = True
        elif m := re.fullmatch(r"\[([^]]+)\]\((https?://[^)]+)\)", x):
            link(p, m[2], m[1])
        elif x:
            p.add_run(x)


def cellsides(cell, top, bottom):
    b = tag("w:tcBorders")
    if top:
        b.append(tag("w:top", w_val="single", w_sz=6, w_color=TEXT))
    if bottom:
        col, sz = bottom
        b.append(tag("w:bottom", w_val="single", w_sz=sz, w_color=col))
    cell._tc.get_or_add_tcPr().append(b)


def table_geom(tbl, pad):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    pr = tbl._tbl.tblPr
    margins = tag("w:tblCellMar")
    for s, v in [("top", pad), ("bottom", pad), ("left", 60), ("right", 60)]:
        margins.append(tag("w:" + s, w_w=v, w_type="dxa"))
    pr.append(margins)


class Article:
    def __init__(self, args):
        self.args = args
        self.doc = Document()
        setup(self.doc, args.kind)
        self.si = args.kind == "supp"
        self.display_title = TEMPLATE_TITLE
        self.doc.core_properties.title = self.display_title
        self.out = D / "final"
        self.out.mkdir(exist_ok=True,parents=True)
        self.figdir = D
        self.name = "Online_Resource_1" if self.si else "Manuscript"
        self.file = self.out / self.name
        self.tables = {} if self.si else main_tables()
        self.legends = json.loads((P / "legends.json").read_text())
        if self.si:
            from supplementary_tables import supplements

            self.tables = supplements()
            self.legends = json.loads((P / "supplementary_legends.json").read_text())
        if TABLES == "online":
            self.tables = {**main_tables(), **self.tables} if self.si else {}
        self.cites = Citations(supplementary=self.si)
        self.nextpage = False
        self.last = None
        self.n = 0
        self.figure_files = []
        self.counts = {"article": 0, "references": 0, "captions": 0, "tables": 0, "abstract": 0}
        self.in_abstract = False

    def words(self, s, kind):
        n = len(re.findall(r"\S+", s.replace("*", "").replace("·", " ")))
        self.counts[kind] += n
        if kind == "article" and self.in_abstract:
            self.counts["abstract"] += n

    def para(self, text="", style="Normal", kind="article", keep=False):
        p = self.doc.add_paragraph(style=style)
        if self.nextpage:
            p.paragraph_format.page_break_before = True
            p.paragraph_format.space_before = Pt(0)
            self.nextpage = False
        if keep:
            p.paragraph_format.keep_together = True
        if text:
            text = self.cites.apply(text)
            emphasize(p, text)
            self.words(text, kind)
        self.last = p
        return p

    def front_matter(self):
        p = self.para(byline, "Byline")
        self.para(meta["affiliation"], "Affiliation")
        co = "Correspondence to " + corr["given"] + " " + corr["family"] + "   "
        p = self.para(co, "Affiliation")
        link(p, "mailto:" + corr["email"], corr["email"])
        self.words(corr["email"], "article")
        p = self.para("ORCID   ", "Affiliation")
        for i, a in enumerate(meta["authors"]):
            p.add_run(("      " if i else "") + a["initials"] + " ")
            link(p, "https://orcid.org/" + a["orcid"], a["orcid"])
        self.words(" ".join(q["initials"] + " " + q["orcid"] for q in meta["authors"]), "article")
        if self.si:
            self.para(meta["journal"] + "   ·   Online Resource 1", "Affiliation")
        else:
            p = self.para("**Acknowledgements**   " + meta["acknowledgements"], "Table note")
            p.paragraph_format.keep_with_next = True

    def table(self, key, pad=48):
        title, parts, notes = self.tables[key]
        self.para("**Table " + key + "**   " + title, "Display title", "tables")
        for t in parts:
            if t["subtitle"]:
                self.para(t["subtitle"], "Display part", "tables")
            tbl = self.doc.add_table(rows=0, cols=len(t["headers"]))
            table_geom(tbl, pad)
            for col, w in zip(tbl.columns, t["widths"]):
                col.width = Mm(w)
            for i, vals in enumerate([t["headers"]] + t["rows"]):
                if i in t.get("groups",{}):
                    row=tbl.add_row()
                    row._tr.get_or_add_trPr().append(tag("w:cantSplit"))
                    merged=row.cells[0].merge(row.cells[-1])
                    merged.width=Mm(sum(t["widths"]))
                    cellsides(merged,False,(PALE,4))
                    par=merged.paragraphs[0]
                    par.style="Table cell"
                    par.paragraph_format.keep_with_next=True
                    par.paragraph_format.space_before=Pt(2.3)
                    par.paragraph_format.space_after=Pt(.7)
                    par.paragraph_format.line_spacing=Pt(11.7)
                    group_title=t["groups"][i]
                    rr=par.add_run(group_title)
                    rr.bold=True
                    rr.font.size=Pt(8.95)
                    rr.font.color.rgb=RGBColor.from_string(TEXT)
                    self.words(group_title,"tables")
                row = tbl.add_row()
                pr = row._tr.get_or_add_trPr()
                pr.append(tag("w:cantSplit"))
                if i == 0:
                    pr.append(tag("w:tblHeader"))
                for j, (c, z, w, al) in enumerate(zip(row.cells, vals, t["widths"], t["align"])):
                    c.width = Mm(w)
                    c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    cellsides(
                        c,
                        i == 0,
                        (TEXT, 6) if i == len(t["rows"]) else (SUB, 4) if i == 0 else (PALE, 3),
                    )
                    p = c.paragraphs[0]
                    p.style = "Table cell"
                    p.alignment = COLORS[al]
                    p.paragraph_format.keep_together = True
                    p.paragraph_format.line_spacing = Pt(t["size"] * 1.225)
                    p.paragraph_format.keep_with_next = i == 0
                    z = self.cites.apply(str(z))
                    self.words(z, "tables")
                    emphasize(p, z)
                    for r in p.runs:
                        r.font.size = Pt(t["size"])
                        if i == 0:
                            r.bold = True
        for note in notes:
            self.para(note, "Table note", "tables", True)

    def figure(self, key, width=174):
        desc, alt = self.legends[key]
        subdir = "Supplementary_Figures" if key.startswith("S") else "Figures"
        fig = self.figdir / subdir / ("Fig" + key + ".pdf")
        assert fig.is_file(), fig
        with pdf.open(fig) as d:
            assert len(d) == 1
            page = d[0]
            native = page.rect
            max_mm = 234 if not self.si else 229.8
            width = min(width, max_mm * native.width / native.height)
            # Keep lossless PNGs in Word. The vector output goes directly into the PDF proof below.
            data = page.get_pixmap(dpi=600 if self.args.final else 180, alpha=False).tobytes("png")
        p = self.para()
        p.alignment = Align.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(0.1)
        p.paragraph_format.space_after = Pt(2)
        shape = p.add_run().add_picture(io.BytesIO(data), width=Mm(width))
        shape._inline.docPr.set("descr", alt)
        shape._inline.docPr.set("title", "Fig. " + key)
        shape._inline.docPr.set("name", "Fig" + key)
        self.figure_files.append((key, fig, width))
        caption = "**Fig. " + key + "**   " + desc
        assert not desc.endswith(".")
        leg = self.para(caption, "Legend text", "captions", True)
        if self.si:
            leg.paragraph_format.space_after = Pt(0)

    def bibliography(self):
        self.para("References", "Heading 1", "references")
        seen = set()
        for bid,entry in enumerate(self.cites.entries(),1):
            if entry.cite in seen:
                raise ValueError("Ambiguous citation " + entry.cite)
            seen.add(entry.cite)
            para = self.para(style="Reference", keep=True)
            para._p.append(tag("w:bookmarkStart", w_id=bid, w_name="Ref_"+entry.key))
            para.paragraph_format.left_indent = Mm(5)
            para.paragraph_format.first_line_indent = Mm(-5)
            before, url, after = entry.display()
            self.words(before + url + after, "references")
            if url:
                para.add_run(before)
                link(para, url, url)
            else:
                # A print reference without a DOI links the title to its stable catalogue.
                left, title, right = before.partition(entry.title)
                assert entry.url and title
                para.add_run(left)
                link(para, entry.url, title)
                para.add_run(right)
            if after:
                para.add_run(after)
            para._p.append(tag("w:bookmarkEnd", w_id=bid))
        self.cites.export(self.out / ("References_SI" if self.si else "References"))

    def citation_links(self):
        """Make in-text citations jump to the corresponding reference in Word."""
        ids={a.cite:a.key for a in self.cites.entries()}
        if not ids:return
        match=re.compile(r"(?<!\w)("+"|".join(map(re.escape,sorted(ids,key=len,reverse=True)))+r")(?!\w)")
        linked=set()
        paras=self.doc.paragraphs+[p for t in self.doc.tables for row in t.rows for c in row.cells for p in c.paragraphs]
        for p in paras:
            if p.style.name=='Reference':continue
            before=p.text
            for run in list(p.runs):
                parts=match.split(run.text)
                if len(parts)==1:continue
                tail=run._r
                run.text=parts[0]
                for j,w in enumerate(parts[1:]):
                    if not w:continue
                    rr=p.add_run(w)
                    if j%2==0:
                        linked.add(ids[w])
                        elem=tag('w:hyperlink',w_anchor='Ref_'+ids[w])
                        if run.font.size is not None:rr.font.size=run.font.size
                        rr.font.color.rgb=RGBColor.from_string(BLUE)
                        rr.underline=False
                        elem.append(rr._r)
                    else:elem=rr._r
                    tail.addnext(elem)
                    tail=elem
            assert before==p.text
        assert set(ids.values())==linked,set(ids.values())-linked

    def load(self):
        text = (P / ("supplement.md" if self.si else "main.md")).read_text()
        # Only the table location and its citation change between layouts.
        if TABLES == "online":
            if self.si:
                text = text.replace("## Study populations and guide to the analyses",
                    "## Study populations and model families\n\n[TABLE1,22]\n\n[TABLE2,18]\n\n"
                    "---\n\n## Study populations and guide to the analyses")
            else:
                text, removed = re.subn(r"(?m)^\[TABLE[12],\d+\]$", "", text)
                assert removed == 2
                text, calls = re.subn(r"\(Table ([12])\)", r"(Table \1 in Online Resource 1)", text)
                assert calls >= 2
        if not self.args.final:text=re.sub(r"\[\[[A-Z_]+\]\]", "", text)
        if self.args.final:
            assert not re.search(r"\{\{|\}\}|\bTBD\b|\bTODO\b|\[\[", text)
        return text

    def build(self):
        for ln in self.load().splitlines():
            s = ln.strip()
            if not s:
                continue
            if not self.si and s.startswith(("Virtual cell models trained", "### Model training and evaluation", "[FIG1]")):
                self.nextpage = True
            if not self.si and TABLES == "article" and s.startswith("### Virtual cell models and adaptation"):
                self.nextpage = True
            if s == "---":
                self.nextpage = True
            elif s.startswith("# "):
                if self.si:
                    self.para("Supplementary information", "Section flag")
                self.para(s[2:], "Article title")
                self.front_matter()
            elif s.startswith("## "):
                self.in_abstract = False
                self.para(s[3:], "Heading 1")
                self.in_abstract = s == "## Abstract"
            elif s.startswith("### "):
                self.para(s[4:], "Heading 2")
            elif s.startswith("#### "):
                self.para(s[5:], "Heading 3")
            elif s.startswith("Keywords "):
                self.in_abstract = False
                self.para("**Keywords**   " + s[9:], "Index terms")
            elif m := re.fullmatch(r"\[TABLE(S?[0-9]+)(?:,(\d+))?\]", s):
                self.table(m[1], int(m[2] or "46"))
            elif m := re.fullmatch(r"\[FIG(S?[0-9]+)(?:,([0-9.]+))?\]", s):
                self.figure(m[1], float(m[2] or "174"))
            elif s == "[REFERENCES]":
                self.nextpage = self.si
                self.bibliography()
            elif s.startswith("[SMALL]"):
                self.para(s[7:], "Table note")
            else:
                self.para(s)
        if self.args.converted is None:
            self.citation_links()
            self.doc.save(self.file.with_suffix(".docx"))
        else:
            assert self.args.converted.stat().st_mtime >= self.file.with_suffix(".docx").stat().st_mtime
        self.counts["n_references"] = len(self.cites.entries())
        self.counts["n_figures"] = len(self.figure_files)
        self.counts["n_tables"] = len(self.tables)
        words = sum(self.counts[k] for k in ["article", "captions", "references"])
        self.counts["journal_words"] = words
        self.counts["page_estimate"] = round(
            words / 750 + 0.5 * (len(self.tables) + len(self.figure_files)), 3
        )
        print(self.name, self.counts, flush=True)
        if not self.si and self.args.final:
            assert 150 <= self.counts["abstract"] <= 250
            # Keep the full author review edition open to changes in display count.
            if self.counts["page_estimate"] > 10:
                print("Review edition exceeds the estimated ten-page allocation.",flush=True)
        self.file.with_suffix(".counts.json").write_text(json.dumps(self.counts, indent=2))
        if not self.args.word_only:
            self.vectorize()

    def vectorize(self):
        # A dedicated LibreOffice profile avoids touching any GUI document.
        with tempfile.TemporaryDirectory(prefix="vc-doc-") as temp:
            folder = Path(temp)
            cmd = [
                "libreoffice",
                "-env:UserInstallation=" + (folder / "profile").as_uri(),
                "--headless",
                "--convert-to",
                'pdf:writer_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},'
                '"ReduceImageResolution":{"type":"boolean","value":"false"}}',
                "--outdir",
                temp,
                str(self.file.with_suffix(".docx")),
            ]
            converted = self.args.converted
            if converted is None:
                subprocess.run(cmd, check=True, text=True, timeout=420,
                    env={k: v for k, v in os.environ.items() if k != "RR"})
                converted = folder / (self.name + ".pdf")
            with pdf.open(converted) as doc:
                k = 0
                log = []
                for page in doc:
                    txt = page.get_text().strip().split("\n")
                    print(
                        "%2d %3d" % (page.number + 1, len(txt)),
                        " ".join(txt[2:4])[:53],
                        " … ",
                        " ".join(txt[-3:-1])[-42:],
                    )
                    for im in page.get_image_info(xrefs=True):
                        rect = pdf.Rect(im["bbox"])
                        if rect.width < 300:
                            continue
                        key, fp, width = self.figure_files[k]
                        k += 1
                        assert abs(rect.width * 25.4 / 72 - width) < 0.3
                        assert rect.y1 < page.rect.height - 22 and rect.y0 > 22
                        assert re.search(r"Fig\.\s*" + key + r"\b", page.get_text()), (
                            key,
                            page.number,
                        )
                        # The bitmap is used to locate the plot. Replace its content to
                        # preserve the original fonts, linework and transparency in print.
                        with pdf.open(fp) as src:
                            assert (
                                abs(
                                    rect.width / rect.height
                                    - src[0].rect.width / src[0].rect.height
                                )
                                < 0.0015
                            )
                            page.delete_image(im["xref"])
                            page.show_pdf_page(rect, src, 0, overlay=True, keep_proportion=True)
                        log.append(
                            dict(figure=key, page=page.number + 1, bbox=list(rect), width_mm=width)
                        )
                assert k == len(self.figure_files)
                doc.set_metadata(
                    dict(
                        title=self.display_title,
                        subject=("Online Resource 1" if self.si else "Original article"),
                        author=byline,
                    )
                )
                doc.save(self.file.with_suffix(".pdf"), garbage=4, deflate=True, clean=True)
                self.file.with_suffix(".geometry.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("kind", choices=["main", "supp"], nargs="?", default="main")
    a.add_argument("--final", action="store_true")
    a.add_argument("--word-only", action="store_true")
    a.add_argument("--converted",type=Path,help="Use an existing PDF conversion of the current DOCX")
    Article(a.parse_args()).build()
