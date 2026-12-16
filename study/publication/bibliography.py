"""Reference list and RIS export for the journal and its supplementary notes.
Registry records retain full authorship. The display list shortens long author lists only.
"""

from pathlib import Path
from collections import OrderedDict
import html, json, re, unicodedata

root = Path(__file__).resolve().parent


def normalize(s):
    return "".join(
        z for z in unicodedata.normalize("NFD", s.casefold()) if z.isascii() and z.isalnum()
    )


def initials(name):
    bits = re.split(r"\s+", name.strip())
    return "".join(w[0] for x in bits for w in re.split(r"[-.]", x) if w)


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", "", str(s)))).strip()


def one(d, k):
    return (d.get(k) or [""])[0]


abbr = {
    "AhRgene": "FEBS J",
    "P53gene": "Cell Mol Life Sci",
    "Liberzon": "Cell Syst",
    "Cyp": "Mol Pharmacol",
    "ISRgene": "J Cell Biol",
    "Szalai": "Nucleic Acids Res",
    "NRFgene": "Redox Biol",
    "ERgene": "Toxicol Sci",
    "UMAP": "J Open Source Softw",
    "Harrill": "Toxicol Sci",
    "Sedykh": "Environ Health Perspect",
    "PaulFriedman": "Toxicol Sci",
    "Kim": "Bioinformatics",
    "Brouwer": "Brief Bioinform",
    "Zhang": "Brief Bioinform",
    "Lee": "Brief Bioinform",
    "Ebner": "J Chem Inf Model",
    "Buick": "Genes Environ",
    "DeepICER": "Acta Pharm Sin B",
    "Efron": "Ann Stat",
    "PRC": "PLoS One",
    "Franzosa": "NPJ Syst Biol Appl",
    "Split": "NPJ Drug Discov",
}


class Entry:
    def __init__(
        self,
        key,
        auth,
        year,
        title,
        journal="",
        short="",
        volume="",
        pages="",
        doi="",
        url="",
        ty="JOUR",
        issue="",
        accessed="",
    ):
        self.key = key
        self.authors = [
            tuple(unicodedata.normalize("NFC", clean(k)) for k in parts) for parts in auth
        ]
        auth = self.authors
        self.year = str(year)
        self.title = clean(title).rstrip(".")
        self.journal = clean(journal)
        self.abbr = clean(short) or self.journal
        self.volume = volume
        self.issue = issue
        self.pages = pages.replace("–", "-")
        self.doi = doi
        self.url = ("https://doi.org/" + doi) if doi else url
        # Provenance records may link to the proceedings even when a DOI is available.
        self.source_url = url or self.url
        self.ty = ty
        self.accessed = accessed
        assert auth and year and self.title and self.url, key
        self.first = auth[0][0]
        self.author = self.first + (
            " and " + auth[1][0] if len(auth) == 2 else " et al." if len(auth) > 2 else ""
        )
        self.print_year = self.year + {"HuangA":"a", "Huang":"b"}.get(self.key,"")
        self.cite = f"{self.author} {self.print_year}"
        self.order = (
            normalize(self.first),
            min(len(auth), 3),
            normalize(auth[1][0]) if len(auth) == 2 else "",
            self.print_year,
            self.key,
        )

    def display(self):
        names = [
            " ".join(p for p in (family, initials(given), suffix) if p)
            for family, given, suffix in self.authors
        ]
        prefix = ", ".join(names if len(names) <= 5 else names[:3]) + (
            " et al" if len(names) > 5 else ""
        )
        base = f"{prefix} ({self.print_year}) {self.title}. "
        if self.ty == "ELEC":
            return base, self.url, " Accessed 14 Dec 2026"
        if self.ty == "BOOK":
            return base + "OECD Publishing, Paris. ", self.url, ""
        pub = self.abbr
        if self.volume:
            pub += " " + self.volume
        if self.pages:
            pub += ":" + self.pages.replace("-", "–")
        return base + pub + ". ", (self.url if self.doi or self.ty == "CONF" else ""), ""

    def ris(self):
        out = [("TY", self.ty), ("ID", self.key), ("TI", self.title)]
        out.extend(("AU", f + ", " + g + (", " + s if s else "")) for f, g, s in self.authors)
        out += [("PY", self.year)]
        if self.ty == "BOOK":
            out += [("PB", "OECD Publishing"), ("CY", "Paris")]
        elif self.ty == "CONF":
            out += [("T2", self.journal)]
        else:
            out += [("JO", self.journal), ("JA", self.abbr)]
        out += [("VL", self.volume), ("IS", self.issue)]
        out += list(zip(["SP", "EP"], self.pages.split("-", 1)))
        out += [("DO", self.doi), ("UR", self.url), ("Y2", self.accessed)]
        return "".join(f"{tag}  - {clean(x)}\n" for tag, x in out if x) + "ER  - \n\n"


def build():
    entries = {}
    for p in sorted((root / "registry").glob("*.json")):
        k = p.stem
        o = json.loads(p.read_text())
        date = o.get("published-print") or o["published"]
        auth = [
            (a.get("family", a.get("name", "")), a.get("given", ""), a.get("suffix", ""))
            for a in o["author"]
        ]
        # Apply publisher corrections to the author list retained in RIS.
        # The deposited records in registry/ predate these corrections.
        if k == "Judson":  # https://doi.org/10.1093/toxsci/kfw148
            auth = [("Kothiya" if f == "Kothya" and g == "Parth" else f, g, s) for f, g, s in auth]
        if k == "Muratov":  # https://doi.org/10.1039/d0cs90041a
            auth = [("Curtarolo" if f == "Curtalolo" and g == "Stefano" else f, g, s) for f, g, s in auth]
        short = abbr.get(k, one(o, "short-container-title").replace(".", ""))
        pages = o.get("page") or o.get("article-number") or ("85" if k == "Huang" else "")
        # Use the issue pagination from the archival PDF and PubMed (PMID 40640612).
        if k == "Yu":
            pages = "960-982"
        title = o["title"][0]
        if k == "AhRgene":
            title = "11-Cl-BBQ, a select modulator of AhR-regulated transcription, suppresses lung cancer cell growth via activation of p53 and p27Kip1"
        entries[k] = Entry(
            k,
            auth,
            date["date-parts"][0][0],
            title,
            one(o, "container-title"),
            short,
            o.get("volume", ""),
            pages,
            doi=o["DOI"],
            ty="BOOK" if k == "OECD" else "JOUR",
            issue=o.get("issue", ""),
        )
    for k, o in json.loads((root / "other_references.json").read_text()).items():
        authors = [(a.split(",")[0], a.split(",")[1].strip(), "") for a in o["AU"]]
        pages = "-".join(x for x in (one(o, "SP"), one(o, "EP")) if x)
        entries[k] = Entry(
            k,
            authors,
            one(o, "PY"),
            one(o, "TI"),
            one(o, "JO") or one(o, "T2"),
            one(o, "JA"),
            one(o, "VL"),
            pages,
            doi=one(o, "DO"),
            url=one(o, "UR"),
            ty=one(o, "TY"),
            accessed=one(o, "Y2"),
        )
    return entries


references = build()
pattern = re.compile(r"\[@([A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)\]")


class Citations:
    def __init__(self, supplementary=False):
        self.used = OrderedDict()
        self.refs = dict(references)
        # The supplementary bibliography also includes the serum/time experiment.
        if supplementary:
            from copy import copy
            for key,suffix in {"Harrill":"a","Pilot":"b"}.items():
                e=copy(references[key])
                e.print_year=e.year+suffix
                e.cite=f"{e.author} {e.print_year}"
                e.order=(*e.order[:-2],e.print_year,key)
                self.refs[key]=e

    def sub(self, match):
        keys = match.group(1).split(",")
        rows = sorted([self.refs[k] for k in keys], key=lambda r: (r.year, r.order))
        for r in rows:
            self.used[r.key] = r
        return "(" + "; ".join(q.cite for q in rows) + ")"

    def apply(self, txt):
        txt = pattern.sub(self.sub, txt)
        assert "[@" not in txt, txt
        return txt

    def entries(self):
        return sorted(self.used.values(), key=lambda r: r.order)

    def export(self, stem):
        rows = self.entries()
        Path(str(stem) + ".ris").write_text("".join(x.ris() for x in rows), encoding="utf-8")
        Path(str(stem) + ".tsv").write_text(
            "ID\tCitation\tTitle\tYear\tSource\tDOI\tURL\n"
            + "".join(
                "\t".join((r.key, r.cite, r.title, r.year, r.journal, r.doi, r.url)) + "\n"
                for r in rows
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    for r in sorted(references.values(), key=lambda x: x.order):
        print(r.key, "".join(r.display()))
