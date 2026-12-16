"""Map canonical human MSigDB and PROGENy sets to HGNC IDs in the common panel."""

from base import *
import argparse

here = W / "refs/pathway"
V = W / "validation"


def build():
    h = pd.read_table(
        P / "data/ndma/hgnc_complete_set_google.tsv",
        usecols=["hgnc_id", "symbol", "prev_symbol", "alias_symbol", "status"],
    )
    h = h[h.status.eq("Approved")].copy()
    assert h.hgnc_id.is_unique and h.symbol.is_unique
    genes = pd.read_table(A / "rna/common_genes.tsv")
    lm = pd.read_table(A / "rna/landmark_map.tsv").query("both_observed")
    ref = h.set_index("hgnc_id").symbol
    symbols = ref.loc[genes.hgnc_id]
    assert len(symbols) == 18917
    exact = h.set_index("symbol").hgnc_id.to_dict()
    maps = []
    for tag in ["prev_symbol", "alias_symbol"]:
        y = h[["hgnc_id", tag]].dropna().copy()
        y[tag] = y[tag].str.split("|", regex=False)
        y = y.explode(tag).drop_duplicates()
        maps.append({s: g for s, g in zip(y[tag], y.hgnc_id) if s not in exact})
        for k in y.loc[y.duplicated(tag, keep=False), tag].unique():
            maps[-1][k] = "ambiguous"

    def match(s):
        if s in exact:
            return "exact", exact[s]
        for tag, mp in zip(("previous", "alias"), maps):
            if s in mp:
                return (tag, mp[s]) if mp[s] != "ambiguous" else ("ambiguous", "")
        return "none", ""

    rows = []

    def add(coll, sig, member, order, weight=1.0):
        hit, k = match(member)
        rows.append(
            dict(
                collection=coll,
                signature=sig,
                gene=member,
                order=order,
                weight=weight,
                match=hit,
                hgnc_id=k,
                official=ref.get(k, ""),
                measured=k in symbols.index,
                landmark=k in set_lm,
            )
        )

    set_lm = set(lm.hgnc_id)
    assert (
        sha(here / "hallmarks.gmt")
        == "56bba1300555fb6302844fc8cdca63406eb50fa1a2472ec86468747efb3fb89b"
    )
    for line in (here / "hallmarks.gmt").read_text().strip().splitlines():
        group, link, *terms = line.split("\t")
        assert group.startswith("HALLMARK_")
        for j, t in enumerate(terms):
            add("Hallmark", group[9:], t, j + 1)
    assert (
        sha(here / "model_human_full.rda")
        == "3094f1fa1bb5395c1074280402c0e30ef47ba9ec36f4829ca3e539d019255ee5"
    )
    a = pd.read_table(here / "progeny_1000.tsv")
    for sig, frame in a.groupby("pathway"):
        assert len(frame) == 1000
        assert frame["p.value"].is_monotonic_increasing
        for j, r in enumerate(frame.itertuples()):
            add("PROGENy", sig, r.gene, j + 1, r.weight)
    table = pd.DataFrame(rows)
    table["priority"] = table.match.map(
        {"exact": 0, "previous": 1, "alias": 2, "ambiguous": 3, "none": 4}
    )
    table = table.sort_values(["collection", "signature", "priority", "order"])
    table["retained"] = table.measured & ~table.duplicated(["collection", "signature", "hgnc_id"])
    table = table.sort_values(["collection", "signature", "order"])
    table.to_csv(
        V / "signature_map.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(table.groupby(["collection", "match"]).size())


def panel(limit=500, minimum=5):
    g = pd.read_table(
        V / "signature_map.tsv.gz", float_precision="round_trip", keep_default_na=False
    )
    g = g[g.collection.eq("Hallmark") | g.order.le(limit)].copy()
    summary = []
    for (k, s), d in g.groupby(["collection", "signature"]):
        h = d.loc[d.retained]
        x = h[h.landmark]
        summary.append(
            dict(
                collection=k,
                signature=s,
                source_size=len(d),
                shared_genes=len(h),
                landmarks=len(x),
                complement=len(h) - len(x),
                energy=(x.weight**2).sum() / (h.weight**2).sum(),
                eligible=len(x) >= minimum and len(h) - len(x) >= minimum,
            )
        )
    info = pd.DataFrame(summary)
    assert len(info) == 64
    return g[g.retained], info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    if p.parse_args().build:
        build()
    g, info = panel()
    info.to_csv(W / "stats/signature_coverage.tsv", sep="\t", index=False)
    print(info.groupby("collection").landmarks.describe().round(1).to_string())
    print("Unavailable")
    print(info[~info.eligible][["signature", "landmarks", "complement"]].to_string(index=False))
    print("Fewer than ten:", info.landmarks.lt(10).sum())
