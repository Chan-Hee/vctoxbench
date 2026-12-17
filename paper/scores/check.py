"""Recalculate principal estimates from held-out scores. Python 3.10+ standard library."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from math import isclose
from itertools import groupby
from hashlib import sha256
import csv
import gzip

ROOT = Path(__file__).resolve().parent
FAMILIES = ("PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "DCE", "CG")


def read(name):
    path = ROOT / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def data(name):
    return read("data/" + name)


def grouped(records, *fields):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def check_files():
    # Recompute every supplied digest, without accessing a network or upstream archive.
    manifest = ROOT / "SHA256SUMS"
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    panels = list(read("figures/Index.tsv"))
    assert len({r["figure"] for r in panels}) == 24
    for r in panels:
        path = ROOT / "figures" / r["file"]
        assert sha256(path.read_bytes()).hexdigest() == r["sha256"]
    print("Sources verified for 24 figures and", len(panels), "panel files.")


def auc(records, col):
    # Count concordant active–inactive pairs, giving tied scores half credit.
    pairs = sorted((float(r[col]), int(r["y"])) for r in records)
    pos = neg = 0
    good = 0.
    for _, tied in groupby(pairs, key=lambda item: item[0]):
        counts = Counter(y for _, y in tied)
        good += counts[1] * (neg + 0.5 * counts[0])
        neg += counts[0]
        pos += counts[1]
    return good / (pos * neg)


def macro(tasks, col):
    return mean(auc(g, col) for g in tasks.values())


def near(x, y, tolerance=1e-11):
    assert isclose(x, float(y), abs_tol=tolerance, rel_tol=0), (x, y)


def ordered(records, col):
    return sorted(records, key=lambda r: (-float(r[col]), sha256(r["parent_key"].encode()).hexdigest()))


def discrimination():
    units = list(data("scores.tsv.gz"))
    tasks = grouped(units, "setting", "assay")
    blocks = grouped(units, "setting", "assay", "outer")
    fold = {r["parent_key"]: r for r in data("folds.tsv")}
    assert len(fold) == 11459 and len({r["split_group"] for r in fold.values()}) == 5391
    assert len(units) == 11097 and len(tasks) == 12 and len(blocks) == 60
    assert len({r["parent_key"] for r in units}) == 1839
    assert len({(r["parent_key"], r["assay"], r["setting"]) for r in units}) == 11097
    groups = defaultdict(set)
    for r in fold.values():
        groups[r["split_group"]].add((r["outer_fold"], *(r[f"inner_{i}"] for i in range(1, 6))))
    assert all(len(v) == 1 for v in groups.values())
    for r in units:
        z = fold[r["parent_key"]]
        assert r["outer"] == z["outer_fold"] and r["split_group"] == z["split_group"]
    primary = grouped(data("primary_scores.tsv"), "context", "endpoint")
    for r in data("primary.tsv"):
        t = (r["context"], r["endpoint"])
        for k in ("q", "qv"):
            near(auc(primary[t], k), r[k + "_auroc"])
        near(auc(primary[t], "q"), auc(tasks[t], "Q"))
        near(auc(primary[t], "qv"), auc(tasks[t], "Q_V"))
    pv = sorted((float(r["p_permutation"]), float(r["p_holm"])) for r in data("primary.tsv"))
    adjusted = 0.
    for j, (raw, value) in enumerate(pv):
        adjusted = max(adjusted, min(1., (12 - j) * raw))
        near(adjusted, value)
    assert sum(q < .05 for p, q in pv) == 1
    choice = {}
    for r in data("model_choices.tsv"):
        k = (r["setting"], r["assay"], r["outer"])
        if r["rule"] == "original":
            assert k not in choice
            choice[k] = r["selected"]
            for z in blocks[k]:
                assert z["selected"] == choice[k]
                near(float(z["Q_V8"]), z["Q_" + choice[k]])
    assert len(choice) == 60 and Counter(choice.values())["DIC"] == 25
    by_rule = defaultdict(int)
    for r in data("model_choices.tsv"):
        k = (r["setting"], r["assay"], r["outer"])
        by_rule[r["rule"]] += int(r["selected"] != choice[k])
    assert by_rule == {"original": 0, "separate_stopping": 3, "separate_selection": 19}
    for r in read("tables/S6B.tsv"):
        if r["Screen"] != "All":
            t = (r["Screen"].replace("-",""), r["Assay"].replace("α","a"))
            for key, label in (("Q","QSAR"),("Q_V8","+ Pred."),("Q_M","+ Meas.")):
                near(auc(tasks[t],key),r[label],.000501)
    values = [macro(tasks, c) for c in ("Q", "Q_V", "Q_V8", "Q_M")]
    assert [round(v,3) for v in values] == [.720, .722, .716, .751]
    print("Fig. 2. QSAR, two candidates, eight candidates and measurements:", *map(lambda x: f"{x:.6f}",values))
    return blocks


def adaptation():
    training = list(data("training_summary.tsv"))
    assert sum(int(r["validation_fits"]) for r in training) == 147111
    assert sum(int(r["refits"]) for r in training) == 46860
    assert max(int(r["maximum_stop"]) for r in training) == 722
    steps = list(data("direct_training.tsv.gz"))
    assert Counter(r["status"] for r in steps) == {"patience":5760, "refit":1800}
    assert max(int(r["epochs"]) for r in steps if r["status"] == "patience") <= 40
    effects = list(read("figures/Fig3/d_profiles_and_assays.tsv"))
    assert len(effects) == 36 and all(float(v["delta_rho"])>0 for v in effects)
    assert sum(float(v["delta_auc"])>1e-12 for v in effects) == 12
    means = list(read("figures/Fig3/e_means.tsv"))
    assert len(means) == 9 and all(float(v["mean"]) <= 0 for v in means)
    tasks = grouped(data("direct_scores.tsv.gz"), "setting", "assay")
    assert len(tasks) == 12
    direct = [macro(tasks,col) for col in ("CG", "Head", "LabelLoRA", "QS", "QS_LabelLoRA")]
    assert [round(v,3) for v in direct[:3]] == [.528, .653, .662]
    near(direct[-1]-direct[-2],.0003, .00005)
    print("Fig. 3. CellGemma RNA, direct, direct with LoRA:", *(f"{v:.4f}" for v in direct[:3]))


def rank_pairs(blocks):
    pairs = defaultdict(list)
    for (c, e, _), block in blocks.items():
        rows = ordered(block, "QS")
        for i, j in zip(rows[::2], rows[1::2]):
            if i["y"] == j["y"]:
                continue
            a, b = (i,j) if i["y"]=="1" else (j,i)
            credit = []
            for key in ("QS","QS_V8","QS_M"):
                x = float(a[key]) - float(b[key])
                credit.append(1. if x>0 else 0.5 if x==0 else 0.)
            pairs[c,e].append(credit)
    n = sum(map(len,pairs.values()))
    def estimate(f):
        return mean(mean(f(z) for z in task) for task in pairs.values())
    rates = [round(100*estimate(lambda z:z[j]),1) for j in range(3)]
    assert (n,rates) == (1306,[52.4,52.7,64.1])
    assert sum(s[2] for task in pairs.values() for s in task) == 847
    summary = {r["arm"]: r for r in data("reversals.tsv") if r["context"]=="all" and r["rule"]=="adjacent"}
    for j, arm in enumerate(["eight","measured"],1):
        changed = estimate(lambda z: abs(z[j]-z[0]))
        corrected = estimate(lambda z: max(0.,z[j]-z[0]))/changed
        near(changed,summary[arm]["change"])
        near(corrected,summary[arm]["success"])
    print("Fig. 4.",n,"adjacent pairs, mean ranking accuracy (%):",*rates)


def pathways():
    common = [r for r in data("pathway_scores.tsv.gz") if r["panel"]=="common16"]
    assert len(common) == 5904 and len({r["parent_key"] for r in common}) == 677
    mcf = grouped((r for r in common if r["setting"]=="MCF7"),"assay")
    measured = mean(macro(mcf, "QS_"+k) for k in ("12","13","23"))
    delta = measured - macro(mcf,"QS_ExPO")
    target = {r["source"]:r for r in data("pathway_effects.tsv")
              if r["panel"]=="common16" and r["setting"]=="MCF7" and r["assay"]=="macro"}
    near(delta,target["ExPO"]["auroc_gap"])
    near(delta,.016,.0005)
    assert round(float(target["ExPO"]["rho"]),3)==.102 and round(float(target["M"]["rho"]),3)==.109
    observed = {r["source"]:r for r in read("figures/Fig5/e_f_independent.tsv")
                if r["setting"]=="MCF7" and r["dose"]=="100"}
    for source, row in observed.items():
        rotations = [r for r in read("figures/Fig5/e_f_rotations.tsv") if r["setting"]=="MCF7"
                     and r["dose"]=="100" and r["source"]==source]
        assert len(rotations)==3
        for col in ("across_pathways","within_pathway"):
            vals=[float(r[col]) for r in rotations if r[col]]
            if vals:
                near(mean(vals),row[col])
    print("Fig. 5. Common 16-pathway panel, MCF-7 measured minus ExPO AUROC:", f"{delta:.6f}")


def allocate(rows_by_fold,percent):
    # Exact integer arithmetic with largest-remainder quota allocation.
    n=sum(map(len, rows_by_fold.values()))
    total=(n*percent+99)//100
    quotas={k:len(v)*total//n for k,v in rows_by_fold.items()}
    order=sorted(rows_by_fold,key=lambda k:(-(len(rows_by_fold[k])*total%n), int(k)))
    for k in order[:total-sum(quotas.values())]:
        quotas[k]+=1
    return quotas


def screening():
    all_lists=list(data("lists.tsv.gz"))
    expected={(int(r["percent"]),r["arm"]):r for r in data("capacities.tsv.gz")
              if r["design"]=="all" and r["context"]=="all" and r["policy"]=="cutoff"}
    for design in ("paired","all"):
        tasks=grouped((r for r in all_lists if r["design"]==design),"context","endpoint")
        assert len(tasks)==12
        for percent in ([10] if design=="paired" else [2,5,10,15,20,25,30]):
            totals=Counter()
            unique=defaultdict(set)
            tests=0
            arms=("structure","eight","measured")+ (FAMILIES if percent==10 else ())
            for rows in tasks.values():
                by_fold={k[0]:b for k,b in grouped(rows,"outer_fold").items()}
                quotas=allocate(by_fold,percent)
                for fold,block in by_fold.items():
                    k=quotas[fold]
                    tests+=k
                    if percent==10:
                        assert all(int(r["slots"])==k for r in block)
                    start=ordered(block,"structure")
                    fixed=k//2
                    window=start[fixed:fixed+k]
                    for arm in arms:
                        take=start[:fixed]+ordered(window,arm)[:k-fixed]
                        assert len(take)==k
                        ids={r["parent_key"] for r in take}
                        if percent==10:
                            assert ids=={r["parent_key"] for r in block if r["take_"+arm]=="True"}
                        totals[arm]+=sum(int(r["y"]) for r in take)
                        unique[arm].update(r["parent_key"] for r in take if r["y"]=="1")
            if percent==10:
                assert tests==1114
                hits=[totals[a] for a in arms[:3]]
                assert hits==([651,654,702] if design=="paired" else [717,711,760])
                if design=="all":
                    assert [len(unique[a]) for a in arms[:3]]==[362,360,385]
                    print("Fig. 6.",tests,"tests. QSAR, selected predictions, measured profiles:",*hits)
            if design=="all":
                for arm in arms:
                    row=expected[percent,arm]
                    assert (tests,totals[arm])==(int(row["tests"]),int(row["hits"]))
                assert totals["measured"]>totals["eight"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    check_files()
    fold_data=discrimination()
    adaptation()
    rank_pairs(fold_data)
    pathways()
    screening()
    print("All checks passed.")
