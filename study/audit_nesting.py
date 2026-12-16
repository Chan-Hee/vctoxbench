"""Check inner choices and downstream decisions directly from the score archives.

This implementation does not import the benchmark, selection or ranking modules.
The classifier replay with full stopping histories and 5,000 linked draws is
available separately through estimates.py --only nesting.
"""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
F = ROOT/"figure2"
SOURCE = F/"source_data"
ID = ["setting","assay","outer"]
RULES = ["original","separate_stopping","separate_selection"]
ARMS = ["structure",*RULES,"measured"]
RNA = ["PR","LDM","DIC","CPA","ExPO","LPM","DCE","CG"]


def read(path):
    return pd.read_table(path,keep_default_na=False,na_values=[""],float_precision="round_trip")


def rank_quality(y,score):
    size = y.sum()
    u = rankdata(score,axis=0)[y].sum(axis=0) - size*(size+1)/2
    return u / (size*(len(y)-size))


def verify_configurations():
    panel = read(ROOT/"benchmark/study/analysis/panel/compounds.tsv")
    eligible = read(ROOT/"benchmark/study/analysis/checks/tier_eligibility.tsv")
    assert np.array_equal(eligible.parent_key,panel.parent_key)
    assert eligible[["HepaRG","MCF7"]].sum().tolist()==[1159,1621]
    entry = read(SOURCE/"nested_configurations.tsv")
    assert len(entry)==720
    for (cell,assay,i),table in entry.groupby(ID):
        name = f"{cell}_{assay}_{i}"
        x = panel[eligible[cell].eq(1)&panel[assay].notna()]
        block = x["inner_"+str(i)]
        assert x.groupby("split_group")[block.name].nunique().max()==1
        for h,scope in [(1,ROOT/"benchmark"),(2,F/"nested")]:
            file = scope/"qfit"/name
            trial = {}
            with np.load(str(file)+"_classic.npz") as cl, np.load(str(file)+"_graph.npz") as gr:
                labels = list(cl["columns"])+["DMP"]
                for missing in combinations(range(1,5),h):
                    code = "x"+"".join(map(str,missing))
                    measures = []
                    assert set(gr[code+"_ix"])==set(x.index[block.isin(missing)])
                    for val in set(range(1,5))-set(missing):
                        name3 = "x"+"".join(map(str,sorted(missing+(val,))))
                        idx = x.index[block.eq(val)]
                        y = x.loc[idx,assay].to_numpy(bool)
                        conventional = pd.DataFrame(cl[name3],index=cl[name3+"_ix"]).loc[idx].to_numpy()
                        graph = gr[code+"v"+str(val)].mean(0)
                        measures.append(rank_quality(y,np.column_stack([conventional,graph])))
                    trial[missing] = labels[np.argmax(np.sum(measures,axis=0))]
            for z in table.itertuples():
                if h==1:
                    assert z.fixed == trial[(z.inner,)]
                else:
                    assert z.reselected == trial[tuple(sorted([z.inner,z.calibration]))]
    print("Verified structural configurations on 720 calibration blocks.")


def verify_selection():
    choices = read(SOURCE/"nested_choices.tsv").set_index(ID+["rule"])
    val = read(SOURCE/"nested_validation.tsv")
    assert len(val)==3*60*4*8 and len(choices)==180
    assert not val.duplicated(ID+["rule","inner","method"]).any()
    for group, data in val.groupby(ID+["rule"]):
        g = data.set_index(["method","inner"])
        avg = [sum(g.at[(m,k),"combined_auc"]-g.at[(m,k),"q_auc"]
                   for k in range(1,5))/4 for m in RNA]
        chosen = [round(u,12) for u in avg]
        record = choices.loc[group]
        assert record.selected == RNA[chosen.index(max(chosen))]
        assert record.ties == chosen.count(max(chosen))
        np.testing.assert_allclose(record[RNA].to_numpy(float),avg,rtol=0,atol=1.e-12)
    print("Verified 180 selections from the 5,760 paired AUROC comparisons.")
    return choices.selected.unstack().reset_index()


def decisions(choices):
    data = read(SOURCE/"outer.tsv.gz")
    aux = read(ROOT/"panels/ranking/input/structural_reference.tsv.gz").rename(
        columns={"context":"setting","endpoint":"assay","outer_fold":"outer"})
    df = data.merge(aux[ID+["parent_key","QS_all"]],on=ID+["parent_key"],validate="one_to_one")
    df = df.merge(choices,on=ID,validate="many_to_one")
    assert len(df)==11097 and df.selected.equals(df.original)
    result = read(SOURCE/"nested_effects.tsv").set_index(["setting","assay","outcome","rule"])
    checks = []
    for (c,e),group in df.groupby(ID[:2]):
        size = len(group)
        total = (size+9)//10
        raw = group.groupby("outer").size()
        budget = (raw*total)//size
        extra = sorted(budget.index,key=lambda i:(-int((raw[i]*total)%size),int(i)))
        for i in extra[:total-int(budget.sum())]:
            budget[i]+=1
        hits = dict.fromkeys(ARMS,0)
        correct = dict.fromkeys(ARMS,0.)
        obs = {k:[] for k in ARMS}
        y = []
        pairs = 0
        for i,fold in group.groupby("outer"):
            rows = fold.to_dict(orient="records")
            for row in rows:
                row["tie_key"] = sha256(row["parent_key"].encode()).hexdigest()
            def order(lst,var):
                return sorted(lst,key=lambda r:(-r[var],r["tie_key"]))
            near = order(rows,"QS")
            adjacent = [(u,v) if u["y"] else (v,u) for u,v in zip(near[::2],near[1::2])
                        if u["y"]!=v["y"]]
            pairs += len(adjacent)
            base = order(rows,"QS_all")
            n = int(budget[i])
            h = n//2
            y.extend([r["y"] for r in rows])
            for arm in ARMS:
                if arm=="structure":
                    q,paired,all_labels = "Q","QS","QS_all"
                else:
                    tag = "M" if arm=="measured" else rows[0][arm]
                    q,paired,all_labels = "Q_"+tag,"QS_"+tag,"QS_full_"+tag
                obs[arm].extend(r[q] for r in rows)
                for u,v in adjacent:
                    correct[arm] += (u[paired]>v[paired])+0.5*(u[paired]==v[paired])
                tested = base[:h] + order(base[h:h+n],all_labels)[:n-h]
                assert len(tested)==n and len({r["parent_key"] for r in tested})==n
                hits[arm] += sum(r["y"] for r in tested)
        for arm in ARMS:
            for metric,value in [("auroc",roc_auc_score(y,obs[arm])),
                    ("adjacent_fraction",correct[arm]/pairs),("hits_per_100",100*hits[arm]/total)]:
                record = result.loc[(c,e,metric,arm)]
                assert record.n==size and abs(record.estimate-value)<1.e-12
                if metric=="hits_per_100":
                    assert hits[arm]==record.hits and total==record.tests
                if metric=="adjacent_fraction":
                    assert pairs==record.discordant_pairs
                checks.append((metric,arm,value))
    for (metric,arm),g in pd.DataFrame(checks).groupby([0,1]):
        row = result.loc[("all","mean",metric,arm)]
        assert len(g)==12 and abs(g[2].mean()-row.estimate)<1.e-12
    print("Rebuilt AUROC, adjacent pair ordering and the 10% lists for five arms and 12 tasks.")


if __name__=="__main__":
    assert __debug__
    verify_configurations()
    decisions(verify_selection())
