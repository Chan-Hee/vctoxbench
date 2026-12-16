"""Apply inner validation choices to archived outer scores with linked resampling."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from estimate8 import auc_boot, FAMS
from numba import set_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"panels/ranking"))
from rerank import load, weights, matched, screen, ci

RULES = ["original","separate_stopping","separate_selection"]
LABELS = ["structure",*RULES,"measured"]
OUT = HERE/"source_data"


def main():
    assert not sys.flags.optimize
    set_num_threads(int(os.environ.get("THREADS","4")))
    choice = pd.read_table(OUT/"nested_choices.tsv")
    ids = ["context","endpoint","outer_fold"]
    chosen = choice.pivot(index=["setting","assay","outer"],columns="rule",values="selected")
    chosen.index.names = ids
    m = load().merge(chosen,on=ids,validate="many_to_one")
    assert len(m) == 11097 and len(chosen) == 60
    assert np.array_equal(m.selected, m.original)
    lookup = pd.Index(FAMS)
    for rule in RULES:
        sel = lookup.get_indexer(m[rule])
        assert sel.min() >= 0
        for base in ("Q","QS","QS_full"):
            mat = m[[base+"_"+k for k in FAMS]].to_numpy()
            m[base+"_"+rule] = mat[np.arange(len(m)),sel]
            if rule=="original":
                assert np.array_equal(m[base+"_"+rule],m[base+"_V8"])
    levels, wp = weights(m.split_group,20261218)
    _, ws = weights(m.split_group,20261221)
    rows = []
    cycles = []
    def record(c,e,z,counts,n,pairs,tests):
        for name,arr in z.items():
            for key,vals in arr.items():
                rows.append(dict(setting=c,assay=e,outcome=name,rule=key,
                    n=n,discordant_pairs=pairs if name=="adjacent_fraction" else None,
                    tests=tests if name=="hits_per_100" else None,
                    hits=counts[key] if name=="hits_per_100" else None,
                    **ci(vals,"estimate"),**ci(vals-arr["structure"],"gain"),
                    **ci(vals-arr["original"],"change"),
                    **ci(arr["measured"]-vals,"measured_minus_rule")))
    for (c,e),t in m.groupby(["context","endpoint"]):
        d = t.reset_index(drop=True)
        cols = levels.get_indexer(d.split_group)
        assert cols.min() >= 0
        w = np.ascontiguousarray(wp[:,cols])
        def scores(base):
            return dict(zip(LABELS,[base]+[base+"_"+r for r in RULES]+[base+"_M"]))
        aucs = {arm:auc_boot(d.y.to_numpy(int),d[name].to_numpy(),w)
                for arm,name in scores("Q").items()}
        # The same adjacent-pair rule as the paired design, without
        # evaluating the optional all-pair distance bins.
        adj,_ = matched(d,scores("QS"),"adjacent_only",w)
        pairs, hit = adj["adjacent"]
        # Fig. 6 uses all labels to calibrate the structural shortlist.
        # The combined scores require paired training observations.
        shortlist = dict(scores("QS_full"),structure="QS_all")
        test, audit = screen(d,shortlist,"all",np.ascontiguousarray(ws[:,cols]))
        tests = int(audit.take_structure.sum())
        counts = {k:int(audit.loc[audit["take_"+k],"y"].sum()) for k in LABELS}
        assert all(abs(100*counts[k]/tests-test[k][0])<1.e-12 for k in LABELS)
        z = dict(auroc=aucs,adjacent_fraction=hit,hits_per_100=test)
        record(c,e,z,counts,len(d),pairs,tests)
        cycles.append((z, counts, len(d), pairs, tests))
    macro = {metric:{k:np.mean([r[0][metric][k] for r in cycles],axis=0)
                      for k in LABELS} for metric in cycles[0][0]}
    totals = {k:sum(x[1][k] for x in cycles) for k in LABELS}
    ns = [sum(x[idx] for x in cycles) for idx in (2,3,4)]
    assert ns == [11097,1306,1114] and len(cycles) == 12
    assert [totals[k] for k in ("structure","original","measured")] == [717,711,760]
    record("all","mean",macro,totals,*ns)
    result = pd.DataFrame(rows)
    assert len(result)==195
    reduced = result[result.setting=="all"]
    print(reduced[["outcome","rule","estimate","gain","gain_lo","gain_hi","change","hits"]].round(5).to_string(index=False))
    result.to_csv(OUT/"nested_effects.tsv",sep="\t",index=False)


if __name__=="__main__":
    main()
