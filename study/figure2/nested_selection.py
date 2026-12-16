"""Re-select one of eight profiles under three ways of fitting the inner combiner.

No outer outcomes or outer classifier scores are inputs to this script. For
validation on block j, k indexes the calibration block. Changes affect only
the structural calibration scores obtained within the three blocks other
than j. The validation predictions and the RNA score matrices stay fixed.
"""
from pathlib import Path
from itertools import combinations
from multiprocessing import get_context
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VC_BENCHMARK", HERE.parent/"benchmark")).resolve()
DATA = HERE/"nested"
OUT = HERE/"source_data"
for variable in ("PR", "DD", "MS", "W"):
    os.environ.pop(variable, None)
sys.path.insert(0, str(ROOT/"src"))
from readout import Split, logit, cfg, key, local_index, qnames, tasklist

RNA = ["PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "DCE", "CG"]
STRUCTURE = qnames + ["DMP"]
RULES = ("original", "separate_stopping", "separate_selection")
KEYS = ["setting", "assay", "outer"]


def read_scores(root, stem):
    with np.load(root/"qfit"/(stem+".npz")) as data:
        return {k:data[k] for k in data.files}


def check_stopping(split):
    opt = cfg["fit"]
    history = json.loads((DATA/"qfit"/(split.key+"_graph.json")).read_text())
    assert len(history) == 6
    for pair in combinations(split.blocks, 2):
        train, omit = split.parts(pair)
        logs = history[key(pair)]
        assert len(logs) == 9
        for seed in opt["seeds"]:
            trials = [x for x in logs if x["seed"] == seed]
            assert len(trials) == 3
            assert {t["validation_fold"] for t in trials[:2]} == set(split.blocks)-set(pair)
            best = []
            for trial in trials[:2]:
                n = len(split.blocks[trial["validation_fold"]])
                assert trial["train_n"] == len(train)-n and trial["val_n"] == n
                assert trial["reason"] == "patience"
                assert trial["epochs_run"] == len(trial["history"])
                anchor = np.inf
                stale = 0
                loss = []
                for e, train_loss, value, norm in trial["history"]:
                    assert stale < opt["patience"] and e == len(loss)+1
                    assert np.isfinite([train_loss, value, norm]).all()
                    if value < anchor - opt["min_delta"]:
                        anchor, stale = value, 0
                    else:
                        stale += 1
                    loss.append(value)
                assert stale == opt["patience"] and min(loss) == trial["best_loss"]
                assert abs(trial["restored_loss"]-min(loss)) <= 1.e-6
                assert trial["selected_epoch"] == int(np.argmin(loss))+1
                best.append(trial["selected_epoch"])
            final = trials[-1]
            assert final["val_n"] == 0 and final["train_n"] == len(train)
            assert final["reason"] == "refit"
            assert all(h[2] is None for h in final["history"])
            assert len(final["history"]) == final["epochs_run"] == int(np.ceil(np.median(best)))


def select(job):
    s = Split(*job)
    check_stopping(s)
    assert np.all(s.y[s.test] == -1)
    common = dict(zip(KEYS, job))
    cl, gr = (read_scores(ROOT,s.key+"_"+m) for m in ("classic","graph"))
    extra, refit = (read_scores(DATA,s.key+"_"+m) for m in ("classic","graph"))
    assert list(extra["columns"]) == list(cl["columns"]) == qnames
    assert all(str(d["key"]) == s.key for d in (cl,gr,extra,refit))
    with np.load(DATA/"rna"/(s.key+".npz")) as raw:
        assert str(raw["key"]) == s.key and list(raw["columns"]) == RNA
        rna = dict(raw)

    def rank(omitted, classical, graph):
        # Configuration scores are averages of block AUROCs. A stopping
        # fold may be used for ranking only inside this training partition.
        by_block = []
        for b, ix in s.blocks.items():
            if b in omitted:
                continue
            nm = key((*omitted,b))
            lr = classical[nm][local_index(classical[nm+"_ix"],ix)]
            dg = graph[key(omitted)+"v"+str(b)].mean(0)
            by_block.append([auc(s.y[ix], z) for z in np.column_stack([lr,dg]).T])
        return int(np.mean(by_block,axis=0).argmax())

    # Cache the six alternative rankings from the two retained blocks.
    alternatives = {key(pair):rank(pair,extra,refit) for pair in combinations(s.blocks,2)}
    records, assignments = [], []
    for j, va in s.blocks.items():
        tr, valid = s.parts([j])
        tag = key([j])
        assert np.array_equal(va, valid) and np.array_equal(va, rna[tag+"_va"])
        assert np.array_equal(tr, rna[tag+"_tr"])
        assert np.array_equal(va, cl[tag+"_ix"]) and np.array_equal(va, gr[tag+"_ix"])
        vfit, vval = rna[tag+"_fit"], rna[tag+"_score"]
        assert np.max(rna[tag+"_check"]) < 1.e-7
        fixed = rank((j,), cl, gr)
        qval = np.column_stack([cl[tag],gr[tag].mean(0)])[:,fixed]
        qfit = np.full((len(RULES),len(tr)), np.nan)
        for k, block in s.blocks.items():
            if k == j:
                continue
            pos = (s.fold[tr] == k)
            assert np.array_equal(tr[pos], block)
            pair = key([j,k])
            assert np.array_equal(cl[pair+"_ix"],refit[pair+"_ix"])
            ix = local_index(cl[pair+"_ix"], block)
            base = cl[pair][ix]
            fixed_graph = gr[tag+"v"+str(k)].mean(0)
            fresh_graph = refit[pair].mean(0)[ix]
            strict = np.column_stack([base,fresh_graph])
            nested = alternatives[pair]
            qfit[0,pos] = np.column_stack([base,fixed_graph])[:,fixed]
            qfit[1,pos] = strict[:,fixed]
            qfit[2,pos] = strict[:,nested]
            assignments.append(dict(**common, inner=j, calibration=k, n=len(block),
                                    fixed=STRUCTURE[fixed], reselected=STRUCTURE[nested]))
        assert np.isfinite(qfit).all()
        if fixed < len(qnames):
            assert np.array_equal(qfit[0], qfit[1])
        for rule, z in zip(RULES, qfit):
            q = auc(s.y[va],logit(z[:,None],s.y[tr],qval[:,None]))
            for v, w, m in zip(vfit.T,vval.T,RNA):
                p = logit(np.column_stack([z,v]),s.y[tr],np.column_stack([qval,w]))
                joint = auc(s.y[va],p)
                records.append(dict(**common, rule=rule, inner=j, method=m, qsar=STRUCTURE[fixed],
                                    n_fit=len(tr),n_valid=len(va),active=int(s.y[va].sum()),
                                    q_auc=q,combined_auc=joint,gain=joint-q))
    return records, assignments


def main():
    assert not sys.flags.optimize
    with get_context("fork").Pool(min(6,int(os.environ.get("THREADS","4")))) as pool:
        res = pool.map(select,tasklist(["HepaRG","MCF7"]),chunksize=1)
    val = pd.DataFrame([t for rows,_ in res for t in rows])
    scores = pd.DataFrame([t for _,rows in res for t in rows])
    assert len(val) == 5760 and len(scores) == 720
    ids = KEYS+["inner","method"]
    original = pd.read_table(OUT/"validation.tsv").drop(columns="readout_check")
    base = val[val.rule==RULES[0]].drop(columns="rule")
    assert len(base[base.qsar=="DMP"]) == 17*8
    pd.testing.assert_frame_equal(original.set_index(ids).sort_index(),
        base.set_index(ids).sort_index(),atol=1.e-12,rtol=0)
    gain = val.groupby(KEYS+["rule","method"]).gain.mean().unstack()[RNA]
    chosen = gain.round(12).idxmax(axis=1)
    decisions = gain.copy()
    decisions.insert(0,"ties",gain.round(12).eq(gain.round(12).max(1),axis=0).sum(1))
    decisions.insert(0,"selected",chosen)
    decisions = decisions.reset_index()
    old = pd.read_table(OUT/"selections.tsv").set_index(KEYS).sort_index()
    check = decisions[decisions.rule==RULES[0]].set_index(KEYS).sort_index()
    assert old.selected.equals(check.selected) and np.array_equal(old.ties,check.ties)
    np.testing.assert_allclose(old[RNA],check[RNA],atol=1.e-12,rtol=0)
    assert len(decisions) == 180 and len(old) == 60
    for rule, frame in decisions.groupby("rule"):
        left = frame.set_index(KEYS).selected.sort_index()
        print(rule,"changes",int((left!=old.selected).sum()),"ties",int((frame.ties>1).sum()))
    val.to_csv(OUT/"nested_validation.tsv",sep="\t",index=False)
    scores.to_csv(OUT/"nested_configurations.tsv",sep="\t",index=False)
    decisions.to_csv(OUT/"nested_choices.tsv",sep="\t",index=False)
    print("Checked 2,160 stopping records, 1,080 refits and 1,920 original validation gains.")


if __name__ == "__main__":
    main()
