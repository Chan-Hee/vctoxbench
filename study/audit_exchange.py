"""Independent pair-count check of the chemical reassignment analysis.

Recover contrasts by literal pair comparisons. No estimation code is imported.
All original observations and the two 5,000-draw matched distributions at the
displayed concentration are checked. Rebuild the full grid with estimates.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

R = Path(__file__).resolve().parent/"panels"
B = R/"biology"
S = ["M2","PR","LDM","DIC","CPA","ExPO","LPM","DCE","CG"]


def read(path):
    return pd.read_table(path,float_precision="round_trip",keep_default_na=False,na_values=[""])


def compare(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-12,equal_nan=True)


def raw_pairs(s,x):
    # For every chemical, count signed wins against all others in its
    # own fold. Active-active comparisons cancel exactly in the sum.
    wins = np.zeros(x.shape,np.int16)
    for _,group in s.groupby("outer"):
        ii = group.index.to_numpy()
        a = x[ii]
        for lo in range(0,len(a),16):
            batch = a[lo:lo+16,None]
            wins[ii[lo:lo+16]] = (batch>a).sum(1) - (batch<a).sum(1)
    return wins


def contrasts(win,use):
    patterns = (use.astype(float) @ win.reshape(len(win),-1)).reshape(len(use),14,62)
    ranked = rankdata(patterns,axis=-1)
    # The average of the ranks of 62 pathways is 31.5.
    ranked -= 31.5
    ref = ranked[0,:3]
    results = []
    for k in range(9):
        across = []
        for j in range(3):
            scores = ranked[:,3+j if k==0 else 5+k]
            scale = np.linalg.norm(scores,axis=1)*np.linalg.norm(ref[j])
            values = np.full(len(use),np.nan)
            np.divide(scores@ref[j],scale,where=scale>0,out=values)
            across.append(values)
        results.append(np.mean(across,axis=0))
    return np.stack(results,axis=1)


def exchange(s):
    y = s.ARE.to_numpy(int)
    shifted = np.tile(y,(5001,1))
    rng = np.random.default_rng(753551)
    for _,g in s.groupby("outer"):
        idx = g.sort_values(["risk","idx"]).index.to_numpy()
        size = np.repeat(len(idx)//10,10)
        size[:len(idx)%10]+=1
        for ids in np.split(idx,np.cumsum(size)[:-1]):
            shifted[1:,ids] = rng.permuted(shifted[1:,ids],axis=1)
    other = shifted.copy()
    rng = np.random.default_rng(920517)
    for _,g in s.groupby(["outer","ARE"]):
        loc = g.index.to_numpy()
        other[1:,loc] = rng.permuted(shifted[1:,loc],axis=1)
        compare(shifted[:,loc].sum(1),other[:,loc].sum(1))
    return shifted,other


def test():
    panel = read(R/"ranking/input/outer.tsv.gz")
    info = read(B/"results/profile_exchange.tsv")
    check = read(B/"results/stress_independent.tsv")
    draws = read(B/"results/exchange_draws.tsv.gz")
    assert len(info)==324 and len(check)==54 and len(draws)==90000
    d = panel[panel.assay.isin(["ARE","MMP"])].copy()
    n = d.groupby("idx").size()
    d = d[d.idx.isin(n[n==4].index)]
    assert d.idx.nunique()==582
    assert d.groupby(["idx","assay"]).y.nunique().eq(1).all()
    use = d.groupby("idx").y.nunique()
    d = d[d.idx.isin(use[use==1].index)]
    assert d.idx.nunique()==499
    for c in ["MCF7","HepaRG"]:
        with np.load(B/"input"/(c+".npz")) as scores,np.load(B/"input"/(c+"_cultures.npz")) as cultures:
            screen = d[(d.setting==c)&d.idx.isin(cultures["index"])]
            sub = screen.groupby("idx").agg(outer=("outer","first"),ARE=("y","first"),
                                             risk=("QS","mean")).reset_index()
            assert np.array_equal(np.sort(sub.idx),sub.idx)
            def take(a,k):
                ids = dict(zip(a["index"],range(len(a["index"]))))
                return a[k][[ids[j] for j in sub.idx]]
            matrix = np.stack([take(cultures,x) for x in ["Ref_1","Ref_2","Ref_3","X_23","X_13","X_12"]]+
                              [take(scores,"D_"+m) for m in S[1:]],axis=1)
        a,b = exchange(sub)
        for pos,dose in enumerate([1,10,100]):
            w = raw_pairs(sub,matrix[:,:,pos])
            val = contrasts(w,a[:1])[0]
            k = check[(check.setting==c)&(check.dose==dose)].set_index("source").loc[S]
            compare(val,k.across_pathways)
            zz = info[(info.setting==c)&(info.dose==dose)]
            for _,g in zz.groupby(["score","bins"]):
                compare(val,g.set_index("source").loc[S,"observed"])
        v = draws[draws.setting==c]
        summary = zz[(zz.score=="paired")&(zz.bins==10)].set_index("source").loc[S]
        for name,lab in [("exchange",a),("random",b)]:
            expected = contrasts(w,lab)[1:]
            actual = v.pivot(index="draw",columns="source",values=name).loc[:,S].to_numpy()
            compare(expected,actual)
            compare((lab[1:,sub.ARE==1]==0).sum(1), v[v.source=="DIC"].sort_values("draw").swaps)
            compare(np.quantile(actual,[.025,.5,.975],axis=0).T,
                    summary[[name+t for t in ("_p025","_median","_p975")]])
        assert ((sub.ARE==1).sum(),len(sub))==((54,446) if c=="MCF7" else (58,471))
    print("Verified 54 observed pathway comparisons in six designs and 180,000 exchange statistics.")


if __name__=="__main__":
    assert __debug__
    test()
