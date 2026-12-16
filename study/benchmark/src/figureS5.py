"""Profile recovery and transfer to an independently profiled set. Same public labels as the screening source."""

from art import *
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
from scipy.stats import rankdata
import subprocess


def data():
    s = W / "source/FigS5"
    s.mkdir(exist_ok=True, parents=True)
    external = table("external.tsv")
    codes = ["all", "unique_parent", "unique_scaffold", "strict_two", "strict_three"]
    flags = pd.read_table(W / "profiles/external/flags.tsv")
    flags["all"] = 1
    cohorts = []
    last = set(flags.parent_key)
    for k, c in enumerate(codes):
        subset = set(flags.loc[flags[c].astype(bool), "parent_key"])
        assert subset <= last
        assert external.loc[external.cohort.eq(c), "n"].eq(len(subset)).all()
        cohorts.append(
            dict(key="ABCDE"[k], cohort=c, n=len(subset), removed=len(last) - len(subset))
        )
        last = subset
    a = pd.DataFrame(cohorts)
    b = external[external.level.eq("integrated")].merge(
        a[["key", "cohort"]], on="cohort", validate="m:1"
    )
    c = table("transfer.tsv")
    c = c[(c.group == "new_scaffold") & c.arm.isin(["Q", "Q+HV", "Q+HDIC", "Q+HM"])]
    arcs = []
    seen = set()
    for e in ["ARE", "MMP"]:
        z = pd.read_table(W / f"validation/transfer/{e}.tsv", index_col=0)
        seen.update(z.index.tolist())
        y = z.y.values
        k = int(sum(y))
        m = len(y) - k
        assert z.index.is_unique and len(z) == 59
        for i, row in c[c.endpoint.eq(e)].iterrows():
            p = z[row.arm].values
            assert np.isfinite(p).all()
            fx, ty, _ = roc_curve(y, p, drop_intermediate=False)
            mwu = (rankdata(p)[y == 1].sum() - k * (k + 1) / 2) / (k * m)
            trap = np.sum(np.diff(fx) * (ty[1:] + ty[:-1]) / 2)
            a0 = roc_auc_score(y, p)
            assert max(abs(v - row.auc) for v in [mwu, trap, a0]) < 1.0e-12
            assert abs(average_precision_score(y, p) - row.ap) < 1.0e-12
            arcs.extend(
                dict(endpoint=e, arm=row.arm, order=j, false_positive=x, true_positive=t)
                for j, (x, t) in enumerate(zip(fx, ty))
            )
    print("distinct assay-eligible compounds", len(seen))
    for name, df in [
        ("a", a),
        ("b", b),
        ("c", c),
        ("c_curve", pd.DataFrame(arcs)),
        ("c_eligibility", table("transfer_support.tsv")),
    ]:
        df.to_csv(s / (name + ".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    data()
    subprocess.run([os.environ.get("RR", "Rscript"), "--vanilla", "src/viz/figureS5.R"], check=True)
