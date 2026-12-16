"""Calibration on held-out predictions, with paired metrics on the very same compounds."""

from art import *
import subprocess


def main():
    target = W / "source/FigS7"
    target.mkdir(parents=True, exist_ok=True)
    data = table(stage + "/secondary.tsv")
    q = table(stage + "/quintiles.tsv")
    c0 = table(stage + "/calibration.tsv")
    rows = []
    curves = []
    for cell in cells:
        for m in ["Q", "V", "M"]:
            model = "Q" if m == "Q" else "Q+" + hs[cell] + m
            for e in eps:

                def take(t):
                    return t[(t.cohort == cell) & (t.arm == model) & (t.endpoint == e)].assign(
                        method=m
                    )

                t = take(data).copy()
                c = take(c0).copy()
                a = take(q).copy()
                assert len(a) == 5 and len(c) == len(t) == 1
                assert c.n.item() == a["count"].sum() == t.n.item()
                assert c.positive.item() == a.cases.sum() == t.positive.item()
                assert abs(t.brier.item() - c.brier.item()) < 1.0e-13
                assert t.valid_bootstraps.item() >= 1900
                rows.append(
                    t.merge(
                        c,
                        how="left",
                        on=["cohort", "endpoint", "method", "arm", "n", "positive"],
                        suffixes=("", "_check"),
                    ).drop(columns="brier_check")
                )
                curves.append(a)
    for name, x in [("a", curves), ("bc", rows)]:
        pd.concat(x, ignore_index=True).to_csv(target / f"{name}.tsv", sep="\t", index=False)
    subprocess.run([os.environ.get("RR", "Rscript"), "--vanilla", "src/viz/figureS7.R"], check=True)


if __name__ == "__main__":
    main()
