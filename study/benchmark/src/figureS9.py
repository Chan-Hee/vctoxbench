"""Direct task heads, matched head-only controls, and a direct fingerprint multilayer perceptron."""

from art import *
import subprocess


def main():
    dest = W / "source/FigS9"
    dest.mkdir(parents=True, exist_ok=True)
    p = table(stage + "/pooled.tsv")
    p = p[p.subset.eq("all")].set_index(["arm", "reference"])
    a = []
    b = []
    control = []
    for model in ["PR", "LDM", "DIC"]:
        for obj in ["Joint", "Label"]:
            u = obj + model
            method = u + "head"
            fields = dict(model=mods[model], loss=obj)
            for cell in cells:
                h = hs[cell]
                for e in eps:
                    t = perf(cell, e)
                    x = "Q+" + h + u
                    y = "Q+" + h + method
                    a.append(
                        dict(
                            **fields,
                            endpoint=e,
                            cell=cell,
                            refit=x,
                            trained=y,
                            q_auc=t.at["Q", "auc"],
                            refit_gain=t.at[x, "gain"],
                            trained_gain=t.at[y, "gain"],
                            n=t.at[x, "n"],
                            positives=t.at[x, "positive"],
                        )
                    )
            for k, ref in enumerate([u, "Head" + model, "DirectFP"]):
                for qs in ["Q", "QS"]:
                    z = qs + "+*"
                    t = p.loc[z + method, z + ref]
                    for c in cells:
                        for e in eps:
                            h = hs[c]
                            r = diff(c, e, qs + "+" + h + method, qs + "+" + h + ref)
                            control.append(dict(**fields, control=k, base=qs, **r.to_dict()))
                    values = [r["auc"] for r in control[-12:]]
                    assert abs(np.mean(values) - t["mean"]) < 1.0e-12
                    b.append(
                        dict(
                            **fields,
                            control=k,
                            base=qs,
                            arm=z + method,
                            reference=z + ref,
                            **t.to_dict(),
                        )
                    )
    for key, rows in [("a", a), ("b", b), ("b_assay", control)]:
        pd.DataFrame(rows).to_csv(dest / (key + ".tsv"), sep="\t", index=False)
    subprocess.run([os.environ.get("RR", "Rscript"), "--vanilla", "src/viz/figureS9.R"], check=True)


if __name__ == "__main__":
    main()
