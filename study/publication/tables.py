"""Editable tables built from the parent index and checked against the split manifest."""

from pathlib import Path
import csv, os, itertools

W = Path(os.environ.get("AOT_BASE",Path(__file__).resolve().parents[2]/"work/benchmark")).resolve()
A = Path(os.environ.get("MS", W / "study")) / "analysis"


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def make_table(widths, headers, rows, align="", subtitle="", size=9):
    assert len(widths) == len(headers) and all(len(r) == len(headers) for r in rows)
    assert abs(sum(widths) - 174) < 0.001
    return dict(
        widths=widths,
        headers=headers,
        rows=rows,
        align=align or "L" * len(headers),
        subtitle=subtitle,
        size=size,
    )


def data_table():
    from statistics import median
    panel=read(A/'panel/compounds.tsv')
    coverage=read(A/'checks/tier_eligibility.tsv')
    assert [q['parent_key'] for q in panel]==[q['parent_key'] for q in coverage]
    assert sum(int(z['complete'])*int(k['both']) for z,k in zip(panel,coverage))==115
    def display(x):
        return ('%.3f'%x).rstrip('0').rstrip('.')
    exposure=[]
    for c,name,acc,t in [('HepaRG','HepaRG','GSE284321','24 h'),('MCF7','MCF-7','GSE272548','6 h')]:
        series=read(A.parent/'cache_inputs'/f'matched_{c}.tsv')
        row=[name,acc,t]
        for level in ['4','6','8']:
            q=[float(z['dose_uM']) for z in series if z['dose_level']==level]
            row.append(display(median(q))+' ('+display(min(q))+'–'+display(max(q))+')')
        assert {x['parent_key'] for x in series}=={x['parent_key'] for x in coverage if x[c]=='1'}
        row.append(f"{len(set(x['parent_key'] for x in series)):,}")
        exposure.append(row)
    ta=make_table([19,24,12,35,34,30,20],
        ['Cells','GEO series','Time','Level 4','Level 6','Level 8','Parents'],exposure,'LLCRRRR',
        'A   Selected concentrations by stock, median (range) in µM',size=8.65)
    labels=[('LDH','LDH release, 48 h'),('Ames','Ames mutagenicity'),('ARE','ARE activation'),('MMP','MMP loss'),('AhR','AhR activation'),('ERa','ERα activation')]
    def outcome(a):
        return str(format(len(a),','))+' ('+str(format(sum(a),','))+')'
    rows=[]
    for col,name in labels:
        row=[name]
        for k in ['HepaRG','MCF7','both','screening','all']:
            take=[int(float(p[col])) for p,u in zip(panel,coverage) if (k=='all' or u[k]=='1') and p[col] not in ('','NA','nan')]
            assert set(take)=={0,1}
            row.append(outcome(take))
        rows.append(row)
    tb=make_table([36,26,26,23,31,32],['Assay','HepaRG','MCF-7','Both','Outside^{a}','All labels^{b}'],
        rows,'LRRRRR','B   Labelled parents, total (active)',size=8.7)
    return ('Exposure series and assay coverage',[ta,tb],[
        'Both denotes the intersection of the two eligible sets. The same assay call applies to a parent in either setting. Rows and columns overlap.',
        '^{a} Outside includes parents with labels and no link to either expression study. The five screening comparisons excluded LDH because only six positives were available.',
        '^{b} All labels includes mapped parents without a qualifying profile. Test-fold labels were withheld from model fitting throughout.',
        'LDH, lactate dehydrogenase release in HepaRG cells. ARE, antioxidant response element. MMP, mitochondrial membrane potential. AhR, aryl hydrocarbon receptor. ERα, full-length oestrogen receptor α. For the sources of the assay calls [@Hansen,Huang,Franzosa], see Supplementary Note 1.'])


def model_table():
    """Link the experimental role of each family to the exact source release."""
    by_name={r['family']:r for r in read(W/'provenance/models.tsv')}
    specs=[
        ('PRnet','Qi','Dose-scaled feature fingerprint and basal RNA','Frozen, primary candidate'),
        ('Perturbed-GE-LDM','Kim','MoLFormer, basal RNA, dose and time','Frozen, primary candidate'),
        ('DeepICER','DeepICER','Chemical graph, basal RNA, dose and time','Frozen, eight-family comparison'),
        ('chemCPA','Hetzel','Fingerprint, basal RNA, setting and dose','ComPert trained on RNA'),
        ('ExPO','Spadaro','ChemBERTa, basal RNA, setting and exposure','Operator trained on RNA'),
        ('LPM','LPM','Fingerprint, cell and dataset embeddings, dose and time','Two input scalings'),
        ('CellGemma','CellGemma','E4B features of the chemical, vehicle genes, cell and dose','Decoder with or without low-rank adaptation'),
        ('DeepCE','DeepCE','Chemical graph, gene features, setting and dose level','Protein interactions or scLong embeddings'),
        ('WAVE','Lv','Morgan fingerprint and basal RNA','Fixed exposure, 1,000 parents'),
        ('PerturbNet','Yu','Chemical string and basal RNA','Fixed exposure, 1,000 parents'),
        ('MultiDCP','MultiDCP','Graph, cell vector and categorical concentration','Fixed exposure, 1,000 parents'),
        ('TranSiGen','Tong','KPGT embedding and basal RNA','Fixed exposure, 198 parents'),
        ('XPert','XPert','Uni-Mol, knowledge graph and exposure indices','Eligible series, 189 HepaRG and 261 MCF-7 parents'),
    ]
    assert [r[0] for r in specs]==list(by_name)
    rows=[]
    for name, key, features, scope in specs:
        revision=by_name[name]['revision']
        assert len(revision)==40
        rows.append([name+' [@'+key+']',revision[:8],features,scope])
    t=make_table([45,21,57,51],['Family and reference','Version','Selected inputs','Evaluation'],rows,size=8.75)
    return ('Inputs and scope of the 13 virtual cell model families',[t],[
        'Version gives the first eight characters of the source or checkpoint revision. Online Resource 2 provides the full identifiers, articles and repository links. Supplementary Notes 4–6 describe the inputs, training and adaptations.',
        'The first eight families covered the same parents and three concentrations. Residual correction and output-layer refitting of the three frozen predictors, together with the variants in rows 4–8, gave 17 configurations (Supplementary Note 12). The primary comparison selected between the first two frozen predictors.',
        'Fixed exposure denotes 10 µM for 24 h in HepaRG cells. The two XPert sets included 311 distinct parents. Comparators used the same eligible parents within each analysis.',
        'Supplementary Note 3 describes the 13 structural configurations in five families, the single selected QSAR and the ensemble. These classifiers used assay labels as training targets.'])


def main_tables():
    from main_comparisons import build
    return build()


if __name__ == "__main__":
    tabs = main_tables()
    for number, (title, blocks, notes) in tabs.items():
        print(number, title, len(blocks))
        if number == "1":
            for t in blocks:
                print(*t["rows"], sep="\n")
