"""Counts for selection and expanded chemical training, complementary to Table 1."""
from tables import read,A,make_table,data_table
def counts():
    a=data_table()[1][0]
    p=read(A/'panel/compounds.tsv')
    elig=read(A/'checks/tier_eligibility.tsv')
    assert [x['parent_key'] for x in p]==[x['parent_key'] for x in elig]
    rows=[]
    for lab in ['LDH','Ames','ARE','MMP','AhR','ERa']:
        groups=[[],[],[]]
        all_labels=[]
        for r,k in zip(p,elig):
            if r[lab] in ('','NA','nan'):continue
            j=0 if k['either']=='1' else 2 if k['screening']=='1' else 1
            groups[j].append(int(float(r[lab])))
            all_labels.append(int(float(r[lab])))
        assert sum(map(len,groups))==len(all_labels)
        assert sum(sum(g) for g in groups)==sum(all_labels)
        if lab=='LDH':assert sum(groups[2])==6
        rows.append([lab.replace('ERa','ERα')]+[f'{len(q):,} ({sum(q):,})' for q in groups+[all_labels]])
    b=make_table([22,32,44,41,35],['Assay','Profiled','Linked, no series','Outside both studies','All labels'],rows,'LRRRR','B   Disjoint source populations, labelled parents (active)',size=8.85)
    return ('Exposure concentrations and sources of structural training labels',[a,b],[
        'Profiled counts a parent once if either screen supplied a qualifying series. Linked parents without an eligible series failed at least one matching or quality criterion. Outside both studies denotes parents absent from both expression studies.',
        'The final column sums the three populations within each assay. Assays can share parents. When training used all labels, the structural fit excluded the entire test fold. Only six LDH actives were available outside both studies, so this population supported screening for five assays (Supplementary Fig. S15).',
        'GEO, Gene Expression Omnibus. LDH, lactate dehydrogenase. ARE, antioxidant response element. MMP, mitochondrial membrane potential. AhR, aryl hydrocarbon receptor. ERα, oestrogen receptor α.'])
