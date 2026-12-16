"""Two editable tables, with eligibility reconstructed from the label and split manifests."""
from tables import read,make_table,A,W
from pathlib import Path
from collections import Counter

def table_one():
    definitions=[
        ('LDH','Cell injury','LDH release at 48 h'),
        ('Ames','Mutagenicity','Ames test'),
        ('ARE','Oxidative stress','ARE activation'),
        ('MMP','Mitochondrial dysfunction','MMP loss'),
        ('AhR','AhR signalling','AhR activation'),
        ('ERa','Oestrogen signalling','ERα activation')]
    p=read(A/'panel/compounds.tsv')
    eligible=read(A/'checks/tier_eligibility.tsv')
    assert len(p)==len(eligible) and all(x['parent_key']==k['parent_key'] for x,k in zip(p,eligible))
    index={x['parent_key']:x for x in p}
    assert len(index)==len(p)
    parent_sets={k:{d['parent_key'] for d in eligible if d[k]=='1'} for k in ('HepaRG','MCF7','both','either')}
    h,m,j,u=parent_sets.values()
    assert j==h&m and u==h|m
    assert list(map(len,[h,m,j,u]))==[1159,1621,816,1964]
    panel=read(Path(__file__).resolve().parents[1]/'panels/source_data/Fig2/original_primary.tsv')
    by_id={(q['context'],q['endpoint']):q for q in panel}
    any_label=set()
    all_label=u.copy()
    rows=[]
    records=0
    for assay,endpoint,measure in definitions:
        known={id for id in u if index[id][assay] not in ('','NA','nan')}
        any_label|=known;all_label&=known
        row=[endpoint,measure]
        for k,pop in parent_sets.items():
            vals=[int(float(index[x][assay])) for x in known&pop]
            n=len(vals);a=sum(vals)
            if k in ('HepaRG','MCF7'):
                r=by_id[k,assay]
                assert n==int(r['n']) and a==int(r['positive'])
                records+=n
            row.append(f'{a:,} / {n:,}')
        rows.append(row)
    assert records==11097 and len(any_label)==1839 and len(any_label&j)==788 and len(all_label&j)==115
    block=make_table([39,34,24,24,25,28],['Endpoint','Assay readout','HepaRG','MCF-7','Both screens','Unique total'],rows,'LLRRRR',size=9.0)
    return ('Active and labelled chemicals by assay and transcriptional screen',[block],[
        f'Entries give active / labelled parent chemicals. Of {len(u):,} distinct parents profiled in either screen, {len(any_label):,} had at least one assay label. The ‘Both screens’ column counts chemicals profiled in both settings. The unique total counts each parent once. The assay call is shared across settings.',
        'LDH, lactate dehydrogenase. ARE, antioxidant response element. MMP, mitochondrial membrane potential. AhR, aryl hydrocarbon receptor. ERα, oestrogen receptor α.',
        'LDH was measured in a separate HepaRG experiment [@Franzosa]. The Ames test used the development set [@Hansen]. The four stress and receptor assays used Tox21 activity calls [@Huang].'])
def table_two():
    rows=[
        ('PRnet','Dose-scaled fingerprint','Prediction from basal expression','Qi'),
        ('Perturbed-GE-LDM','MoLFormer embedding','Latent diffusion from basal expression, dose and time','Kim'),
        ('DeepICER','Molecular graph','Response conditioned on basal expression, dose and time','DeepICER'),
        ('chemCPA','Molecular fingerprint','Compositional encoder and decoder','Hetzel'),
        ('ExPO','ChemBERTa embedding','Exposure-conditioned operator','Spadaro'),
        ('LPM','Morgan fingerprint','Multi-output network with cell and study embeddings','LPM'),
        ('DeepCE','Molecular graph','Drug–gene attention with protein interaction features','DeepCE'),
        ('CellGemma','Chemical string','RNA decoder on E4B hidden states','CellGemma'),
        ('WAVE','Morgan fingerprint','HepaRG, 10 µM (1,000)','Lv'),
        ('PerturbNet','Chemical string','HepaRG, 10 µM (1,000)','Yu'),
        ('MultiDCP','Molecular graph','HepaRG, 10 µM (1,000)','MultiDCP'),
        ('TranSiGen','KPGT embedding','HepaRG, 10 µM (198)','Tong'),
        ('XPert','Uni-Mol and knowledge graph','Both screens, exact graph matches (311 distinct chemicals)','XPert')]
    register={r['family']:r for r in read(W/'provenance/models.tsv')}
    assert {r[0] for r in rows}==set(register) and len(register)==13
    assert [register[r[0]]['evaluation'] for r in rows]==['Transferred']*3+['RNA training']*5+['Fixed exposure']*4+['Restricted inputs']
    data=[[('CellGemma E4B' if family=='CellGemma' else family),chem,context,'[@'+cite+']'] for family,chem,context,cite in rows]
    t=make_table([35,43,60,36],['Model family','Chemical input','Model or test conditions','Reference'],data,'LLLL',size=8.95)
    t['groups']={1:'Both screens, three concentrations · frozen predictors eligible for adaptation (3 families)',4:'Both screens, three concentrations · response models fitted to training RNA (5 families)',9:'Restricted to a fixed exposure or to chemicals with additional molecular inputs (5 families)'}
    return ('Virtual cell model families by training requirements and coverage',[t],[
        'The first eight families form the matched comparison. The primary analysis selected between PRnet and Perturbed-GE-LDM. All three frozen predictors were evaluated before and after adaptation.',
        'Counts in the last group refer to eligible chemicals before matching assay labels. The fixed HepaRG exposure lasted 24 h. Each restricted model was compared with QSAR and measured RNA on its own eligible chemicals (Supplementary Fig. S14).'])
def build():
    return {'1':table_one(),'2':table_two()}
