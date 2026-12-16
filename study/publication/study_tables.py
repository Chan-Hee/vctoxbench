"""Tables on paired comparisons. All numerical cells use archived test or validation records."""
from pathlib import Path
from collections import Counter
from tables import read,make_table
ROOT=Path(__file__).resolve().parent.parent/'panels'
ART=ROOT/'source_data/Fig2'
ASSAYS=['LDH','Ames','ARE','MMP','AhR','ERa']
SETTINGS=['HepaRG','MCF7']
TASKS=[(c,e) for c in SETTINGS for e in ASSAYS]
MODELS=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
def pick(d,**labels):
    rows=[t for t in d if all(t[k]==v for k,v in labels.items())]
    assert len(rows)==1,(labels,len(rows))
    return rows[0]
def point(x,n=3,sign=False):
    v=round(float(x),n)
    if v==0:v=0.
    return (f'{v:+.{n}f}' if sign and v else f'{v:.{n}f}').replace('-','−')
def label(c,e):
    return ['MCF-7' if c=='MCF7' else c,'ERα' if e=='ERa' else e]
def limits(t,p='change',n=3):
    return point(t[p+'_lo'],n)+' to '+point(t[p+'_hi'],n)
def primary():
    d=read(ART/'original_primary.tsv')
    rows=[]
    for c,e in TASKS:
        t=pick(d,context=c,endpoint=e)
        p='delta_auroc_qv_minus_q'
        rows.append([*label(c,e),t['n'],t['positive'],point(t['q_auroc']),point(t['qv_auroc']),point(t[p],3,True),limits(t,p),point(t['p_permutation']),point(t['p_holm'])])
    block=make_table([19,14,12,11,15,15,16,38,16,18],['Screen','Assay','n','n+','QSAR','+ RNA','Δ','95% CI for Δ','P','Holm P'],rows,'LLRRRRRCRR',size=8.66)
    return ('Primary tests of adding a frozen predictor to the selected QSAR',[block],[
        'n, labelled parents. n+, active parents. The RNA predictor was PRnet or LDM, selected by its standalone validation AUROC. The two AUROCs use the same outer test records. Δ is the paired change calculated before rounding.',
        'Intervals use 2,000 scaffold bootstrap samples. Two-sided P values use 10,000 score permutations within scaffold groups. The final column adjusts all 12 tests by the Holm procedure.'])
def selected():
    d=read(ART/'selections.tsv')
    counts=Counter()
    rows=[]
    for c,e in TASKS:
        n=Counter(t['selected'] for t in d if t['setting']==c and t['assay']==e)
        assert sum(n.values())==5
        rows.append([*label(c,e),*[str(n[v]) if n[v] else '–' for v in MODELS]])
        counts.update(n)
    rows.append(['Total','',*[str(counts[v]) for v in MODELS]])
    assert counts['DIC']==25 and len(counts)==8
    b=make_table([19,14,16,14,21,20,14,12,17,27],['Screen','Assay','PRnet','LDM','DeepICER','chemCPA','ExPO','LPM','DeepCE','CellGemma'],rows,'LLCCCCCCCC',size=8.49)
    return ('Selection by validation gain over the single QSAR',[b],[
        'Each row counts the five outer partitions in one task. A dash indicates zero selections. Predictions from each selected model were combined with the three structural baselines in Fig. 2d. LDM, Perturbed-GE-LDM. CellGemma denotes the E4B backbone with the fitted RNA decoder.'])
def paired():
    d=read(ART/'tasks.tsv')
    summary=read(ART/'summary.tsv')
    rows=[]
    for c,e in TASKS+[('All','Mean')]:
        m=d if c!='All' else summary
        cells={'setting':c,'assay':e} if c!='All' else {}
        def get(k,r='reference'):return pick(m,**cells,method=k,reference=r,base='Q')
        p=get('V8');t=get('M');diff=get('M','V8')
        assert abs(float(t['combined_auc'])-float(p['combined_auc'])-float(diff['delta']))<1e-10
        rows.append([*label(c,e),point(p['base_auc']),point(p['combined_auc']),point(t['combined_auc']),point(p['delta'],3,True),point(t['delta'],3,True),point(diff['delta'],3,True),point(diff['lo'])+' to '+point(diff['hi'])])
    b=make_table([19,14,15,18,18,15,15,18,42],['Screen','Assay','QSAR','+ Pred.','+ Meas.','ΔP','ΔM','M − P','95% CI for M − P'],rows,'LLRRRRRRC',size=8.62)
    return ('AUROC with predicted and measured landmarks on the same chemicals',[b],[
        'Pred., prediction selected as in Table S11. Meas., measured expression of the same 969 genes. ΔP and ΔM are increments over the single QSAR. M − P compares the two combined models directly. Intervals use 5,000 joint scaffold draws. The final row is the unweighted mean of 12 task estimates.'])
def pool():
    d=read(ROOT/'model_choice/results/selection_effects.tsv')
    rows=[]
    for base,name in [('Q','Single'),('QS','Ensemble'),('QS_full','All labels')]:
        for n in [8,15,17]:
            kw=dict(setting='all',base=base,arm='choose'+str(n),metric='AUROC')
            row=pick(d,**kw,reference='baseline')
            ref=pick(d,**kw,reference='choose8') if n>8 else None
            rows.append([name,str(n),point(row['estimate'],4),point(row['change'],4,True),limits(row,n=4),point(ref['change'],4,True) if ref else '–',limits(ref,n=4) if ref else '–'])
    b=make_table([21,17,18,20,39,20,39],['Structure','Models','AUROC','ΔQSAR','95% CI','Δ8','95% CI'],rows,'LCRRCRC',size=8.49)
    return ('Expanding the validation search to adapted models',[b],[
        'Model counts refer to configurations of eight families. The first expansion adds three residual adapters, three output projections and the CellGemma low-rank update for RNA. The second adds variants of LPM and DeepCE.',
        'The candidate was reselected separately for each structural baseline. ΔQSAR compares the combined score with its own structural baseline. Δ8 compares the two expanded searches with the corresponding eight-model search. The 95% intervals use 5,000 joint scaffold draws. All labels expands structural training alone.'])
def readouts():
    d=read(ROOT/'readouts/results/effects.tsv')
    p=read(ROOT/'readouts/results/paired.tsv')
    rows=[]
    for learner,name in [('LR0.001','Logistic, 0.001'),('LR0.01','Logistic, 0.01'),('LR0.1','Logistic, 0.1'),('LR1','Logistic, 1'),('LR10','Logistic, 10'),('SVM1','SVM, 1'),('SVM10','SVM, 10'),('RF','Random forest')]:
        z=[name]
        for base in ['Q','QS']:
            kw=dict(structure=base,learner=learner,metric='AUROC')
            pred,meas=[pick(d,**kw,setting='all',source=v) for v in ['V8','M']]
            ref=pick(p,**kw)
            z.extend([point(pred['gain'],3,True),point(meas['gain'],3,True),limits(ref,'measured_minus_predicted')])
        rows.append(z)
    b=make_table([29,17,17,38.5,17,17,38.5],['Classifier, C','ΔP','ΔM','95% CI for M − P','ΔP','ΔM','95% CI for M − P'],rows,'LRRCRRC',size=8.56)
    b['subtitle']='Single QSAR (first three estimates) and five-family ensemble (last three estimates)'
    return ('Sensitivity to the classifier trained on RNA profiles',[b],[
        'The response model choices in Table S11 were fixed. ΔP and ΔM are mean AUROC gains over structure using predicted and measured RNA. Intervals compare the two gains using 2,000 joint scaffold draws. C, inverse regularization strength. SVM, radial basis function support vector machine. The forest averaged three seeds, each with 500 trees.',
        'Each row uses a common classifier for all nine sources and all 12 tasks. The logistic classifier with C = 1 recovers the analysis in Fig. 2. Online Resource 2 includes results by predictor and assay.'])
def more():
    return {f'S{i}':fn() for i,fn in enumerate([primary,selected,paired,pool,readouts],10)}
if __name__=='__main__':
    for key,s in more().items():print(key,s[1][0]['rows'][-1])

