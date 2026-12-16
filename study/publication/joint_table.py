"""Model family and assay classifier jointly selected in validation."""
from study_tables import ROOT,pick,point,limits
from tables import read,make_table
def joint():
    g=read(ROOT/'readouts/results/chosen_effects.tsv')
    choices=read(ROOT/'readouts/results/selections.tsv')
    raw=[u for u in choices if u['base']==u['rule']=='Q']
    assert sum(u['choice']=='measured' and u['learner'] in ('LR0.001','LR0.01') for u in raw)==40
    assert sum(u['choice']=='joint' and u['learner']=='LR1' for u in raw)==1
    rows=[]
    for b,name in [('Q','Single'),('QS','Ensemble')]:
        for rule,label in [(b,'Gain'),('standalone','RNA alone')]:
            kw=dict(base=b,rule=rule,setting='all',metric='AUROC')
            d=pick(g,**kw,choice='joint')
            m=pick(g,**kw,choice='measured')
            assert abs(float(m['gain'])-float(d['gain'])-float(d['measured_minus_score']))<1.e-12
            rows.append([name,label,point(d['gain'],4,True),limits(d,'gain',4),point(m['gain'],4,True),limits(m,'gain',4),point(d['measured_minus_score'],4,True),limits(d,'measured_minus_score',4)])
    block=make_table([17,19,15,31,15,30,16,31],['QSAR','Criterion','ΔP','95% CI','ΔM','95% CI','M − P','95% CI'],rows,'LLRCRCRC',size=8.21)
    return ('Selection across 64 combinations of response models and assay classifiers',[block],[
        'ΔP and ΔM are AUROC increments over the indicated QSAR for predicted and measured landmarks, respectively. M − P compares the two combined scores. Each row uses the same validation criterion for both sources. Intervals use 5,000 joint scaffold draws with equal weights for the 12 tasks.'])
