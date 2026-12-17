"""Repeat the family comparisons and check every interval against Fig. 2."""
import pandas as pd
import numpy as np
from common import draws,read,stats,close,auc,KEY
def analyse(d):
    k = read('figures/Fig2/a_to_d_summary.tsv')
    k = k[k.reference=='reference'].set_index(['base','method'])
    w = draws(d.split_group)
    records = []
    for base in ['Q','QS']:
        refs = [(v,auc(v,base,w)) for _,v in d.groupby(KEY)]
        for arm in ['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG','V8','M']:
            change = np.mean([auc(v,base+'_'+arm,w)-q for v,q in refs],axis=0)
            s = k.loc[(base,arm)]
            row = stats(change)
            close([row['change'],row['change_lo'],row['change_hi']],[s.delta,s.lo,s.hi])
            records.append(dict(reference=base,source=arm,**row))
    return {'model_comparisons':pd.DataFrame(records)}
