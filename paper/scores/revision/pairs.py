"""Reconstruct task means, paired changes and their scaffold intervals for every model."""
import pandas as pd
import numpy as np
from common import read,draws,stats,close,indexes,KEY

def analyse(d):
    a = read('figures/Fig4/a_adjacent.tsv').rename(columns={'context':'setting','endpoint':'assay','fold':'outer'})
    ref = read('figures/Fig4/b_d_ranking.tsv')
    ref = ref.loc[(ref.design=='paired') & (ref.context=='all') & (ref.rule=='adjacent')].set_index('arm')
    byparent = d[['parent_key','split_group']].drop_duplicates().set_index('parent_key',verify_integrity=True).split_group
    labels,w = draws(d.split_group)
    x = w[:,indexes(labels,a.active.map(byparent))].astype(float)
    x *= w[:,indexes(labels,a.inactive.map(byparent))]
    arms = ['structure','two','eight','measured','broad','PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
    z=[]
    for _,t in a.groupby(KEY):
        v = (1+np.sign(t[['delta_'+c for c in arms]].values))/2
        wt = x[:,t.index]
        z.append((wt@v)/wt.sum(1)[:,None])
    q = np.mean(z,axis=0)
    out = []
    for j,arm in enumerate(arms):
        row = dict(arm=arm,**stats(q[:,j],'accuracy'),**stats(q[:,j]-q[:,0],'vs_structural'),
                   **stats(q[:,j]-q[:,2],'vs_selected'),**stats(q[:,j]-q[:,3],'vs_measured'))
        r = ref.loc[arm]
        for k,c in [('accuracy','fraction'),('vs_structural','gain'),('vs_selected','vs_eight')]:
            close([row[k+b] for b in ('','_lo','_hi')],[r[c+b] for b in ('','_lo','_hi')])
        out.append(row)
    return {'pair_models':pd.DataFrame(out)}
