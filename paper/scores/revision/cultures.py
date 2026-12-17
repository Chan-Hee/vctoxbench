"""Check culture eligibility, the fixed QSAR logit and independent culture rotations."""
import pandas as pd
import numpy as np
from scipy.special import logit
from common import input_table,read,KEY,ID,draws,auc,close,stats

def analyse(d):
    c = input_table('culture_scores')
    f = input_table('catalogue_flags')
    assert len(c)==10207 and c.parent_key.nunique()==1745 and c.split_group.nunique()==1008
    assert len(c.merge(d,on=ID+['split_group'],validate='one_to_one'))==len(c)
    assert f.parent_key.is_unique and len(f)==1964
    for prefix,nh,nm,shared in [('screen_',1159,1621,816),('complete_',1105,1468,705)]:
        h = f[prefix+'HepaRG']==1
        m = f[prefix+'MCF7']==1
        assert (h.sum(),m.sum(),(h&m).sum())==(nh,nm,shared)
    both = set(f.loc[h&m,'parent_key'])
    matched = both.intersection(d.parent_key)
    assert len(matched)==677 and set(read('data/pathway_scores.tsv.gz').parent_key)==matched
    for k,g in c.groupby('setting'):
        assert set(g.parent_key)==set(f.loc[f['complete_'+k].eq(1),'parent_key']).intersection(d.parent_key)
    a = input_table('culture_pairs').rename(columns={'context':'setting','endpoint':'assay','outer_fold':'outer'})
    cols = KEY+['outer','parent_key']
    fixed = logit(a.QS)-logit(a.QS_other)
    results = []
    stored = read('data/culture_orders.tsv')
    stored = stored[stored.subset=='opposite'].set_index(['context','endpoint','arm'])
    for arm in ('PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG','eight'):
        full = 'QS_V8' if arm=='eight' else 'QS_'+arm
        s = c[cols+['term_'+arm]].merge(d[cols+[full]],on=cols,validate='one_to_one')
        x = s.set_index(cols)
        def values(suffix):
            ix = pd.MultiIndex.from_frame(a[cols[:-1]+['parent_key'+suffix]])
            return x.loc[ix].to_numpy()
        term,joint = (values('')-values('_other')).T
        z = a[KEY].assign(tied=term==0,fixed=np.sign(fixed+term)!=np.sign(fixed),
                        refitted=np.sign(joint)!=np.sign(fixed),credit=(1+np.sign(fixed+term))*.5)
        rows = []
        for (cell,assay),t in z.groupby(KEY):
            ref=stored.loc[(cell,assay,arm)]
            close([t.tied.mean(),t.credit.mean(),t.fixed.mean()],
                  [ref.term_tie,ref.correct,ref.corrected+ref.new_error])
            rows.append([cell,assay,arm,len(t),t.tied.sum(),t.fixed.sum(),t.refitted.sum(),t.tied.mean(),t.credit.mean()])
        z = pd.DataFrame(rows,columns=KEY+['arm','pairs','term_ties','fixed_changes','joint_changes','fraction_tied','accuracy_fixed'])
        results.append(z)
        pooled = ['both','macro',arm]+z.iloc[:,3:7].sum().tolist()+z.iloc[:,7:].mean().tolist()
        results.append(pd.DataFrame([pooled],columns=z.columns))
    order = pd.concat(results,ignore_index=True)
    lpm = order[(order.arm=='LPM') & (order.setting=='both')].iloc[0]
    assert (lpm.pairs,lpm.term_ties,lpm.fixed_changes,lpm.joint_changes)==(1102,975,0,297)
    groups = draws(c.split_group,seed=198112)
    rows,task = [],[]
    modes = {'same':[(i,i) for i in (1,2,3)],
             'separate':[(i,j) for i in (1,2,3) for j in (1,2,3) if i!=j],
             'disjoint':[(23,1),(13,2),(12,3)]}
    def row(cell,assay,n,values):
        z = dict(setting=cell,assay=assay,records=n)
        for k,v in zip(modes,values):
            z.update(stats(v,k))
        z.update(stats(values[1]-values[0],'separate_minus_same'))
        return z
    for (cell,assay),s in c.groupby(KEY):
        ref = auc(s,'QS_complete',groups)
        delta = np.array([np.mean([auc(s,'QS+M_%s_%s'%pair,groups) for pair in pairs],axis=0)-ref for pairs in modes.values()])
        rows.append(row(cell,assay,len(s),delta))
        task.append(delta)
    rows.append(row('both','macro',len(c),np.mean(task,axis=0)))
    fig = read('figures/FigS9/a.tsv').query("context=='all' and endpoint=='mean'").set_index('arm')
    for k in modes:
        for suffix in ('','_lo','_hi'):
            close(rows[-1][k+suffix],fig.loc['QS+M_'+k,'change'+suffix])
    return {'culture_models':order, 'culture_rotations':pd.DataFrame(rows)}
