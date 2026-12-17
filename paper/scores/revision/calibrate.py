"""Refit logistic calibration from inner scores without reusing test labels."""
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import read,input_table,KEY,close

def analyse(d):
    a = input_table('calibration')
    choice = input_table('choices')
    assert len(a)==55485 and len(choice)==300
    assert np.array_equal(np.where(choice.pr>=choice.ldm,'PR','LDM'),choice.choice)
    idx = KEY+['outer','block']
    a = a.merge(choice,on=idx,validate='m:1',sort=False)
    a = a.merge(d[KEY+['parent_key','split_group','y']],on=KEY+['parent_key'],validate='m:1',sort=False)
    f = read('data/folds.tsv').set_index('parent_key')
    a['V'] = np.where(a.choice=='PR',a.PR,a.LDM)
    data = []
    for (c,e,k),t in a.groupby(KEY+['outer']):
        assert np.array_equal(f.loc[t.parent_key,f'inner_{k}'].values,t.block)
        assert t.groupby('split_group').block.nunique().max()==1
        tr = t.loc[t.block!=0]
        te = t.loc[t.block==0]
        assert set(tr.parent_key).isdisjoint(te.parent_key)
        assert set(tr.split_group).isdisjoint(te.split_group)
        y = tr.y.values
        observed = d[(d.setting==c)&(d.assay==e)&(d.outer==k)].set_index('parent_key').loc[te.parent_key]
        rec = dict(setting=c,assay=e,outer=k,test=len(te),winner=te.choice.unique().item(),
                   switches=int(t.choice.nunique()>1))
        worst = 0.
        for ref,features in [('Q',['Q']),('QS',['LR','KNN','SVM','RF','DMP'])]:
            for arm in ['','PR','LDM','V','DIC','M']:
                cols = features+([arm] if arm else [])
                fit = make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=3000))
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    fit.fit(tr[cols].to_numpy(),y)
                pred = fit.predict_proba(te[cols].to_numpy())[:,1]
                col = ref+('_'+arm if arm else '')
                close(pred,observed[col].values,tol=1e-10)
                worst = max(worst,abs(pred-observed[col].values).max())
            v = observed[ref+'_V']
            near = np.minimum(abs(v-observed[ref+'_PR']),abs(v-observed[ref+'_LDM']))
            rec[ref+'_not_fixed'] = int((near>1e-12).sum())
            j = observed.selected.unique().item()
            close(observed[ref+'_V8'],observed[ref+'_'+j])
        rec['max_abs_difference'] = worst
        data.append(rec)
    out = pd.DataFrame(data)
    assert len(out)==60 and out.test.sum()==11097
    for name in ['QS_not_fixed','Q_not_fixed']:
        assert out[name].sum()==8042
        assert (out[name]>0).equals(out.switches>0)
    return {'calibration_checks':out}
