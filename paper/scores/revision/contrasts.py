"""Joint inference for main and post-review diagnostic contrasts."""
import numpy as np
import pandas as pd
from common import read,draws,stats,close,auc,KEY,ID,SEED

def compare(t,sample):
    ref = auc(t,'QS',sample)
    a = auc(t,'QS_M',sample)-ref
    b = auc(t,'QS+Sim+Magnitude',sample)-ref
    z = auc(t,'QS+Sim+Magnitude+M',sample)-ref
    v = auc(t,'QS_V8',sample)-ref
    return np.stack([a,b,z,v])

def high_precision(t):
    # Check convergence of the lower confidence limit with independent blocks.
    blocks = []
    notes = []
    for seed in range(SEED,SEED+10):
        w = draws(t.split_group,seed=seed)
        v = np.mean([auc(x,'QS+Sim+Magnitude',w)-auc(x,'QS_M',w)
                     for _,x in t.groupby(KEY)],0)
        notes.append(dict(seed=str(seed), **stats(v)))
        blocks.append(v[1:])
    notes.append(dict(seed='all ten blocks',**stats(np.r_[v[0],np.concatenate(blocks)])))
    return pd.DataFrame(notes)

def heterogeneity(delta):
    # Eleven differences against a reference task span the equal-effect null.
    # Dependence follows the same group weights in all 12 tasks.
    z = delta[1:]-delta[0]
    cov = np.cov(z[:,1:])
    assert np.linalg.matrix_rank(cov)==11
    def wald(v):
        return (v*np.linalg.solve(cov,v)).sum(0)
    q = wald(z[:,0])
    null = wald(z[:,1:]-z[:,[0]])
    return dict(joint_W=q,df=len(z),bootstrap_p=(1+(null>=q).sum())/(1+len(null)),
                exceedances=int((null>=q).sum()),replicates=len(null))

def analyse(d):
    s = read('additional/results/scores12.tsv.gz').rename(columns={
        'context':'setting','endpoint':'assay','outer_fold':'outer'})
    u = s.merge(d,on=ID+['split_group'],validate='1:1')
    assert len(u)==len(d)==len(s)
    for k in ['QS','QS_M','QS_V8']:
        close(u[k+'_x'],u[k+'_y'])
    sample = draws(s.split_group)
    rows,contrasts = [],[]
    for (cell,ep),t in s.groupby(KEY):
        rows.append(dict(setting=cell,assay=ep,records=len(t),active=int(t.y.sum())))
        contrasts.append(compare(t,sample))
    a,b,z,v = np.stack(contrasts,axis=1)
    tasks = pd.DataFrame(rows)
    tests = []
    for name,delta in [('landmarks',a),('selected',v)]:
        w = 1/np.var(delta[:,1:],axis=1,ddof=1)
        w = w/w.sum()
        tasks[name] = delta[:,0]
        tasks[name+'_weight'] = w
        stress = tasks.assay.isin(['ARE','MMP'])
        tests.append(dict(arm=name,**stats(delta.mean(0),'equal'),
                          **stats(w@delta,'precision'),ARE_MMP_weight=w[stress].sum(),
                          **heterogeneity(delta)))
    close(tests[0]['precision'],.012105375227784453)
    tasks['summaries'] = b[:,0]
    tasks['summaries_minus_landmarks'] = (b-a)[:,0]
    out = []
    for name,val in [('landmarks_vs_QS',a),('summaries_vs_QS',b),
                     ('summaries_vs_landmarks',b-a),('joint_vs_summaries',z-b),
                     ('joint_vs_QS',z)]:
        out.append(dict(contrast=name,**stats(val.mean(0))))
    close([out[2][k] for k in ['change','change_lo','change_hi']],
          [.009090554894761441,.00022777993678050942,.016654768480540053])
    return {'weights':tasks,'heterogeneity':pd.DataFrame(tests),
            'profile_features':pd.DataFrame(out),'precision_check':high_precision(s)}
