"""Do not pool the full-screen classifier and the matched two-culture design."""
import numpy as np
import pandas as pd
from common import read,input_table,draws,auc,stats,close,ID,KEY

def analyse(d):
    full = input_table('pathway_full')
    common = read('data/pathway_scores.tsv.gz')
    q = d.merge(full, on=ID+['idx','split_group'], validate='1:1')
    assert len(full) == len(d) == len(q) == 11097
    close(q.QS_x,q.QS_y)
    assert len(common)==17712 and common.parent_key.nunique()==677
    assert not common.duplicated(ID+['panel']).any()
    ref = read('data/pathway_effects.tsv')
    rnd = input_table('matched_random_sets')
    fullsample = draws(full.split_group,2000,309175)
    commonsample = draws(common.split_group,2000,713381)
    reports, tasks = [], []
    for design,score,subset in [('all eligible','repeat16',full),
                                ('matched screens','screen16',common),
                                ('matched screens','common16',common)]:
        matched = design=='matched screens'
        pool = commonsample if matched else fullsample
        for arm in ['ExPO','M']:
            effects = []
            for (cell,ep),t in subset.groupby(KEY):
                if matched:
                    t0 = t[t.panel=='all62'].sort_values('parent_key')
                    t1 = t[t.panel==score].sort_values('parent_key')
                    for k in ID+['QS','split_group']:
                        assert np.array_equal(t0[k],t1[k])
                    def gain(t2):
                        cols = ['QS_ExPO'] if arm=='ExPO' else ['QS_23','QS_13','QS_12']
                        return np.mean([auc(t2,c,pool) for c in cols],0) - auc(t2,'QS',pool)
                    all62, top = gain(t0),gain(t1)
                    for panel,v in [('all62',all62),(score,top)]:
                        test = ref[(ref.setting==cell)&(ref.assay==ep)&(ref.source==arm)&(ref.panel==panel)]
                        close(v[0],test.delta_auroc.item())
                else:
                    t0 = t
                    b = auc(t,'QS',pool)
                    all62, top = [auc(t,f'QS_{arm}_{k}',pool)-b for k in ['all62','repeat16']]
                effects.append([all62,top])
                tasks.append(dict(design=design,panel=score,source=arm,setting=cell,assay=ep,
                                  records=len(t0),active=int(t0.y.sum()),gain62=all62[0],
                                  gain16=top[0],**stats(top-all62,'gain16_minus_62')))
            assert len(effects)==12
            a,b = np.mean(effects,axis=0)
            row = dict(design=design,panel=score,source=arm,parents=subset.parent_key.nunique(),
                       records=len(subset)//(3 if matched else 1),groups=len(pool[0]),
                       **stats(a,'gain62'),**stats(b,'gain16'),**stats(b-a,'gain16_minus_62'))
            if not matched:
                x = rnd[rnd.source==arm].groupby('sample').delta_auroc
                assert len(x)==50 and (x.size()==12).all()
                row['as_large_of_50'] = int((x.mean()>=b[0]).sum())
                if arm=='M':
                    close([row['gain16_minus_62'],row['gain16_minus_62_lo'],row['gain16_minus_62_hi']],
                          [-0.00749788956420072,-0.0129313542863207,-0.00102498752183527])
                    assert row['as_large_of_50']==13
            reports.append(row)
    return {'pathway_cohorts':pd.DataFrame(reports),'pathway_tasks':pd.DataFrame(tasks)}
