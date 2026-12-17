"""Sensitivity to catalogue overlap on held-out chemicals and to assay choice."""
from hashlib import sha256
import numpy as np
import pandas as pd
from common import read,input_table,draws,auc,stats,close,KEY,ID,indexes

def catalogue(d):
    f = input_table('catalogue_flags')
    assert f.parent_key.is_unique and len(f)==1964
    for typ in ('parent','scaffold'):
        cols=[k+'_'+typ for k in ['PRnet','LDM','DeepICER']]
        assert f[cols].isin([0,1]).all().all()
        assert f[cols].sum(axis=1).equals(f[typ+'_matches'])
    f['any_record'] = (f.parent_matches+f.scaffold_matches)>0
    assert sum(~f.any_record)==871
    s = d.merge(f,on='parent_key',validate='m:1')
    assert len(s)==len(d)
    assert s.parent_key.nunique()==1839
    stats_by_group, details = [], []
    for rule,mask in [('parent_or_scaffold',s.any_record),('parent_only',s.parent_matches>0)]:
        for match in [False,True]:
            x = s.loc[mask==match]
            sample = draws(x.split_group)
            ids = dict(definition=rule,catalogued=int(match))
            data = []
            for (cell,ep),t in x.groupby(KEY):
                assert t.y.sum()>=10 and (1-t.y).sum()>=10
                ref = auc(t,'QS',sample)
                col = dict(**ids,setting=cell,assay=ep,parents=len(t),active=int(t.y.sum()),
                           groups=t.split_group.nunique(),reference=ref[0])
                effects = []
                for a in ['PR','LDM','DIC','V8','M']:
                    diff = auc(t,'QS_'+a,sample)-ref
                    details.append(dict(**col,source=a,**stats(diff)))
                    effects.append(diff)
                data.append([ref]+effects)
            assert len(data)==12
            ref,*effects = np.mean(data,0)
            for a,diff in zip(['PR','LDM','DIC','V8','M'],effects):
                stats_by_group.append(dict(**ids,parents=x.parent_key.nunique(),records=len(x),
                     groups=len(sample[0]),reference=ref[0],source=a,**stats(diff)))
    return pd.DataFrame(stats_by_group),pd.DataFrame(details)

def panel28(d):
    a=read('additional/results/scores28.tsv.gz').rename(columns={
      'outer_fold':'outer','context':'setting','endpoint':'assay'})
    u=d.merge(a,on=ID+['split_group'],validate='1:1')
    assert len(u)==len(d) and len(a)==30017
    for k in ['QS','QS_V','QS_M']:
        close(u[k+'_x'],u[k+'_y'])
    keys,w=draws(a.split_group)
    parts,rows=[],[]
    for (c,e),t in a.groupby(KEY):
        ix=indexes(keys,t.split_group)
        v=[auc(t,k,(keys,w)) for k in ['QS','QS_V','QS_M']]
        ordered=[]
        for _,j in t.groupby('outer'):
            y=j.y.values
            x=j[['QS','QS_V','QS_M']].values
            order=np.lexsort(([sha256(s.encode()).hexdigest() for s in j.parent_key],-x[:,0]))
            i,n=order[:2*(len(j)//2)].reshape(-1,2).T
            m=y[i]!=y[n]
            p,q=np.where(y[i[m]],i[m],n[m]), np.where(y[i[m]],n[m],i[m])
            g=indexes(keys,j.split_group)
            ordered.append((g[p],g[q],(1+np.sign(x[p]-x[q]))/2))
        p,q,hits=[np.concatenate(z) for z in zip(*ordered)]
        multiplicities=w[:,p].astype(float)*w[:,q]
        with np.errstate(invalid='ignore'):
            rate=(multiplicities@hits)/multiplicities.sum(1,keepdims=True)
        group='six study assays' if e in set(d.assay) else 'other eight assays'
        rec=dict(setting=c,assay=e,panel=group,records=len(t),active=int(t.y.sum()),pairs=len(p))
        rows.append(dict(**rec,**dict(zip(['auc_QS','auc_two','auc_measured'],[z[0] for z in v])),
                         **dict(zip(['pair_QS','pair_two','pair_measured'],rate[0]))))
        parts.append((group,e,len(t),len(p),np.array(v),rate.T))
    assert len(parts)==28
    sub=[]
    for group,eligible in [('six study assays',lambda g,e:g=='six study assays'),
            ('other eight assays',lambda g,e:g=='other eight assays'),
            ('six extra outside pilot',lambda g,e:g=='other eight assays' and e not in ['p53','HSE']),
            ('all 14 assays',lambda g,e:True)]:
        pick=[z for z in parts if eligible(z[0],z[1])]
        for k,label in [(4,'AUROC'),(5,'adjacent')]:
            q,v,m=np.mean([z[k] for z in pick],0)
            sub.append(dict(panel=group,tasks=len(pick),metric=label,n=sum(z[k-2] for z in pick),
                            QS=q[0],QS_two=v[0],QS_measured=m[0],**stats(v-q,'two_vs_QS'),
                            **stats(m-q,'measured_vs_QS'),**stats(m-v,'measured_vs_two')))
    return pd.DataFrame(sub),pd.DataFrame(rows)

def analyse(d):
    a,b=catalogue(d)
    c,e=panel28(d)
    return {'catalogue_summary':a,'catalogue_tasks':b,'wider_assay_sets':c,'wider_tasks':e}
