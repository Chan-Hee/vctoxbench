"""Independent audit of the fixed-chemical, fixed-pathway and activity comparisons.

Start from the same profile arrays and labels and recompute the comparisons
without importing any model-fitting, selection or scoring code.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from audit_extensions import (BIO, FAMILIES, CELLS, PAIR, audit_arrays, normalized,
                              triplets, check, read)


def selections(master, panels):
    common = np.intersect1d(*(a['index'][a['complete']] for a in panels.values()))
    t = read(BIO, 'results/controlled_panels.tsv')
    assert len(t)==25*62
    chosen = {}
    for (f,b),q in t.groupby(['outer','inner']):
        where = master.loc[common,f'inner_{f}']
        tr = where[~where.isin([0,b])].index
        assert q.n.eq(len(tr)).all()
        assert set(master.loc[tr,'split_group']).isdisjoint(master.loc[np.setdiff1d(common,tr),'split_group'])
        for cell,d in panels.items():
            ids = pd.Index(d['index'][d['complete']])
            ix = ids.get_indexer(tr)
            assert np.min(ix)>=0
            np.testing.assert_array_equal(d['names'],q.signature)
            check(triplets([d[f'Ref_{j}'][ix] for j in (1,2,3)]),q[cell])
        q = q.assign(avg=q[list(CELLS)].mean(axis=1))
        pick = q.sort_values(['avg','signature'],ascending=[False,True]).iloc[:16]
        np.testing.assert_array_equal(q.selected,q.signature.isin(pick.signature))
        if not b:
            chosen['common16',f,'both']=np.flatnonzero(q.selected)
    cell = read(BIO,'results/score_panels.tsv')
    for (c,f),q in cell[cell.inner==0].groupby(['setting','outer']):
        np.testing.assert_array_equal(q.pathway,panels[c]['names'])
        chosen['screen16',f,c]=np.flatnonzero(q.selected)
    return chosen,common


def test_order(sub,tasks):
    paths = sub[['QS',*['path_'+m for m in (*FAMILIES,*PAIR)]]].to_numpy()
    active,negative = (np.where(sub.y.to_numpy()==v)[0] for v in (1,0))
    ia,ib = np.where(sub.outer.to_numpy()[active,None]==sub.outer.to_numpy()[None,negative])
    d = paths[active[ia]] - paths[negative[ib]]
    close = np.abs(d[:,0])<=0.01
    assert tasks.pairs.eq(len(ia)).all() and tasks.close_pairs.eq(sum(close)).all()
    for col,idx in [('correct',np.ones(len(d),bool)),('close',close)]:
        x = (.5+np.sign(d[idx])*.5).mean(0)
        check(tasks[col],np.r_[x[:-3],x[-3:].mean()])
    vals = []
    for f in range(1,6):
        use = sub.outer==f
        m = normalized(paths[use])
        vals.append((m.T @ m[:,0])*use.mean())
    rho = np.sum(vals,0)
    check(tasks.structure_rho,np.r_[rho[:-3],rho[-3:].mean()])


def test_recovery(sub,values,chosen,d,screen,panel):
    z = pd.Index(d['index'])
    complete = pd.Index(d['index'][d['complete']])
    rho = np.zeros(len(values))
    for f,t in sub.groupby('outer'):
        cols = np.arange(62) if panel=='all62' else chosen[panel,f,'both' if panel=='common16' else screen]
        full_ix = z.get_indexer(t.idx)
        ix = complete.get_indexer(t.idx)
        assert np.min(ix)>=0 and np.min(full_ix)>=0
        a = np.stack([normalized(d['X_'+m][full_ix][:,cols]) for m in FAMILIES])
        for i,tag in enumerate(PAIR,1):
            mat = np.concatenate((a,normalized(d['X_'+tag][ix][:,cols])[None]))
            ref = normalized(d['Ref_'+str(i)][ix][:,cols])
            rho += np.sum(mat*ref[None],axis=1).mean(1)*(len(t)/len(sub)/3)
    check(values.rho,rho)
    for name,fn in [('delta_auroc',roc_auc_score),('delta_ap',average_precision_score)]:
        ref = fn(sub.y,sub.QS)
        aug = np.array([fn(sub.y,sub['QS_'+m]) for m in (*FAMILIES,*PAIR)])
        check(values[name],np.r_[aug[:-3],aug[-3:].mean()]-ref)


def audit():
    _,master,arrays = audit_arrays()
    chosen,shared = selections(master,arrays)
    u = read(BIO,'results/controlled_scores.tsv.gz')
    assert len(u)==17712 and u.idx.nunique()==677
    assert u.split_group.nunique()==413
    assert not u.duplicated(['idx','setting','panel','assay']).any()
    assert u.groupby(['idx','assay']).size().eq(6).all()
    assert u.groupby(['idx','assay']).QS.nunique().eq(1).all()
    un = read(BIO,'results/controlled_effects.tsv')
    order = read(BIO,'results/readout_order.tsv')
    assert len(un)==567 and len(order)==420
    for key in [c for c in un if c.endswith('_B')]:
        assert un[key].between(1,2000).all()
    for key in [c for c in order if c.endswith('_B')]:
        assert order[key].between(1,2000).all()
    assert un.rho_B.eq(2000).all() and order.structure_rho_B.eq(2000).all()
    cols = ['panel','setting','assay','source']
    u = u.sort_values('idx')
    for (panel,screen,ep),q in u.groupby(cols[:3]):
        pool = master.loc[shared].dropna(subset=[ep])
        check(q.idx,pool.index)
        check(q.y,pool[ep])
        for k,v in [('outer','outer_fold'),('parent_key','parent_key'),('split_group','split_group')]:
            np.testing.assert_array_equal(q[k],pool[v])
        def subset(z):
            return z[(z.panel==panel)&(z.setting==screen)&(z.assay==ep)].set_index('source')
        r = subset(un).loc[FAMILIES+['M']]
        t = subset(order).loc[['QS']+FAMILIES+['M']]
        test_order(q,t)
        test_recovery(q,r,chosen,arrays[screen],screen,panel)
    for d,metrics in [(un,['rho','delta_auroc','delta_ap']),(order,['structure_rho','correct','close'])]:
        by = ['panel','setting','assay']
        for k in metrics:
            diff = d.groupby(by)[k].transform(lambda t:t.loc[d.source[t.index]=='M'].item())-d[k]
            check(diff,d[k.replace('delta_','')+'_gap'])
            v = d.set_index([*by,'source'])[k]
            check(v.xs('macro',level='assay').sort_index(),v[d.assay.ne('macro').values].groupby(
                level=['panel','setting','source']).mean().sort_index())
    for key in ('rho','delta_auroc','delta_ap','rho_gap','auroc_gap','ap_gap'):
        wide = un.pivot(index=['panel','source','assay'],columns='setting',values=key)
        check(wide.MCF7-wide.HepaRG,wide.MCF7_minus_HepaRG)
    print('Verified all 25 selections, 17,712 evaluation records, 567 paired response estimates and 420 ordering contrasts.')


if __name__=='__main__':
    audit()
