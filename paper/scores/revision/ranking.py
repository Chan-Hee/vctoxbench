"""Recreate ranks, test-pair denominators and conditional culture expectations."""
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from common import read,input_table,draws,indexes,stats,close,ID,KEY

def compare(x):
    return (1+np.sign(x))/2

def add_macro(rows, count='pairs'):
    a = pd.DataFrame(rows)
    b = a.select_dtypes(include=np.number).mean().to_dict()
    b[count] = sum(a[count])
    b.update(setting='both',assay='macro')
    return pd.concat([a,pd.DataFrame([b])],ignore_index=True)

def rankings(d):
    s = input_table('standalone')
    u = d.merge(s,on=ID+['QS'],validate='1:1')
    assert len(u)==len(s)==len(d)
    a = read('figures/Fig4/a_adjacent.tsv')
    adj,deciles = [],[]
    scores = ['QS','QS_V8','QS_M']
    solo = ['QS','predicted_alone','measured_alone','broad_alone']
    for (cell,ep),t in u.groupby(KEY):
        hits, gaps, separate = [], [], []
        for fold,b in t.groupby('outer'):
            x = b.QS.to_numpy()
            y = b.y.to_numpy()
            # Order and form adjacent pairs before consulting either assay call.
            order = np.lexsort(([sha256(z.encode()).hexdigest() for z in b.parent_key],-x))
            i,j = order[:2*(len(order)//2)].reshape(-1,2).T
            i,j = i[y[i]!=y[j]],j[y[i]!=y[j]]
            p,n = np.where(y[i],i,j),np.where(y[i],j,i)
            stored = a[(a.context==cell)&(a.endpoint==ep)&(a.fold==fold)].set_index(['active','inactive'])
            assert len(stored)==len(p)
            delta = b[scores].values[p]-b[scores].values[n]
            if len(p):
                ids = list(zip(b.parent_key.values[p], b.parent_key.values[n]))
                close(stored.loc[ids,['delta_structure','delta_eight','delta_measured']].values,delta)
            hits.append(compare(delta))
            # Midranks are one-based. Include all parents, not just opposite-call pairs.
            ranks = rankdata(x,method='average')
            band = np.floor(10*(ranks-.5)/len(b))
            p,n = np.where((y[:,None]==1)&(y[None,:]==0)&(band[:,None]==band[None,:]))
            v = b[solo].to_numpy()
            separate.append(compare(v[p]-v[n]))
        h = np.vstack(hits)
        q,sel,m = h.mean(0)
        adj.append(dict(setting=cell,assay=ep,pairs=len(h),ensemble=q,selected=sel,measured=m,
                        selected_minus_ensemble=sel-q,measured_minus_ensemble=m-q,measured_minus_selected=m-sel))
        v = np.vstack(separate)
        deciles.append(dict(setting=cell,assay=ep,pairs=len(v),**dict(zip(solo,v.mean(0)))))
    z = add_macro(adj)
    r = add_macro(deciles)
    assert z.pairs.iloc[-1]==1306 and r.pairs.iloc[-1]==25979
    close(r[solo].values[-1],[.5401470275959181,.5333331893199363,.669623204922042,.7194060328840292])
    return z,r

def cultures(d):
    c = input_table('culture_pairs').rename(columns={'context':'setting','endpoint':'assay','outer_fold':'outer'})
    assert len(c)==1102 and (c.y==1).all() and (c.y_other==0).all()
    ks = ['rna_%i_%i'%(i,j) for i in (1,2,3) for j in (1,2,3) if i!=j]
    for suffix in ('','_other'):
        cols = ['parent_key','split_group','y','QS']
        b = c[KEY+['outer']+[s+suffix for s in cols]].copy()
        b.columns = KEY+['outer']+cols
        assert len(b.merge(d,on=list(b),validate='1:1'))==len(b)
    g,w = draws(d.split_group)
    r = w[:,indexes(g,c.split_group)].astype(float)*w[:,indexes(g,c.split_group_other)]
    gap = logit(c.QS.to_numpy())-logit(c.QS_other.to_numpy())
    diff = gap[:,None]+c[ks].values-c[[k+'_other' for k in ks]].values
    assert (gap!=0).all() and (diff!=0).all()
    c['correct'] = gap>0
    change = ((diff>0)!=(gap[:,None]>0)).reshape(len(c),3,2)
    outputs, bytask = [], []
    for (cell,ep),a in c.groupby(KEY):
        num = np.zeros((len(w),2,2))
        for (fold,correct),t in a.groupby(['outer','correct']):
            x = r[:,t.index]
            for train in range(3):
                left,right = change[t.index,train,:].astype(float).T
                # Expected count is n * P(first) * P(second) within this stratum.
                num[:,int(correct),0] += x@(left*right)
                num[:,int(correct),1] += (x@left)*(x@right)/np.maximum(x.sum(1),1)
        z = num/(3*r[:,a.index].sum(1)[:,None,None])
        outputs.append(z)
        bytask.append((cell,ep,len(a),z))
    bytask.append(('both','macro',len(c),np.mean(outputs,0)))
    rows = []
    for cell,ep,n,z in bytask:
        for name,diff in [('corrections',z[:,0]),('errors',z[:,1]),('net',z[:,0]-z[:,1])]:
            obs,exp = diff.T
            rows.append(dict(setting=cell,assay=ep,pairs=n,quantity=name,observed=obs[0],
                             expected=exp[0],**stats(obs-exp,'excess')))
    close([rows[-1][k] for k in ['excess','excess_lo','excess_hi']],
          [.009668550289175348,-.00132139227738305,.016122642957761318])
    return pd.DataFrame(rows)

def analyse(d):
    a,b = rankings(d)
    return {'adjacent':a,'deciles':b,'culture_expectations':cultures(d)}
