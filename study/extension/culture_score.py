"""Analyse disjoint culture rotations with common scaffold weights for every task and rotation."""
from metrics import *
from culture_fit import HELD,ALL,PAIRS,name
from yield_cost import quota,simulate
import multiprocessing as mp

def one(key):
    d=frames[key].reset_index(drop=True)
    w=bs(d)
    names=list(d.loc[:,'QS':])
    names.remove('hash')
    z=stats(d,names,w)
    avg=dict(z)
    # Average the estimates within each rotation, never the predictions.
    for base in ('QS','Q'):
        for lab,cs in [('triplicate',ALL),('disjoint',HELD),('same',[(i,j) for i,j in PAIRS if i==j]),('separate',[(i,j) for i,j in PAIRS if i!=j])]:
            if base=='Q' and lab not in ['disjoint','triplicate']:continue
            for g in (['M','NoHigh','High'] if base=='QS' and lab in ['triplicate','disjoint'] else ['M']):
                cols=[name(i,j,g).replace('QS+',base+'+') for i,j in cs]
                avg[base+'+'+g+'_'+lab]=np.mean([z[col] for col in cols],axis=0)
    folds=[part.index.values for _,part in d.groupby('outer_fold')]
    slots=quota(np.column_stack([w[:,ix].sum(1) for ix in folds]))
    cols=['QS','QS+V']+[name(i,j) for i,j in HELD+ALL]
    h=np.zeros((len(w),len(cols)),np.int64)
    for n,ix in enumerate(folds):
        sub=d.loc[ix]
        orders=np.stack([np.lexsort((sub['hash'].to_numpy(),-sub[col].to_numpy())) for col in cols])
        hit,_,_=simulate(np.ascontiguousarray(w[:,ix]),sub.y.to_numpy(np.int64),orders,slots[:,n].copy(),np.array([0.]))
        h+=hit
    total=slots.sum(1)
    hits=dict(zip(cols,h.T))
    hits['QS+M_disjoint']=h[:,2:5].mean(1)
    hits['QS+M_triplicate']=h[:,5]
    return key,avg,hits,{k:h0/total*100 for k,h0 in hits.items()},total[0]
def compare(t,h):
    pairs=[(k,('QS' if k.startswith('QS+') else 'Q')) for k in t if '+' in k]
    pairs+=[(base+'+M_'+lab,base+'+V') for base in ('Q','QS') for lab in ('triplicate','disjoint')]
    pairs+=[('QS+High_'+lab,'QS+M_'+lab) for lab in ['disjoint','triplicate']]
    pairs+=[('QS+M_'+lab,'QS+NoHigh_'+lab) for lab in ['disjoint','triplicate']]
    pairs+=[('QS+M_separate','QS+M_same'),('QS+M_disjoint','QS+M_triplicate')]
    yield_pairs=[(k,'QS') for k in h if k!='QS']+[('QS+M_disjoint','QS+M_triplicate'),('QS+M_disjoint','QS+V'),('QS+M_triplicate','QS+V')]
    return pairs,yield_pairs
def report(rows,policy,sub,c,e):
    d=pd.concat([frames[key] for key,*_ in sub])
    info=dict(context=c,endpoint=e,tasks=len(sub),**summ(d),union=d.parent_key.nunique())
    h=equal([u for _,_,_,u,_ in sub])
    t=equal([u for _,u,_,_,_ in sub])
    pairs,yp=compare(t,h)
    save_metrics(rows,t,pairs,info)
    for a,b in yp:
        policy.append(dict(**info,arm=a,reference=b,tests=sum(n for *_,n in sub),
                           baseline_hits=sum(x[b][0] for _,_,x,_,_ in sub),mean_hits=sum(x[a][0] for _,_,x,_,_ in sub),
                           **ci(h[b],'baseline'),**ci(h[a],'rate'),**ci(h[a]-h[b],'gain')))
def run():
    global bs,frames
    cfg=parse(__doc__)
    data=Data(cfg)
    d=read(data.stats/'culture_scores.tsv')
    d['hash']=d.parent_key.map(hkey)
    frames={k:x for k,x in d.groupby(['context','endpoint'])}
    bs=Bootstrap(frames.values(),seed=198112)
    assert len(bs.index)==1008
    simulate(np.ones((1,2),np.int16),np.ones(2,np.int64),np.tile(np.arange(2),(2,1)),np.array([1]),np.array([0.]))
    with mp.get_context('fork').Pool(cfg.j) as pool:
        res=pool.map(one,list(frames))
    rows,policy=[],[]
    for rec in res:report(rows,policy,[rec],*rec[0])
    for c in ['all',*CELLS]:
        report(rows,policy,[r for r in res if c in ['all',r[0][0]]],c,'mean')
    x=pd.DataFrame(rows)
    y=pd.DataFrame(policy)
    data.write('culture_effects',x)
    data.write('culture_screen',y)
    print(x.query('context=="all" and metric=="AUROC" and arm.str.contains("QS") and not arm.str.contains("[0-9]")')[['arm','reference','baseline','score','change','change_lo','change_hi']].round(4).to_string(index=False))
    print(y[y.context=='all'][['arm','reference','tests','baseline_hits','mean_hits','gain','gain_lo','gain_hi']].round(3).to_string(index=False))
if __name__=='__main__':run()
