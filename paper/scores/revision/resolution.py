"""Compare gene summaries and dose-specific gene ranks on the same held-out chemicals."""
import numpy as np
import pandas as pd
from common import read,draws,stats,auc,KEY

def analyse(d):
    s = read('additional/results/scores12.tsv.gz').rename(columns={'context':'setting','endpoint':'assay'})
    sample = draws(s.split_group)
    names = ['QS','QS_M','QS+Sim','QS+Sim+Magnitude','QS+ConcatM','QS_V','QS+VConcatM',
             'QS+VSim+VMagnitude','QS_V3','QS_V8','QS+W']
    tasks,arr = [],[]
    for key,t in s.groupby(KEY):
        tasks.append(key)
        arr.append([auc(t,c,sample) for c in names])
    z = np.array(arr)
    contrasts = [(2,1),(3,1),(4,1),(4,0),(3,4),(6,5),(6,0),(7,6),(4,6),(3,7),(7,0),(3,10),(10,1)]
    result,leave_out = [],[]
    for i,j in contrasts:
        x = z[:,i]-z[:,j]
        result.append(dict(arm=names[i],reference=names[j],tasks_improved=int((x[:,0]>0).sum()),
                           **stats(x.mean(0))))
    # Retain the original simultaneous draws and scores. Only the averaging set changes.
    subsets = [('all','all',np.ones(len(tasks),bool))]
    subsets += [('task',' '.join(k),np.arange(len(tasks))!=i) for i,k in enumerate(tasks)]
    subsets += [('assay',a,np.array([q!=a for _,q in tasks])) for a in sorted(set(q for _,q in tasks))]
    for i,j in [(3,1),(4,1),(3,4),(4,6),(6,0),(5,0),(8,0),(9,0)]:
        x = z[:,i]-z[:,j]
        for level,excluded,keep in subsets:
            leave_out.append(dict(arm=names[i],reference=names[j],level=level,excluded=excluded,
                                  **stats(x[keep].mean(0))))
    return {'concentration_preserved':pd.DataFrame(result),'omissions':pd.DataFrame(leave_out)}
