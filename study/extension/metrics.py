"""Independent score reader and uncertainty routines for the post hoc analyses.

Use a common scaffold weight for every occurrence of a parent or linked scaffold
within each analysis. A draw never refits a model. Scores increase with activity.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from pathlib import Path
import argparse, hashlib, itertools
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from numba import njit

MAIN=('LDH','Ames','ARE','MMP','AhR','ERa')
EXTRA=('p53','HSE','ATAD5','AR','AR_LBD','ER_LBD','Aromatase','PPARg')
CELLS=('HepaRG','MCF7')
NBOOT=5000
def parse(what,choices=None):
    p=argparse.ArgumentParser(description=what)
    if choices:
        p.add_argument('step',choices=choices)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('-j',type=int,default=4)
    return p.parse_args()

def read(path):
    return pd.read_table(path,float_precision='round_trip',keep_default_na=False,na_values=[''])

def short(a):
    return {k:float(v) if np.isfinite(v) else None for k,v in a.items()}

def hkey(k):
    return hashlib.sha256(k.encode('ascii')).hexdigest()

def exposure(c):
    return {'HepaRG':'H','MCF7':'F'}[c]

class Data:
    def __init__(self,args):
        self.root=args.archive.resolve()
        self.out=args.out.resolve()
        self.stats=self.out/'results'
        self.stats.mkdir(exist_ok=True,parents=True)
        self.panel=read(self.root/'study/analysis/panel/compounds.tsv')
        self.eligible=read(self.root/'study/analysis/checks/tier_eligibility.tsv')
        self.index=pd.Index(self.panel.parent_key)
        self.big=self.panel.split_group.value_counts().idxmax()
        self.regions={}
        assert len(self.panel)==11459 and self.index.is_unique
        assert np.array_equal(self.panel.parent_key,self.eligible.parent_key)
        assert self.panel.groupby('split_group').outer_fold.nunique().max()==1
        assert self.panel.split_group.eq(self.big).sum()==1975
        for i in range(1,6):
            fold=self.panel['inner_'+str(i)]
            assert np.array_equal(fold==0,self.panel.outer_fold==i)
            assert fold.between(0,4).all() and self.panel.groupby('split_group')[fold.name].nunique().max()==1

    def tab(self,name):
        return read(self.root/'stats'/name)

    def write(self,name,table):
        z=table if isinstance(table,pd.DataFrame) else pd.DataFrame(table)
        assert not z.empty and not z.columns.duplicated().any()
        z.to_csv(self.stats/(name+'.tsv'),sep='\t',index=False,lineterminator='\n')

    def restore_wide(self,df,cell,endpoint):
        """Join the broad measurement after verifying the paired calibrator."""
        if not hasattr(self,'dose_broad'):
            self.dose_broad=read(self.stats/'dose_scores_broad_verified.tsv')
        t=self.dose_broad
        q=t[(t.context==cell)&(t.endpoint==endpoint)].set_index('parent_key').loc[df.parent_key]
        assert np.array_equal(q.y.values,df.y.values) and np.array_equal(q.outer_fold.values,df.outer_fold.values)
        for key in ['Q','QS','QS+V','QS+M']:
            assert np.max(abs(df[key].values-q[key].values))<1.e-10
        df['QS+W']=q['QS+W'].values
        return df

    def scores(self,c,e,source='primary',cohort=None,extra_cols=None):
        pre=''
        loc=self.root/'scores'/'all'
        eval_cohort=cohort or c
        if source in ('extended','broad'):
            loc=self.out/'scores'
        if source in ['fp','r1','r2','r3']:
            pre=source
            loc=self.root/'scores'/'repeats'
        h=exposure(c)
        keys={'Q':'Q','QS':'QS','V':h+'V','M':h+'M',
              'Q+V':'Q+'+h+'V','Q+M':'Q+'+h+'M','QS+V':'QS+'+h+'V','QS+M':'QS+'+h+'M'}
        if source=='primary':
            keys.update({'W':h+'Whole','Q+W':'Q+'+h+'Whole','QS+W':'QS+'+h+'Whole'})
        if source=='broad':
            keys.update({'Q_all':'Q_fullcal','QS_all':'QS_fullcal'})
        if extra_cols:
            keys.update({m:k.replace('*',h) for m,k in extra_cols.items()})
        rec=[]
        for j in range(1,6):
            file=loc/f'{pre}{eval_cohort}_{e}_{j}.npz'
            with np.load(file,allow_pickle=False) as z:
                idx=z['index']
                cols=z['columns'].tolist()
                assert len(cols)==len(set(cols))
                pred=z['pred'][:,[cols.index(k) for k in keys.values()]]
                assert np.isfinite(pred).all() and np.all((pred>=0)&(pred<=1))
                block=self.panel.loc[idx,['parent_key','split_group','outer_fold',e]].copy()
                assert block[e].notna().all()
                block['y']=block.pop(e).astype(int)
                if pre:
                    if pre not in self.regions:
                        zz=read(self.root/f'validation/alternative_{pre}.tsv').set_index('parent_key').loc[self.index]
                        self.regions[pre]=zz.reset_index()
                    block[['split_group','outer_fold']]=self.regions[pre].loc[idx,['split_group','outer_fold']]
                assert block.outer_fold.eq(j).all() and block.index.is_unique
                block[list(keys)]=pred
                rec.append(block)
        full=pd.concat(rec).sort_index()
        mask=self.eligible[eval_cohort].eq(1)&self.panel[e].notna()
        assert np.array_equal(full.index,np.flatnonzero(mask)),(c,e,len(full),int(mask.sum()))
        assert full.groupby('split_group').outer_fold.nunique().max()==1
        full['hash']=full.parent_key.map(hkey)
        return full

    def strict(self,c):
        """All nine chosen wells present, same three plates and culture IDs across levels."""
        raw=read(self.root/f'study/cache_rna/{c}/profiles.tsv')
        matched=read(self.root/f'study/cache_inputs/matched_{c}.tsv')
        cols=['parent_key','cell','epa_sample_id','dose_level','dose_uM','exposure_h']
        meta=matched[cols].merge(raw,on=cols,how='left',validate='one_to_one')
        assert meta.row_id.notna().all()
        yes=[]
        for key,t in meta.groupby('parent_key',sort=False):
            if len(t)!=3 or t.n_replicates.min()!=3:continue
            a=[tuple(sorted(zip(v.plate_ids.split(';'),v.culture_ids.split(';')))) for v in t.itertuples()]
            if len(set(a))!=1 or len(set(v[1] for v in a[0]))!=3 or len(set(v[0] for v in a[0]))!=3: continue
            assert t.epa_sample_id.nunique()==1 and set(t.dose_level)=={4,6,8}
            yes.append(key)
        assert len(yes)==dict(HepaRG=1105,MCF7=1468)[c], (c,len(yes))
        return self.index.get_indexer(yes)

class Bootstrap:
    def __init__(self,frames,seed=648283,draws=NBOOT):
        self.index=pd.Index(np.unique(np.concatenate([d.split_group.to_numpy(str) for d in frames])))
        n=len(self.index)
        rng=np.random.default_rng(seed)
        self.weights=np.ones((draws+1,n),dtype=np.int16)
        for i in range(1,len(self.weights)):
            self.weights[i]=np.bincount(rng.integers(0,n,size=n),minlength=n)
    def __call__(self,d):
        ix=self.index.get_indexer(d.split_group)
        assert ix.min()>=0
        return np.ascontiguousarray(self.weights[:,ix])
    def __len__(self):
        return len(self.weights)

@njit(cache=True)
def weighted_metrics(y,x,w,order,blocks):
    # The vector is sorted by block and descending score. Ties share one precision.
    # Pair totals exclude cross-block comparisons. AP is only used without blocking.
    out=np.full((len(w),2),np.nan)
    for r in range(len(w)):
        u=0.0
        n_pair=0
        ap=0.0
        total_act=0
        hits=0
        neg=0
        pos=0
        while pos<len(y):
            i=order[pos]
            if pos>0 and blocks[i]!=blocks[order[pos-1]]:
                hits=0
                neg=0
            end=pos
            a=0
            b=0
            while end<len(y):
                j=order[end]
                if blocks[j]!=blocks[i] or x[j]!=x[i]: break
                if y[j]==1:a+=w[r,j]
                else:b+=w[r,j]
                end+=1
            u+=(hits+0.5*a)*b
            n_pair+=hits*b+neg*a+a*b
            hits+=a
            neg+=b
            if a:
                ap+=a*hits/(hits+neg)
            total_act+=a
            pos=end
        if n_pair>0:
            out[r,0]=u/n_pair
            out[r,1]=ap/total_act
    return out

def stats(d,names,w,foldwise=False):
    y=d.y.to_numpy(np.int64)
    b=d.outer_fold.to_numpy(np.int64) if foldwise else np.zeros(len(y),dtype=np.int64)
    v={}
    for col in names:
        x=d[col].to_numpy(np.float64)
        assert np.isfinite(x).all() and set(y)=={0,1}
        o=np.lexsort((-x,b))
        a=weighted_metrics(y,x,w,o,b)
        if not foldwise:
            for j in {0,1,len(w)-1}:
                if not np.isfinite(a[j,0]):continue
                assert abs(a[j,0]-roc_auc_score(y,x,sample_weight=w[j]))<1e-11
                assert abs(a[j,1]-average_precision_score(y,x,sample_weight=w[j]))<1e-11
        else:
            i,j=np.where((b[:,None]==b[None,:])&(y[:,None]>y[None,:]))
            assert abs(a[0,0]-np.mean((x[i]>x[j])+.5*(x[i]==x[j])))<1e-11
            a[:,1]=np.nan
        v[col]=a
    return v

def ci(x,field='value'):
    x=np.asarray(x)
    a=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(a,[.025,.975]) if len(a) else (np.nan,np.nan)
    return {field:float(x[0]),field+'_lo':float(lo),field+'_hi':float(hi),field+'_B':len(a)}

def summ(d):
    return dict(n=len(d),positive=int(d.y.sum()),groups=d.split_group.nunique(),
                positive_groups=d.loc[d.y.eq(1),'split_group'].nunique(),folds=d.outer_fold.nunique(),
                single_class_folds=(d.groupby('outer_fold').y.nunique()==1).sum())

def equal(results):
    return {k:np.stack([z[k] for z in results],axis=0).mean(axis=0) for k in results[0]}

def save_metrics(rows,z,contrasts,meta,foldwise=False):
    for i,name in enumerate(('AUROC','AP')[:1 if foldwise else 2]):
        for a,b in contrasts:
            rows.append(dict(**meta,metric=name,scope='within fold' if foldwise else 'pooled',
                             arm=a,reference=b,**ci(z[a][:,i],'score'),**ci(z[b][:,i],'baseline'),
                             **ci(z[a][:,i]-z[b][:,i],'change')))
