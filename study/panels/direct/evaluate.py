"""Verify nested early stopping and compare frozen and endpoint-trained CellGemma readouts."""
import sys,json,math
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from inference import Resample,aucs,ci
S=['Head','LabelLoRA','CG','LoRA']
def audit(data):
    rows=[]
    for c,e,fo in data[['setting','assay','outer']].drop_duplicates().itertuples(index=False,name=None):
        f=R/'runs'/f'{c}_{e}_{fo}.json'
        with f.open() as io:log=json.load(io)
        assert len(log)==126
        for d in log:
            vals=np.array(d['val'])
            if d['status']=='patience':
                assert np.isfinite(vals).all() and len(vals)==d['epochs']+1
                assert vals.argmin()==d['selected'] and abs(d['restored']-vals.min())<1e-6
                stale=0;anchor=np.inf
                for v in vals:
                    assert stale<10
                    if v<anchor-.0001:anchor=v;stale=0
                    else:stale+=1
                assert stale==10 and d['epochs']<1500
            else:assert d['status']=='refit' and not len(vals)
            rows.append(dict(setting=c,assay=e,outer=fo,**{k:z for k,z in d.items() if k!='val'}))
    x=pd.DataFrame(rows)
    assert len(x)==7560 and x.status.value_counts().to_dict()==dict(patience=5760,refit=1800)
    for idx,t in x.groupby(['setting','assay','outer','mode','seed','held']):
        ss=t[t.status=='patience']
        assert set(ss.val_fold)==set(range(1,5))-{idx[-1]}
        assert int(math.ceil(ss.selected.median()))==t.loc[t.status=='refit','selected'].item()
    print(x.groupby(['mode','status']).selected.agg(['size','min','median','mean','max']))
    print(x.epochs.max())
    x.to_csv(R/'results/training.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
def run():
    k=['setting','assay','outer','idx']
    base=pd.read_table(R.parent/'ranking/input/outer.tsv.gz',float_precision='round_trip')
    data=pd.concat([pd.read_table(p,float_precision='round_trip') for p in sorted((R/'runs').glob('*.tsv'))])
    assert len(base)==len(data)==11097
    audit(data)
    x=base[k+['y','split_group','parent_key','Q','QS','Q_CG','QS_CG']].merge(data,on=k,validate='one_to_one',suffixes=('_check',''))
    assert len(x)==11097
    for col in ['Q','QS','Q_CG','QS_CG']:np.testing.assert_allclose(x[col],x.pop(col+'_check'),atol=1.e-10,rtol=0)
    for col in ['Head','LabelLoRA']:
        print(col,'raw sd across seeds',x[[col+'_'+str(seed) for seed in [101,202,303]]].std(axis=1).mean())
    x.to_csv(R/'results/held_out.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    bs=Resample(x.split_group)
    rows=[]
    for base in ('single','Q','QS'):
        parts=[]
        def report(c,e,d):
            for v in S:
                refs=(['baseline'] if base!='single' else [])+{'CG':[],'LoRA':['CG'],'Head':['CG'],'LabelLoRA':['Head','LoRA','CG']}[v]
                for ref in refs:
                    for j,name in enumerate(['AUROC','AP']):
                        rows.append(dict(setting=c,assay=e,structural=base,source=v,reference=ref,metric=name,
                          estimate=d[v][0,j],baseline=d[ref][0,j],**ci(d[v][:,j]-d[ref][:,j],'difference')))
        for (c,e),t in x.groupby(['setting','assay']):
            w=bs(t.split_group)
            res={k:aucs(t.y,t[k if base=='single' else base+'_'+k],w) for k in S}
            if base!='single':res['baseline']=aucs(t.y,t[base],w)
            parts.append(res);report(c,e,res)
        report('both','macro',{k:np.mean([z[k] for z in parts],axis=0) for k in parts[0]})
    res=pd.DataFrame(rows)
    res.to_csv(R/'results/effects.tsv',sep='\t',index=False)
    print(res.query("assay=='macro' and metric=='AUROC'")[['structural','source','reference','estimate','baseline','difference','difference_lo','difference_hi']].round(4).to_string(index=False))
if __name__=='__main__':run()
