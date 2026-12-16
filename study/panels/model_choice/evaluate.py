"""Evaluate locked outer scores separately from selection. Reuse each scaffold draw for all contrasts."""
from pathlib import Path
import numpy as np,pandas as pd,sys
ROOT=Path(__file__).resolve().parent
O=ROOT/'results'
sys.path.insert(0,str(ROOT.parent))
from inference import Resample,aucs,ci
def load(n):return pd.read_table(O/(n+'.tsv.gz'),float_precision='round_trip')
def main():
    keys=['setting','assay','outer','idx']
    q=load('choices');v=load('validation');r=load('outer')
    o=pd.read_table(ROOT.parent/'ranking/input/outer.tsv.gz',float_precision='round_trip')
    d=r.merge(o[keys+['parent_key','split_group','y']+[k+'_V8' for k in ('Q','QS','QS_full')]],on=keys,validate='one_to_one')
    assert d.parent_key.nunique()==1839 and d.groupby('split_group').outer.nunique().eq(1).all()
    assert len(v)==12240 and len(q)==540 and len(d)==11097
    assert (d.Q_V8==d.Q_choose8).all() or np.allclose(d.Q_V8,d.Q_choose8,atol=1e-12,rtol=0)
    bs=Resample(d.split_group)
    rows=[]
    for base in ['Q','QS','QS_full']:
        opts=['V8','choose8','choose15','choose17','gate8','gate15','gate17']
        store=[]
        def report(c,e,k):
            for arm in opts:
                refs=['baseline']+(['V8'] if arm!='V8' else [])+(['choose8'] if arm in ['choose15','choose17'] else [])
                for ref in refs:
                    v=k[arm];a=k[ref]
                    for j,m in enumerate(['AUROC','AP']):
                        rows.append(dict(setting=c,assay=e,base=base,arm=arm,reference=ref,metric=m,ref_estimate=a[0,j],estimate=v[0,j],**ci(v[:,j]-a[:,j],'change')))
        for (c,e),t in d.groupby(['setting','assay']):
            w=bs(t.split_group)
            out={'baseline':aucs(t.y,t[base],w)}
            for k in opts:out[k]=aucs(t.y,t[base+'_'+k],w)
            report(c,e,out)
            store.append(out)
        report('all','mean',{k:np.mean([x[k] for x in store],axis=0) for k in store[0]})
    df=pd.DataFrame(rows)
    df.to_csv(O/'selection_effects.tsv',sep='\t',index=False)
    z=df.query("setting=='all' and metric=='AUROC' and ((reference=='baseline' and arm=='choose8') or (reference=='choose8'))")
    print(z[['base','arm','reference','ref_estimate','estimate','change','change_lo','change_hi']].round(5).to_string(index=False))
    print(q.groupby(['base','size','selected']).size().unstack(fill_value=0).to_string())
if __name__=='__main__':main()
