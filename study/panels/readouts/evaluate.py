"""Compare fixed RNA classifiers, holding the eight-way inner selection fixed.
Replay requires the archived held-out predictions, not the model weights.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from inference import Resample,aucs,ci
ID=['setting','assay','outer','idx']
SOURCES=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG','M']
TAGS=['LR1','LR0.001','LR0.01','LR0.1','LR10','SVM1','SVM10','RF']
OUT=ROOT/'results'
def compile_scores():
    paths=sorted((ROOT/'runs').glob('*.tsv.gz'))
    assert len(paths)==540, len(paths)
    scores=pd.concat([pd.read_csv(f,sep='\t',float_precision='round_trip') for f in paths],ignore_index=True)
    assert scores.groupby(ID).size().eq(9).all()
    assert not scores.duplicated(ID+['source']).any()
    scores.sort_values(ID+['source'],inplace=True)
    scores.to_csv(OUT/'held_out.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
def main():
    OUT.mkdir(exist_ok=True)
    if '--compile' in sys.argv:compile_scores()
    scores=pd.read_csv(OUT/'held_out.tsv.gz',sep='\t',float_precision='round_trip')
    data=pd.read_csv(ROOT.parent/'ranking'/'input'/'outer.tsv.gz',sep='\t',float_precision='round_trip')
    assert not data.duplicated(ID).any()
    assert set(scores['source'])==set(SOURCES)
    assert set(data.selected)==set(SOURCES[:-1])
    subset=scores.merge(data[ID+['selected']],on=ID,how='inner',validate='many_to_one')
    assert len(subset)==9*len(data)
    selected=subset[subset['source']==subset['selected']].drop(columns='selected').copy()
    selected['source']='V8'
    assert len(selected)==len(data)
    mats={}
    for key,t in pd.concat([scores,selected]).groupby('source'):
        mat=data[ID].merge(t,on=ID,how='left',validate='one_to_one')
        assert len(mat)==len(data) and mat.notna().all().all()
        for b in ['Q','QS']:
            np.testing.assert_allclose(mat[b+'_LR1'],data[b+'_'+key],atol=1.e-7,rtol=0)
        mats[key]=mat
    assert data.split_group.nunique()==1068
    bs=Resample(data.split_group,n=2000,seed=20261225)
    out=[]
    def report(s,e,k):
        for (base,source,tag),a in k.items():
            if source=='base':continue
            ref=k.get((base,'base','base'))
            ref1=k[base,source,'LR1']
            for i,metric in enumerate(('AUROC','AP')):
                out.append(dict(setting=s,assay=e,structure=base,source=source,learner=tag,metric=metric,
                               **ci(a[:,i],'score'),**(ci(a[:,i]-ref[:,i],'gain') if ref is not None else {}),
                               **ci(a[:,i]-ref1[:,i],'vs_lr1')))
    all_tasks=[]
    for (s,e),t in data.groupby(['setting','assay'],sort=False):
        w=bs(t.split_group)
        k={(b,'base','base'):aucs(t.y,t[b],w) for b in ['Q','QS']}
        for src,mat in mats.items():
            partial=mat.loc[t.index]
            for b in ['single','Q','QS']:
                for tag in TAGS:k[b,src,tag]=aucs(t.y,partial[b+'_'+tag],w)
        report(s,e,k)
        all_tasks.append(k)
    assert len(all_tasks)==12
    avg={k:np.mean([m[k] for m in all_tasks],axis=0) for k in all_tasks[0]}
    report('all','mean',avg)
    df=pd.DataFrame(out)
    df.to_csv(OUT/'effects.tsv',sep='\t',index=False)
    paired=[]
    for b in ['single','Q','QS']:
        for tag in TAGS:
            for i,m in enumerate(['AUROC','AP']):
                paired.append(dict(structure=b,learner=tag,metric=m,
                                   **ci(avg[b,'M',tag][:,i]-avg[b,'V8',tag][:,i],'measured_minus_predicted')))
    pd.DataFrame(paired).to_csv(OUT/'paired.tsv',sep='\t',index=False)
    print(df.query("setting=='all' and source in ['V8','M'] and structure!='single' and metric=='AUROC'").pivot_table(index='learner',columns=['structure','source'],values='gain').round(5).to_string(),flush=True)
    print(df.query("setting=='all' and structure=='QS' and metric=='AUROC'").pivot_table(index='learner',columns='source',values='gain').round(4).to_string())
if __name__=='__main__':main()

