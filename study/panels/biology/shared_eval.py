"""Quantify differences between screens and separate stress detection from assay specificity."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.special import logit
from inputs import MODELS,CELLS,R
sys.path.insert(0,str(R.parent))
from inference import Resample,ci,aucs
O=R/'results'
READ=lambda path:pd.read_table(path,float_precision='round_trip',keep_default_na=False)
SRC=['baseline']+MODELS+['V8','M','Whole']
def main():
    keys=['setting','assay','outer','idx']
    data=READ(R.parent/'ranking/input/outer.tsv.gz')
    red=READ(O/'shared_predictions.tsv.gz')
    df=red.merge(data[keys+['parent_key','split_group','y']],on=keys,how='left',validate='one_to_one')
    assert df.notna().all().all() and df.parent_key.nunique()==788
    z=READ(O/'shared_validation.tsv.gz')
    assert len(z)==1920 and not z.duplicated(['setting','assay','outer','inner','source']).any()
    check=z.groupby(['setting','assay','outer','source']).gain.mean().unstack()[MODELS].round(12).idxmax(axis=1)
    assert df.groupby(['setting','assay','outer']).selected.first().equals(check)
    bk=Resample(df.split_group,n=5000,seed=26365)
    rows=[];scores={}
    for ep,t in df.groupby('assay'):
        a=[t[t.setting==c].sort_values('parent_key') for c in CELLS]
        h,f=a
        for key in ['idx','outer','y','parent_key','QS','Q']:assert np.array_equal(h[key],f[key]),key
        w=bk(h.split_group)
        for base in ['Q','QS']:
            for tag in SRC:
                lab=base if tag=='baseline' else base+'_'+tag
                sh,sf=[aucs(u.y,u[lab],w) for u in a]
                if tag=='baseline':bh,bf=sh,sf
                for i,m in enumerate(['AUROC','AP']):
                    rows.append(dict(assay=ep,base=base,source=tag,metric=m,n=len(h),active=h.y.sum(),
                                baseline=bh[0,i],HepaRG=sh[0,i],MCF7=sf[0,i],
                                **ci(sh[:,i]-bh[:,i],'gain_H'),**ci(sf[:,i]-bf[:,i],'gain_F'),
                                **ci(sf[:,i]-sh[:,i],'F_minus_H')))
                scores[ep,base,tag]=(sh,sf)
    ratios=pd.DataFrame(rows)
    old=READ(R.parent/'source_data/Fig5/a.tsv')
    ref=ratios.query("base=='QS' and metric=='AUROC' and source in ['M','Whole']").copy()
    ref['arm']=ref.source.map({'M':'QS+M','Whole':'QS+W'})
    chk=ref.merge(old,left_on=['assay','arm'],right_on=['endpoint','arm'],validate='one_to_one')
    assert len(chk)==12
    np.testing.assert_allclose(chk[['HepaRG','MCF7']],chk[['H','F']],rtol=0,atol=1e-12)
    ratios.to_csv(O/'shared_settings.tsv',sep='\t',index=False)
    print(ratios.query("source in ['V8','M'] and base=='QS' and metric=='AUROC'")[['assay','source','gain_H','gain_F','F_minus_H','F_minus_H_lo','F_minus_H_hi']].round(3).to_string(index=False))
    matched=df.query("assay in ['ARE','MMP'] and setting=='MCF7'").pivot(index=['parent_key','idx','split_group','outer'],columns='assay',values='y').dropna().reset_index()
    matched['status']=(matched.ARE*2+matched.MMP).astype(int)
    assert np.array_equal(np.bincount(matched.status),[438,45,38,61])
    bs=Resample(matched.split_group,n=5000,seed=259302)
    tests={'ARE_only_vs_neither':([2,0],2,'ARE'),'MMP_only_vs_neither':([1,0],1,'MMP'),
           'ARE_dual_vs_neither':([3,0],3,'ARE'),'MMP_dual_vs_neither':([3,0],3,'MMP'),
           'ARE_without_dual':([0,1,2],2,'ARE'),'MMP_without_dual':([0,1,2],1,'MMP'),
           'difference_in_ranks':([2,1],2,'rank'),'difference_in_log_odds':([2,1],2,'odds')}
    out=[]
    for cell in CELLS:
        ref=matched.copy()
        for ep in ('ARE','MMP'):
            u=df.query('setting==@cell and assay==@ep').set_index('parent_key').loc[ref.parent_key]
            assert np.array_equal(u.y,ref[ep])
            for tag in SRC:ref[ep+'_'+tag]=u['QS' if tag=='baseline' else 'QS_'+tag].values
        def rank_difference(tag):
            # The assays share the same fold. Divide once to preserve exact ties.
            are = ref.groupby('outer')['ARE_' + tag]
            mmp = ref.groupby('outer')['MMP_' + tag]
            return (are.rank('average') - mmp.rank('average')) / are.transform('size')
        def lodds(col):return logit(ref[col].clip(lower=1e-7,upper=1-1.e-7))
        for tag in SRC:
            ref['rank_'+tag] = rank_difference(tag)
            ref['odds_'+tag]=lodds('ARE_'+tag)-lodds('MMP_'+tag)
        for test,(mask,pos,col) in tests.items():
            t=ref[ref.status.isin(mask)]
            y=t.status.eq(pos).astype(int)
            w=bs(t.split_group)
            scores={k:aucs(y,t[col+'_'+k],w) for k in SRC}
            for k,a in scores.items():
                for i,m in enumerate(['AUROC','AP']):
                    out.append(dict(setting=cell,analysis=test,n=len(t),positive=int(y.sum()),groups=t.split_group.nunique(),
                                    source=k,metric=m,baseline=scores['baseline'][0,i],
                                    **ci(a[:,i],'score'),**ci(a[:,i]-scores['baseline'][:,i],'gain'),
                                    **ci(a[:,i]-scores['V8'][:,i],'vs_selected')))
    out=pd.DataFrame(out)
    old=READ(R.parent/'source_data/Fig5/f.tsv')
    chk=out.query("source=='M' and metric=='AUROC' and setting=='MCF7'").merge(old.query("arm=='QS+M'"),on='analysis',validate='one_to_one')
    assert len(chk)>=3
    np.testing.assert_allclose(chk.gain,chk.change,atol=1e-12,rtol=0)
    out.to_csv(O/'shared_stress.tsv',sep='\t',index=False)
    print(out.query("source in ['V8','M'] and metric=='AUROC' and analysis in ['ARE_only_vs_neither','MMP_only_vs_neither','difference_in_ranks']").loc[:,['setting','analysis','source','baseline','score','gain','gain_lo','gain_hi','vs_selected','vs_selected_lo','vs_selected_hi']].round(4).to_string(index=False))
if __name__=='__main__':main()

