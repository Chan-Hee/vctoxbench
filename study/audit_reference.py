"""Check the primary protocol and the supporting experiments from fixed predictions.

For the expanded analyses and the published panels, run audit.py with --sources.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

root=Path(__file__).resolve().parent
b=root/'benchmark'
r=root/'analysis/results'
tasks=['context','endpoint']
def read(file):
    return pd.read_table(file,float_precision='round_trip')
def result(name):
    return read(r/(name+'.tsv'))
def digest(data):
    return hashlib.sha256(data).hexdigest()
def eq(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
def check(label,x,rounded,places):
    assert round(float(x),places)==rounded,(label,x,rounded)
    record[label]=float(x)
def auc(d,k):
    return roc_auc_score(d.y,d[k])
def mean(d,k,fn=roc_auc_score):
    return np.mean([fn(t.y,t[k]) for _,t in d.groupby(tasks)])
def index(t):
    return t.set_index(tasks+['parent_key'],verify_integrity=True).sort_index()
def match(x,y,cols):
    p,q=index(x),index(y)
    assert p.index.equals(q.index)
    for k,j in cols.items():
        eq(p[k],q[j])


def panel():
    f=read(b/'study/analysis/panel/compounds.tsv')
    tier=read(b/'study/analysis/checks/tier_eligibility.tsv')
    assert f.parent_key.is_unique and tier.parent_key.equals(f.parent_key)
    assert len(f)==11459 and f.split_group.nunique()==5391
    assert f.groupby('split_group')[['outer_fold']+['inner_'+str(j) for j in range(1,6)]].nunique().max().max()==1
    for j in range(1,6):
        assert f['inner_'+str(j)].eq(0).equals(f.outer_fold.eq(j))
    assert list(tier[['HepaRG','MCF7','both','either']].sum())==[1159,1621,816,1964]
    complete=f[['LDH','Ames','ARE','MMP','AhR','ERa']].notna()
    assert (tier.both.eq(1)&complete.all(axis=1)).sum()==115
    assert (tier.either.eq(1)&complete.any(axis=1)).sum()==1839
    record.update(panel=len(f),groups=f.split_group.nunique(),shared=int(tier.both.sum()))
    return f,tier

def main_scores(f,tier):
    all_rows=[]
    for (c,e),t in result('dose_scores_verified').groupby(tasks):
        u=c[0] if c=='HepaRG' else 'F'
        for i in range(1,6):
            with np.load(b/'scores/all'/f'{c}_{e}_{i}.npz') as z:
                q=f.loc[z['index'],['parent_key',e,'outer_fold','split_group']].rename(columns={e:'y'})
                assert q.outer_fold.eq(i).all() and tier.loc[q.index,c].eq(1).all()
                q['context'],q['endpoint']=c,e
                for k in ['Q','Q+V','Q+M','QS','QS+V','QS+M','QS+W']:
                    label=k.replace('+W','+Whole').replace('+','+'+u)
                    q[k]=z['pred'][:,list(z['columns']).index(label)]
                all_rows.append(q)
    d=pd.concat(all_rows)
    assert (len(d),d.parent_key.nunique(),d.split_group.nunique())==(11097,1839,1068)
    match(d,result('dose_scores_verified'),{k:k for k in ['Q','Q+V','Q+M','QS','QS+V','QS+M','QS+W','outer_fold','y']})
    match(d,read(b/'stats/primary_probs.tsv'),{'Q':'q','Q+V':'qv','Q+M':'qm','y':'y','outer_fold':'outer_fold'})
    primary=read(b/'stats/primary.tsv')
    ordered=primary.sort_values('p_permutation')
    holm=np.minimum(1,np.maximum.accumulate(ordered.p_permutation.values*np.arange(12,0,-1)))
    eq(holm,ordered.p_holm)
    assert (holm<.05).sum()==1 and tuple(ordered.iloc[0][tasks])==('MCF7','ERa')
    check('smallest_adjusted_p',holm[0],.0192,4)
    for t in primary.itertuples():
        s=d[(d.context==t.context)&(d.endpoint==t.endpoint)]
        assert len(s)==t.n and s.y.sum()==t.positive
        eq([auc(s,'Q'),auc(s,'Q+V')],[t.q_auroc,t.qv_auroc])
    check('single_qsar',mean(d,'Q'),.720,3)
    check('ensemble',mean(d,'QS'),.756,3)
    for a,b0,want in [('Q+V','Q',.002),('Q+M','Q',.032),('QS+V','QS',-.001),('QS+M','QS',.022),('QS+W','QS',.039)]:
        check('auroc_'+a+'_vs_'+b0,mean(d,a)-mean(d,b0),want,3)
    for a,goal in [('QS+M',.069),('QS+W',.117)]:
        check('ap_'+a+'_vs_QS',mean(d,a,average_precision_score)-mean(d,'QS',average_precision_score),goal,3)
    assert all(auc(t,'QS+M')>auc(t,'QS+V') for _,t in d.groupby(tasks))
    return d


def ordered(t,key):
    return t.assign(tiebreak=t.parent_key.map(lambda x:digest(x.encode()))).sort_values(
        [key,'tiebreak'],ascending=[False,True])

def adjacent(f,d):
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,includeChirality=True,fpSize=2048)
    with np.load(b/'study/cache_inputs/chemical.npz') as z:
        assert np.array_equal(z['ids'],f.parent_key)
        matrix=z['morgan']
    fp={}
    for row in f.itertuples():
        mol=Chem.MolFromSmiles(row.smiles)
        v=gen.GetFingerprint(mol)
        bits=np.zeros(2048,np.uint8)
        DataStructs.ConvertToNumpyArray(v,bits)
        assert np.array_equal(matrix[row.Index],bits),row.parent_key
        fp[row.parent_key]=v
    record['fingerprints']=len(fp)
    cases=[]
    for (c,e,i),block in d.groupby(tasks+['outer_fold']):
        s=ordered(block,'QS').reset_index(drop=True)
        for n in range(0,len(s)-1,2):
            if s.loc[n,'y']==s.loc[n+1,'y']:continue
            a,t=(s.loc[n],s.loc[n+1]) if s.loc[n,'y'] else (s.loc[n+1],s.loc[n])
            ca,ct=a.parent_key,t.parent_key
            cases.append([c,e,i,ca,ct,abs(a.QS-t.QS),DataStructs.TanimotoSimilarity(fp[ca],fp[ct]),
                          *[a[k]-t[k] for k in ['QS','QS+V','QS+M']]])
    keys=tasks+['fold','active','inactive']
    diffs=['delta_structure','delta_structure_V','delta_structure_M']
    x=pd.DataFrame(cases,columns=keys+['gap','tanimoto']+diffs)
    assert len(x)==1306 and sum(x.gap<=.01)==1053 and sum(x.tanimoto>=.5)==12
    check('median_gap',x.gap.median(),.0025,4)
    check('median_tanimoto',x.tanimoto.median(),.102,3)
    wins=x[diffs].gt(0)+.5*x[diffs].eq(0)
    means=wins.groupby([x.context,x.endpoint]).mean().mean()
    for key,v in zip(diffs,[52.4,52.0,64.1]):
        check('ordered_pct_'+key,means[key]*100,v,1)
    vc=wins.groupby(diffs[1:]).size()
    assert list(vc)==[241,381,218,466]
    check('measured_minus_predicted_pp',100*(means.iloc[2]-means.iloc[1]),12.1,1)
    record.update(pairs=len(x),above_similarity_cutoff=int((x.tanimoto>=.5).sum()))

def screens(d):
    for name,source,ref,expect in [
            ('paired','primary','QS',[651,653,702,715,103,52,806]),
            ('expanded','broad','QS',[709,699,758,757,95,46,800]),
            ('full','broad','QS_all',[717,704,760,755,103,60,783])]:
        a=result('decisions_'+source)
        a=a[a.reference==ref].copy()
        if name=='paired':
            match(d,a,{k:k for k in ['QS','QS+V','QS+M','QS+W','y','outer_fold']})
        else:
            match(result('dose_scores_broad_verified'),a,{k:k for k in ['QS+V','QS+M','QS+W','y','outer_fold']})
        profile=set()
        counts=np.zeros(6,dtype=int)
        total=0
        rates=[]
        for (cell,assay),s in a.groupby(tasks):
            target=(len(s)+9)//10
            total+=target
            weights={i:Fraction(target*len(t),len(s)) for i,t in s.groupby('outer_fold')}
            slots={i:int(w) for i,w in weights.items()}
            for i in sorted(weights,key=lambda i:(slots[i]-weights[i],i))[:target-sum(slots.values())]:
                slots[i]+=1
            gain=0
            for i,w in s.groupby('outer_fold'):
                n=slots[i]
                u=ordered(w,ref)
                assert u['rank'].tolist()==list(range(1,len(u)+1))
                assert u.slots.eq(n).all()
                band=u.iloc[n//2:n//2+n]
                profile.update((cell,k) for k in band.parent_key)
                assert set(band.index)==set(w.index[w.candidate])
                ranks=[ref,'QS+V','QS+M','QS+W']
                labels=['baseline','predicted','measured','broad_panel']
                active=[]
                for j,key in enumerate(ranks):
                    chosen=pd.concat([u.iloc[:n//2],ordered(band,key).iloc[:n-n//2]])
                    assert set(chosen.index)==set(w.index[w['take_'+labels[j]]])
                    active.append(set(chosen[chosen.y==1].parent_key))
                    counts[j]+=len(active[-1])
                gained=active[2]-active[0]
                lost=active[0]-active[2]
                counts[4:6]+=[len(gained),len(lost)]
                gain+=len(gained)-len(lost)
            rates.append(100*gain/target)
        assert total==1114
        measured=[*map(int,counts),len(profile)]
        assert all(y is None or x==y for x,y in zip(measured,expect)),measured
        record[name+'_screen']=dict(zip(['structure','prediction_paired_labels','measured','broad','in','out','shared'],measured))
        record[name+'_screen']['gain_per_100']=float(np.mean(rates))
        if name=='full':
            check('full_baseline',mean(a,ref),.798,3)
            check('measured_minus_full',mean(a,'QS+M')-mean(a,ref),.0086,4)
            check('full_vs_paired_measured',mean(a,ref)-mean(d,'QS+M'),.020,3)
            check('full_yield_gain',np.mean(rates),3.5,1)
        if name=='paired':check('paired_yield_gain',np.mean(rates),4.5,1)
        if name=='expanded':check('expanded_baseline',mean(a,ref),.792,3)


def all_labels(f):
    d=result('nominal_scores')
    q=result('decisions_broad').query('reference=="QS_all"')
    match(d,q,{'QS_full':'QS_all','outer_fold':'outer_fold','y':'y'})
    assert d.shape[0]==11097
    u=index(d).join(index(q)[['QS+M','QS+W','take_baseline','take_measured','slots']]).reset_index()
    u['stress']=u.endpoint.isin(['ARE','MMP'])
    for sub,key,target in [(True,'stress_endpoints',.030176),(False,'other_assays',-.002190)]:
        block=u[u.stress==sub]
        check('gain_'+key,mean(block,'QS+M')-mean(block,'QS_full'),target,6)
        record['ap_gain_'+key]=mean(block,'QS+M',average_precision_score)-mean(block,'QS_full',average_precision_score)
    check('gain_difference',record['gain_stress_endpoints']-record['gain_other_assays'],.03237,5)
    check('all_label_prediction_auroc',mean(u,'QS_full_V')-mean(u,'QS_full'),.00034,5)
    check('all_label_prediction_ap',mean(u,'QS_full_V',average_precision_score)-mean(u,'QS_full',average_precision_score),.00144,5)
    chosen=[]
    paired=[]
    for (c,e,i),part in u.groupby(tasks+['outer_fold']):
        k=part.slots.unique().item()
        rank=ordered(part,'QS_full').reset_index(drop=True)
        keys=['QS_full','QS_full_V','QS+M','QS+W','QS_full_OneV']
        y=rank.y.to_numpy()
        v=rank[keys].to_numpy()
        for j in range(1,len(rank),2):
            if y[j-1]!=y[j]:
                diff=(v[j]-v[j-1])*(y[j]-y[j-1])
                paired.append([c,e,*np.sign(diff)])
        hit=[]
        for name in keys:
            top=rank.iloc[:k//2]
            new=ordered(rank.iloc[k//2:k//2+k],name).iloc[:k-k//2]
            hit.append(int(top.y.sum()+new.y.sum()))
        for name in ['QS_full_V','QS_full_OneV']:
            hit.append(int(ordered(part,name).iloc[:k].y.sum()))
        chosen.append([c,e,k,*hit])
    p=pd.DataFrame(paired,columns=tasks+keys)
    assert len(p)==1215
    record['paired_full_comparisons']=len(p)
    rates=(1+p.groupby(tasks)[keys].mean().mean())*50
    check('full_adjacent_structural',rates['QS_full'],49.6,1)
    check('full_adjacent_prediction',rates['QS_full_V'],50.1,1)
    check('full_adjacent_measurement',rates['QS+M'],62.4,1)
    check('full_adjacent_difference',rates['QS+M']-rates['QS_full_V'],12.3,1)
    h=pd.DataFrame(chosen,columns=tasks+['K']+keys+['all','all_choose'])
    assert list(h.iloc[:,2:].sum())==[1114,717,716,760,755,716,715,716]
    record['full_label_yield']={k:int(v) for k,v in h.iloc[:,2:].sum().items()}
    y=h.groupby(tasks)[['K']+keys].sum()
    record['prediction_gain_per100']=float(((y.QS_full_V-y.QS_full)/y.K*100).mean())
    for name,n,calls,unique in [('baseline',717,522,362),('measured',760,567,385)]:
        a=u[u['take_'+name]&u.y.eq(1)]
        assert (len(a),len(a[['parent_key','endpoint']].drop_duplicates()),a.parent_key.nunique())==(n,calls,unique)
        record['distinct_active_'+name]=dict(tests=n,parent_assay=calls,parents=unique)
    changes=u[u.y.eq(1)&(u.take_measured!=u.take_baseline)].copy()
    changes['delta']=changes.take_measured.astype(int)*2-1
    by=changes.groupby('endpoint').delta.sum()
    assert by.to_dict()=={'ARE':15,'MMP':14,'LDH':3,'AhR':5,'ERa':5,'Ames':1}
    record['net_by_assay']=by.to_dict()
    ss=changes[changes.stress]
    assert ss.delta.sum()==29
    ref=f.set_index('parent_key')
    other=[ref.loc[t.parent_key,('ARE' if t.endpoint=='MMP' else 'MMP')] for t in ss.itertuples()]
    observed=pd.crosstab(pd.Series(other).fillna(-1),ss.delta.reset_index(drop=True))
    assert observed.values.tolist()==[[5,23],[5,11],[18,23]]
    z=result('nominal_checks')
    assert z.queries.sum()==21952 and z.iloc[:,3:].to_numpy().max()<2e-7
    record['unprofiled_score_check']=dict(queries=int(z.queries.sum()),scores=11,max_abs=float(z.iloc[:,3:].to_numpy().max()))



def mechanism(f,tier):
    s=f.loc[tier.both.eq(1)].dropna(subset=['ARE','MMP'])
    counts=(s.ARE+2*s.MMP).value_counts().sort_index()
    assert list(counts)==[438,38,45,61]
    with np.load(b/'validation/signatures_MCF7_500.npz') as z:
        raw=pd.DataFrame(z['D_Whole'][:,2,:].astype(float),index=z['index'],columns=z['names']).loc[s.index]
    base=raw.loc[(s.ARE+s.MMP)==0].mean()
    sd=raw.std(ddof=1)
    rho=[]
    for cond,panel0 in [('all','5/d'),('single','5/e')]:
        z={}
        for marker in ['ARE','MMP']:
            pick=s[marker].eq(1)
            if cond=='single':pick&=s.ARE.ne(s.MMP)
            z[marker]=(raw[pick].mean()-base)/sd
        x=spearmanr(z['ARE'],z['MMP']).statistic
        check('stress_'+cond,x,.960 if cond=='all' else .488,3)
        rho.append(x)
    check('stress_difference',rho[1]-rho[0],-.473,3)
    a=result('ahr_cases')
    a=a[(a.context=='HepaRG')&a.common&a.complete]
    assert len(a)==679 and a.y.sum()==103
    v=(a.high-a.low)>0
    assert v[a.y==1].sum()==103 and v[a.y==0].sum()==560
    check('any_increase',roc_auc_score(a.y,v),.514,3)
    check('size_of_increase',roc_auc_score(a.y,a.high-a.low),.778,3)
    d=result('ahr_location_series')
    tab=d.pivot(index='parent_key',columns=['context','dose_level'],values='value').dropna()
    eligible=set(tab.index)
    assert len(eligible)==582 and tab.shape[1]==16
    record['overlap_of_two_582_sets']=len(eligible&set(s.parent_key))
    assert record['overlap_of_two_582_sets']==434
    y=f.set_index('parent_key').loc[tab.index,'AhR']
    assert y.sum()==93
    vals={}
    for c in ['HepaRG','MCF7']:
        arr=[roc_auc_score(y,tab[c,i]) for i in range(1,9)]
        vals[c]=arr[-1]-arr[5]
        record['ahr_auroc_'+c]=arr
    check('ahr_difference_in_changes',vals['HepaRG']-vals['MCF7'],.156,3)

def controls():
    a=result('placement')
    assert len(a)==117 and a.mc_error.max()<.015
    t=a[(a.design=='Full')&(a.arm=='M')&(a.context=='all')].iloc[0]
    check('matched_random_expected_hits',t.random_hits,742.86,2)
    check('matched_placement',t.placement,1.46,2)
    extra=result('decisions_extended')
    assert (len(extra),extra.parent_key.nunique(),extra.y.sum())==(18920,1801,1013)
    check('extra_assays',mean(extra,'QS+M')-mean(extra,'QS'),.027,3)
    check('extra_predicted',mean(extra,'QS+V')-mean(extra,'QS'),-.002,3)
    d=extra.loc[~extra.endpoint.isin(['p53','HSE'])]
    check('no_pilot',mean(d,'QS+M')-mean(d,'QS'),.008,3)
    check('no_pilot_ap',mean(d,'QS+M',average_precision_score)-mean(d,'QS',average_precision_score),.034,3)
    d=result('summary_plate_scores')
    assert len(d)==10207 and d.parent_key.nunique()==1745
    check('plate_held',mean(d,'QS+M_held')-mean(d,'QS_held'),.016,3)
    k='QS+Sim+Magnitude_held'
    check('two_summaries',mean(d,k)-mean(d,'QS_held'),.027,3)
    check('conditional_on_summaries',mean(d,'QS+Sim+Magnitude+M_held')-mean(d,k),.0025,4)
    check('conditional_ap',mean(d,'QS+Sim+Magnitude+M_held',average_precision_score)-mean(d,k,average_precision_score),.013,3)
    z=result('independent_scores_wide')
    assert z.parent_key.nunique()==86 and z.split_group.nunique()==84
    assert z.groupby('endpoint').size().to_dict()=={'ARE':59,'MMP':59,'p53':73}
    p=z[z.endpoint=='p53']
    assert p.y.sum()==11
    check('external_p53',auc(p,'QS+HW')-auc(p,'QS'),.136,3)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    a=parser.parse_args()
    if sys.flags.optimize:parser.error('Keep Python assertions enabled.')
    record={}
    f,tier=panel()
    d=main_scores(f,tier)
    adjacent(f,d)
    screens(d)
    all_labels(f)
    mechanism(f,tier)
    controls()
    print(json.dumps(record,indent=2,sort_keys=True))

