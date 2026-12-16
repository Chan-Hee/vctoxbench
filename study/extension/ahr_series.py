"""Separate strength of expression, discrimination and choice of reference using matched compounds.
The level-specific analysis displays all eight concentrations without optimizing any level.
"""
from metrics import *
from scipy.stats import spearmanr
data=Data(parse(__doc__))
v=read(data.stats/'ahr_location_cases.tsv')
series=read(data.stats/'ahr_location_series.tsv')
paired=[]
traces=[]
support=[]
for sub,keep in [('three',v),('eight',v[v.strictly_increasing.notna()])]:
    q=keep[keep.parent_key.duplicated(keep=False)].copy().sort_values(['context','parent_key'])
    assert q.groupby('parent_key').y.nunique().eq(1).all()
    h,f=[q[q.context==c].copy().set_index('parent_key') for c in CELLS]
    assert h.index.equals(f.index) and h.split_group.equals(f.split_group)
    w=Bootstrap([h],seed=720311)(h)
    scores=['low','middle','high','original','any_increase','targets_high','target_increase','adjusted_diff','cpm_diff']
    if sub=='eight':
        for c,frame in zip(CELLS,[h,f]):
            t=series[series.context==c]
            for j in range(1,9):
                s=t[t.dose_level==j].set_index('parent_key').loc[frame.index]
                frame['L'+str(j)]=s.value
                assert s.y.equals(frame.y)
                for y in [0,1]:
                    ix=np.flatnonzero(s.y==y)
                    med=np.median(s.value.to_numpy()[ix])
                    trace=np.quantile(s.value.to_numpy()[ix],[.25,.75])
                    means=w[:,ix]@s.value.to_numpy()[ix]/w[:,ix].sum(1)
                    traces.append(dict(context=c,level=j,y=y,n=len(ix),median_uM=s.dose.median(),minimum_uM=s.dose.min(),maximum_uM=s.dose.max(),
                        median=med,q25=trace[0],q75=trace[1],**ci(means,'mean')))
            for j,k in zip([4,6,8],scores[:3]):
                assert abs(frame[k]-frame['L'+str(j)]).max()<1e-5
        scores+=['L'+str(j) for j in range(1,9)]
    v1,v2=stats(h,scores,w),stats(f,scores,w)
    for k in scores:
        dy=h[k].to_numpy()-f[k].to_numpy()
        for i,method in enumerate(['AUROC','AP']):
            a,u=v1[k][:,i],v2[k][:,i]
            paired.append(dict(subset=sub,metric=method,key=k,**summ(h),**ci(a,'HepaRG'),**ci(u,'MCF7'),**ci(a-u,'difference'),
                          **ci(a-v1['high'][:,i],'H_vs_high'),**ci(u-v2['high'][:,i],'F_vs_high')))
        for c,frame in zip(CELLS,[h,f]):
            for y in [0,1]:
                group=frame[frame.y==y]
                support.append(dict(subset=sub,key=k,context=c,y=y,n=len(group),n_gt_zero=(group[k]>0).sum(),
                                median=group[k].median(),mean=group[k].mean(),increasing=group.strictly_increasing.sum() if sub=='eight' else np.nan))
out=pd.DataFrame(paired)
data.write('ahr_matched',out)
data.write('ahr_trace',traces)
data.write('ahr_support',support)
print(out.query('metric=="AUROC" and ((subset=="three") or (subset=="eight" and key.str.startswith("L")))')[['subset','key','n','positive','HepaRG','MCF7','difference','difference_lo','difference_hi','F_vs_high','F_vs_high_lo','F_vs_high_hi']].round(4).to_string(index=False))

