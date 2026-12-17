"""Reconstruct the Figure 4c bars and percentages from the pairs used in 4a,b."""
import sys, pathlib
import pandas as pd, numpy as np
root=pathlib.Path(sys.argv[1])
pairs=pd.read_table(root/'adjacent.tsv.gz',float_precision="round_trip").query("design=='paired'").copy()
bars=pd.read_table(root/'order_changes.tsv',float_precision="round_trip").query("context=='all' and rule=='adjacent'").set_index('arm')
assert len(pairs)==1306
keys=['context','endpoint']
assert pairs.groupby(keys).ngroups==12
def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
def task_mean(x):return x.groupby([pairs[c] for c in keys]).mean().mean()
assert not (pairs.delta_structure==0).any()
q=pairs.delta_structure>0
print('Data 1,306 opposite-call adjacent pairs; 12 equally weighted tasks')
print('model    correct     new   total   correct/total     net_pp')
for arm in ['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG','eight','measured']:
    s=pairs['delta_'+arm]
    assert not (s==0).any()
    r=s>0
    c=task_mean(~q & r)
    e=task_mean(q & ~r)
    t=task_mean(r!=q)
    close(c+e,t)
    close(c-e,task_mean(r)-task_mean(q))
    close([c,e,t,c/t,c-e],bars.loc[arm,['corrected','spoiled','change','success','net']].values.astype(float))
    print(f'{arm:10s} {c*100:6.3f} {e*100:7.3f} {t*100:7.3f} {100*c/t:12.3f} {100*(c-e):12.3f}')
    if arm in ('eight','measured'):
        assert tuple(round(v*100,1) for v in (t,c/t))=={'eight':(40.3,50.3),'measured':(42.1,63.8)}[arm]
print('PASS')
