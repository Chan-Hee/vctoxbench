"""Reconstruct the descriptive validation and test comparison from v1.10 score tables.

Usage: python selection_check.py /path/to/VCtoxBench /path/to/new_output_dir
Standard library only. No model fitting, new choices, or treatment of folds as replicates.
"""
import csv,gzip,sys
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from statistics import mean
from itertools import groupby

def read(file):
    with (gzip.open if file.name.endswith('.gz') else open)(file,'rt',encoding='utf-8') as a:
        yield from csv.DictReader(a,delimiter='\t')

def key(r):return r['setting'],r['assay'],int(r['outer'])
def auroc(rows,c):
    # Half credit for tied active and inactive scores.
    ordered=sorted((float(r[c]),int(r['y'])) for r in rows)
    wins=neg=pos=0
    for _,block in groupby(ordered,lambda k:k[0]):
        b=Counter(k[1] for k in block)
        wins+=b[1]*(2*neg+b[0])
        neg+=b[0];pos+=b[1]
    assert neg+pos==len(rows) and neg*pos>0
    return F(wins,2*pos*neg)

def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    models=['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
    validation=defaultdict(dict);bytask=defaultdict(list);byfold=defaultdict(list)
    for r in read(src/'figures/Fig2/b_validation.tsv'):
        n=int(r['active'])*(int(r['n_valid'])-int(r['active']))
        exact=[]
        for v in ('q_auc','combined_auc'):
            num=round(float(r[v])*2*n)
            a=F(num,2*n)
            assert abs(float(a)-float(r[v]))<1e-12
            exact.append(a)
        unit=(key(r),r['method']);j=int(r['inner'])
        assert j not in validation[unit]
        validation[unit][j]=exact[1]-exact[0]
    assert len(validation)==480 and all(set(b)=={1,2,3,4}for b in validation.values())
    for r in read(src/'data/scores.tsv.gz'):
        byfold[key(r)].append(r)
        bytask[key(r)[:2]].append(r)
    assert len(byfold)==60 and len(bytask)==12 and sum(map(len,byfold.values()))==11097
    records=[]
    for r in read(src/'figures/Fig2/b_selection.tsv'):
        unit=key(r)
        inner={m:mean(validation[unit,m].values()) for m in models}
        chosen=max(models,key=lambda m:round(float(inner[m]),12))
        v=inner[chosen]
        assert chosen==r['selected'] and abs(float(v)-float(r['inner_gain']))<1e-12
        rows=byfold[unit]
        assert all(t['selected']==chosen and t['Q_'+chosen]==t['Q_V8'] for t in rows)
        d=auroc(rows,'Q_V8')-auroc(rows,'Q')
        records.append((*unit,chosen,float(v),len(rows),float(d),int(v>0),int(d>0)))
    assert len({x[:3] for x in records})==len(records)==60
    cross=Counter(('+' if x[4]>0 else '0' if x[4]==0 else '-', '+' if x[6]>0 else '0' if x[6]==0 else '-') for x in records)
    print('Validation, corresponding outer test signs',cross)
    print('Winners',Counter(x[3]for x in records))
    assert sum(x[7]for x in records)==58 and cross['+','+']==29 and cross['+','-']==28 and cross['+','0']==1
    with (out/'selection_by_fold.tsv').open('w') as a:
        w=csv.writer(a,delimiter='\t',lineterminator='\n')
        w.writerow('setting assay outer selected validation_gain test_n test_gain validation_positive test_positive'.split())
        w.writerows(records)
    for c in ['Q','Q_V8','Q_M','QS','QS_V8','QS_M','QS_full','QS_full_V8','QS_full_M']:
        print(c,'mean of 12 pooled test AUROCs',float(mean(auroc(rr,c) for rr in bytask.values())))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
