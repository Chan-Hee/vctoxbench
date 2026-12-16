"""Reconstruct separate responses from the count replay, and audit the plate ordering."""
from metrics import *
import sys,json
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--counts',required=True,type=Path)
p.add_argument('--reference',type=Path,help='Optional independent copy of the baseline physical replicates')
args=p.parse_args()
data=Data(args)
os.environ.update(MS=str(args.counts.resolve()/'study'),PR=str(data.root/'upstream'),DD=str(data.root/'design'))
sys.path.insert(0,str(data.root/'src'))
import replicate as rep
rep.W=data.out
meta=[]
checks=[]
for c in CELLS:
    rep.recover(c)
    f=data.out/f'profiles/replicates/{c}.npz'
    strict=data.strict(c)
    ii=data.index[strict]
    p=read(data.root/f'study/cache_rna/{c}/profiles.tsv')
    k=read(data.root/f'study/cache_inputs/matched_{c}.tsv')
    keys=['parent_key','cell','epa_sample_id','dose_level','dose_uM','exposure_h']
    m=k[keys].merge(p,on=keys,how='left',validate='one_to_one').query('parent_key in @ii')
    assert m.groupby('parent_key').size().eq(3).all() and len(m)==3*len(ii)
    rec=[]
    for row in m.itertuples():
        for n,(plate,culture,sample) in enumerate(sorted(zip(row.plate_ids.split(';'),row.culture_ids.split(';'),row.sample_ids.split(';')))):
            rec.append(dict(context=c,parent_key=row.parent_key,stock=row.epa_sample_id,level=row.dose_level,
                            dose_uM=row.dose_uM,group=row.pg_id,plate=plate,culture=culture,sample=sample,position=n+1))
    df=pd.DataFrame(rec)
    assert df['sample'].is_unique and len(df)==9*len(ii)
    assert df.groupby(['parent_key','position']).plate.nunique().eq(1).all()
    assert df.groupby(['group','position']).plate.nunique().eq(1).all()
    assert df.groupby('plate').position.nunique().eq(1).all()
    assert df.groupby('culture').position.nunique().eq(1).all()
    assert df.groupby('plate').group.nunique().eq(1).all()
    meta.append(df)
    with np.load(f) as obs,np.load(data.root/f'study/cache_inputs/{c}.npz') as avg:
        loc=pd.Index(obs['ids']).get_indexer(ii)
        ix=pd.Index(avg['ids']).get_indexer(ii)
        assert loc.min()>=0 and ix.min()>=0 and np.all(obs['stock_n'][loc]==1)
        assert np.array_equal(obs['genes'],avg['genes'])
        err=np.abs(obs['delta'][loc].mean(axis=2)-avg['delta'][ix]).max()
        assert err<1e-5
        if args.reference:
            with np.load(args.reference/f'{c}.npz') as old:
                for field in old.files:
                    assert np.array_equal(obs[field],old[field]),(c,field)
        checks.append(dict(context=c,n_parents=len(ii),libraries=len(df),plate_groups=df.group.nunique(),
                           plates=df.plate.nunique(),culture_ids=df.culture.nunique(),shared_plates=0,
                           shared_culture_ids=0,max_deviation=float(err)))
data.write('culture_design',pd.concat(meta).sort_values(['context','parent_key','level','position']))
data.write('culture_check',checks)
print(pd.DataFrame(checks).to_string(index=False))
