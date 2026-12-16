"""Audit the count-derived series and the external projections.
Optional --original checks the aligned matrices against the research working records.
"""
from metrics import *
import json
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--original',type=Path)
p.add_argument('--counts',type=Path)
cfg=p.parse_args()
data=Data(cfg)
out=cfg.out/'transfer'
summary={}
rows=[]
for f in [out/'M.npz',out/'profiles/external/PR.npz',out/'profiles/external/LDM.npz',out/'exact_symbols.npz']:
    original=cfg.original/'external'/f.name if cfg.original and f.name!='exact_symbols.npz' else None
    if original:old=np.load(original)
    with np.load(f) as z:
        for col in z.files:
            arr=np.ascontiguousarray(z[col])
            if original:
                assert np.array_equal(z[col],old[col]),(f,col)
                assert old[col].dtype==z[col].dtype
            if arr.dtype.kind=='f':assert np.isfinite(arr).all()
            rows.append(dict(matrix=f.stem,field=col,entries=z[col].size,dimensions=' x '.join(map(str,z[col].shape)) or 'scalar',
                 contents_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),original_array_equal=True if original else None))
    if original:old.close()
if cfg.counts:
    libs=read(out/'libraries.tsv')
    all_names=set(libs['sample'])
    summary['GSE296254']=len(all_names)
    assert len(all_names)==len(libs)
    for c in CELLS:
        s=read(cfg.counts/f'study/cache_rna/{c}/libraries.tsv')
        assert s.sample_id.is_unique
        summary[c+'_samples']=len(s)
        summary[c+'_overlap']=len(all_names & set(s.sample_id))
        assert summary[c+'_overlap']==0
        all_names.update(s.sample_id)
ex=read(data.root/'validation/transfer/eligibility.tsv')
summary['external_label_pool']=len(ex)
summary['external_clusters']=int(ex.cluster.nunique())
summary['exact_smiles']=int(ex.exact.sum())
summary['also_screening']=int(ex.screening.sum())
summary['overlap_train_scaffolds']=len(set(ex.split_group)&set(data.panel.loc[data.eligible.either==1,'split_group']))
assert summary['overlap_train_scaffolds']==0
err=[]
for f in sorted((out/'graph').glob('*.npz')):
    with np.load(f) as z:
        assert np.array_equal(z['ix'],ex.pos.values) and z['pred'].shape==(3,93)
        err.extend(z['error'].tolist())
summary['graph_seed_fits']=len(err)
assert len(err)==45 and max(err)<=1.e-6
summary['graph_max_source_test_deviation']=max(err)
assign=read(data.stats/'independent_scores_wide.tsv')
for e in ['ARE','MMP']:
    ref=pd.read_table(data.root/f'validation/transfer/{e}.tsv',index_col=0,float_precision='round_trip')
    x=assign.loc[assign.endpoint==e].set_index('parent_key')
    assert x.index.equals(ref.index)
    cols=sorted((set(x)&set(ref))-{'split_group'})
    assert 'Q+HM' in cols and 'Q+HV' in cols
    assert np.array_equal(x.split_group,ref.split_group)
    err=float((x[cols]-ref[cols]).abs().max().max())
    summary[e+'_max_deviation']=err
    summary[e+'_n']=len(x)
    summary[e+'_common_fields']=cols
    assert err<1.e-10
summary['unique_test_parents']=int(assign.parent_key.nunique())
summary['unique_test_groups']=int(assign.split_group.nunique())
summary['original_unique_test_parents']=int(assign.loc[assign.endpoint!='p53','parent_key'].nunique())
data.write('external_matrices',rows)
(data.out/'series_validation.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=1))
