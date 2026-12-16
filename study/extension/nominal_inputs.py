"""Construct the four standardized exposure matrices. Optional CUDA generation uses local models."""
import sys,os,hashlib,argparse
from pathlib import Path
import pandas as pd
import numpy as np
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--archive',type=Path,required=True)
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--profiles',type=Path,help='Directory with main/screening_*.npz')
ap.add_argument('--models',type=Path,help='Folder of pretrained models in the layout of benchmark/UPSTREAM.md')
a=ap.parse_args()
root=a.archive.resolve()
out=a.out.resolve()
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root/'src'))
os.environ.update(MS=str(root/'study'),DD=str(root/'design'),PR=str(root/'upstream'))
if a.models:
    assert not a.profiles
    context=out/'providers'
    context.mkdir(exist_ok=True)
    if not (context/'models').exists():(context/'models').symlink_to(a.models.resolve(),target_is_directory=True)
    assert (context/'models').resolve()==a.models.resolve()
    os.environ['PR']=str(context)
    import frozen
    frozen.W=out
    (out/'profiles').mkdir(exist_ok=True)
    identifiers,pr,ldm=frozen.embeddings()
    for cell in ('HepaRG','MCF7'):
        for model,features in [('PRnet',pr),('Perturbed-GE-LDM',ldm)]:
            frozen.predict(cell,'screening',model,identifiers,features,variant='main')
    a.profiles=out/'profiles'
assert a.profiles
import matrices as mats
mats.root=a.profiles.resolve()
path=out/'nominal'
path.mkdir(exist_ok=True)
rows=[]
for cell,label in mats.short.items():
    requests=pd.read_table(root/f'study/cache_inputs/screening_{cell}.tsv',float_precision='round_trip')
    assert requests.parent_key.nunique()==11220 and len(requests)==33660
    assert requests.epa_sample_id.eq('grid').all()
    assert requests.groupby('dose_level').dose_uM.nunique().eq(1).all()
    for k in ('PR','LDM'):
        name='S'+label+k
        idx,d=mats.gen('screening',cell,k)
        assert d.shape==(11220,3,969)
        values=np.concatenate([mats.ranked_delta(x).mean(1) for x in np.array_split(d,15)])
        assert values.shape==(11220,969) and np.isfinite(values).all() and values.dtype==np.float32
        # Store original float32 values with a per-matrix dictionary. No quantization.
        unique,keys=np.unique(values,return_inverse=True)
        assert len(unique)<65536
        packed=keys.reshape(values.shape).astype('uint16')
        assert np.array_equal(values,unique[packed])
        np.savez_compressed(path/(name+'.npz'),index=idx,palette=unique,lookup=packed)
        fn=mats.root/'main'/f'screening_{cell}_{mats.fixed[k]}.npz'
        rows.append(dict(matrix=name,context=cell,model=mats.fixed[k],parents=len(idx),genes=values.shape[1],
                         levels=d.shape[1],request_sha256=mats.sha(root/f'study/cache_inputs/screening_{cell}.tsv'),
                         response_sha256=hashlib.sha256(d.tobytes()).hexdigest(),
                         matrix_sha256=hashlib.sha256(values.tobytes()).hexdigest()))
        print(name,len(unique),rows[-1]['matrix_sha256'],flush=True)
pd.DataFrame(rows).to_csv(path/'inputs.tsv',sep='\t',index=False)

