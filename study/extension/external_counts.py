"""Rebuild GSE296254 readouts from the public count matrix and GEO metadata.
Use the figures environment for pandas, openpyxl and RDKit.
"""
import argparse,hashlib,os,gzip,re
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem,rdBase
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--raw',type=Path,required=True)
a=p.parse_args()
root=a.archive
d=a.out/'transfer'
d.mkdir(exist_ok=True,parents=True)
inp=d/'inputs'
counts=a.raw/'GSE296254_tox21-counts-1.tsv.gz'
metadata=a.raw/'GSE296254_metadata_original.xlsx'
for file,digest in [(counts,'db132ba69791ef2f35dd82fc8732e49f0615bd8cb0f160a22fa64cc6800da57c'),
                    (metadata,'c3cd7a5a57a0d951cea1f85c8f9271ac506d0bb4b4c366539a8a5c85217c68f4')]:
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
x=pd.read_excel(metadata,sheet_name='Metadata',header=None)
k=x.index[x.iloc[:,0].eq('*library name')].item()
x.columns=x.iloc[k].tolist()
x=x.loc[x['*library strategy'].eq('RNA-Seq')].copy()
x=x[['*library name','description','treatment','batch','**cell line']].reset_index(drop=True)
x.columns=['sample','description','treatment','batch','cell']
assert len(x)==8598 and x['sample'].is_unique and x.cell.eq('HepaRG').all()
x[['dose','compound_id']]=x.description.str.extract(r' ([\d.eE+-]+)uM \| (DTXSID\d+)$')
x['dose']=x.dose.astype(float)
x['plate_group']=x.batch.str.extract(r'plategroup:(\d+)')[0].astype(int)
x['culture']=x.batch.str.extract(r'culture:(\S+)')[0]
x['plate']=x['sample'].str.split('_').str[0]
assert not x.isna().any().any()
assert x.groupby(['plate_group','culture']).plate.nunique().eq(1).all()
x=x.set_index('sample')
s=pd.read_table(inp/'structures.tsv').set_index('compound_id')
assert s.index.is_unique
with rdBase.BlockLogs():
    for rec in s.dropna(subset=['smiles']).itertuples():
        mol=Chem.MolFromSmiles(rec.smiles)
        assert mol and Chem.MolToInchiKey(mol).split('-')[0]==rec.compound_structure_key
x['parent_key']=s.compound_structure_key.reindex(x.compound_id).values
with gzip.open(counts,'rt') as f:
    labels=f.readline().rstrip().split('\t')[3:]
    assert len(set(labels))==len(labels)==len(x) and set(labels)==set(x.index)
    x=x.loc[labels]
    rows={}
    tot=np.zeros(len(labels),np.int64)
    det=np.zeros(len(labels),np.int32)
    for nr,line in enumerate(f,1):
        entrez,probe,gene,r=line.rstrip().split('\t',3)
        v=np.fromstring(r,dtype=np.int32,sep='\t')
        assert len(v)==len(labels) and v.min()>=0
        tot+=v
        det+=v>0
        if gene and not re.search(r'[|;,/]',gene):
            if gene in rows:rows[gene]+=v
            else:rows[gene]=v
genes=pd.Index(sorted(rows))
print('Probes',nr,'genes',len(genes),'libraries',len(labels))
assert nr==17189 and len(genes)==15643
m=np.stack([rows.pop(g) for g in genes])
x['total_counts']=tot
x['detected']=det
x['valid']=(tot>=100000)&(det>=5000)
assert x.valid.all()
ctrl=x.treatment.eq('vehicle control').to_numpy() & x.valid.to_numpy()
assert ctrl.sum()==118
ids=np.flatnonzero(np.min(m[:,ctrl],axis=1)>0)
assert len(ids)==9408
gmean=np.exp(np.log(m[ids][:,ctrl].astype(float)).mean(1))
sf=np.concatenate([np.median(m[np.ix_(ids,ix)]/gmean[:,None],axis=0) for ix in np.array_split(np.arange(len(labels)),36)])
assert np.isfinite(sf).all() and sf.min()>0
x['size_factor']=sf
x.to_csv(d/'libraries.tsv',sep='\t')
control={plate:np.flatnonzero(x.plate.eq(plate)&ctrl) for plate in np.unique(x.plate)}
assert len(control)==24 and min(map(len,control.values()))>=2
req=pd.read_table(root/'raw/external_HepaRG.tsv',float_precision='round_trip')
assert len(req)==996
q=x.loc[x.treatment.eq('test sample')&x.valid&x.parent_key.notna()].copy()
q['i']=x.index.get_indexer(q.index)
q=q.reset_index()
group=['parent_key','plate_group','dose']
u=q.groupby(group).agg(n=('culture','size'),n_cultures=('culture','nunique')).reset_index()
u=u[u.n_cultures.ge(2)].copy()
u['order']=u.groupby(group[:2]).dose.rank(ascending=False,method='dense')
u=u.loc[u.order.le(3)].sort_values(group)
assert np.array_equal(u.parent_key,req.parent_key) and np.array_equal(u.plate_group,req.plate_group)
assert np.array_equal(u.n,req.n) and np.array_equal(u.n_cultures,req.n_cultures)
assert np.allclose(u.dose,req.dose_uM,atol=1e-10,rtol=0)
assert np.array_equal(10-2*u.order,req.dose_level)
# Same set of wells at every representation. Use the deposited sample column order.
use=q.merge(u[group+['order']],on=group,validate='many_to_one').sort_values('i')
assert len(use)==req.n.sum()
req_ix=pd.MultiIndex.from_frame(u[group]).get_indexer(pd.MultiIndex.from_frame(use[group]))
assert req_ix.min()>=0
parents=pd.Index(sorted(req.parent_key.unique()))
assert len(parents)==310
grp=parents.get_indexer(req.parent_key)*3+req.dose_level.to_numpy()//2-2
assert np.unique(grp).size==930
def reduce_requests(vals):
    out=np.zeros((930,vals.shape[1]),float)
    np.add.at(out,grp,vals)
    return (out/np.bincount(grp)[:,None]).reshape(310,3,-1).astype('f4')
def response(idx):
    assert idx.min()>=0
    z=np.log2((m[idx].T/sf[:,None]).astype('f4')+0.5)
    mean={p:z[t].mean(axis=0) for p,t in control.items()}
    val=z[use.i]-np.stack([mean[p] for p in use.plate])
    out=np.zeros((len(u),len(idx)),float)
    np.add.at(out,req_ix,val)
    out/=req.n.values[:,None]
    return out,reduce_requests(out)
gene_map=pd.read_table(inp/'gene_mapping.tsv')
lm=pd.read_table(root/'study/analysis/rna/landmark_map.tsv')
assert np.array_equal(lm.gene_symbol,gene_map.gene_symbol)
h=gene_map.loc[gene_map.present&lm.both_observed].copy()
assert len(h)==835
ix=genes.get_indexer(h.observed_gene_symbol)
assert ix.min()>=0 and len(np.unique(ix))==835
rr,mm=response(ix)
np.savez_compressed(d/'M.npz',ids=parents.to_numpy(str),genes=h.gene_symbol.to_numpy(str),delta=mm,rows=rr.astype('f4'))
wide=pd.read_table(root/'study/analysis/rna/common_genes.tsv')
keep=wide.symbol[wide.symbol.isin(genes)]
ix=genes.get_indexer(keep)
ww=np.concatenate([response(j)[1] for j in np.array_split(ix,24)],axis=-1)
assert np.isfinite(ww).all()
np.savez_compressed(d/'exact_symbols.npz',ids=parents.to_numpy(str),genes=keep.to_numpy(str),delta=ww)
dose=np.exp(reduce_requests(np.log(req.dose_uM.values[:,None])).squeeze(2))
pd.DataFrame(dose,index=parents,columns=['low','mid','high']).rename_axis('parent_key').to_csv(d/'doses.tsv',sep='\t')
print('Source QC, controls, tests and dose mapping verified.',len(x),len(control),len(q),len(use),len(req))
print('Common landmarks',mm.shape,'common exact symbols',ww.shape)
