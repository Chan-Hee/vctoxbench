"""Apply five response models to GSE296254 using the original training folds.

This optional step runs with the model-specific environments and original
training caches. Before writing a new response, a refit must reproduce the
existing held-out prediction. No treated target-study input is required.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

source = Path(os.environ['W'])
output = Path(os.environ['XF'])
sys.path.insert(0, str(source / 'src'))
import rna_train as r
import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

request = source/'raw/external_HepaRG.tsv'
table = pd.read_table(request)
rows = table.drop_duplicates('parent_key', keep='first').sort_values('parent_key')
ids = rows.parent_key.to_numpy(str)
n = len(rows)
assert n == 310 and table.groupby('parent_key').smiles.nunique().eq(1).all()
assert table.exposure_h.eq(24).all()
dose = table.groupby(['parent_key','dose_level']).dose_uM.apply(
    lambda g: np.exp(np.log(g).mean())).unstack().loc[ids,[4,6,8]].to_numpy('f4')
assert np.isfinite(dose).all() and (np.diff(dose,axis=1) > 0).all()


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def make_graph(d):
    import gene_model as ce
    ce.RDLogger.DisableLog('rdApp.*')
    mols = [Chem.MolFromSmiles(s) for s in rows.smiles]
    length = max(90, max(m.GetNumAtoms() for m in mols))
    mask = np.zeros((n,length),bool)
    atoms = np.zeros((n,length,62),np.uint8)
    edges = np.zeros((n,length,6),np.uint8)
    adj = np.zeros((n,length,length),np.uint8)
    for i, mol in enumerate(mols):
        mask[i,:mol.GetNumAtoms()] = True
        for atom in mol.GetAtoms():
            atoms[i,atom.GetIdx()] = ce.atom_features(atom)
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            values = np.asarray(ce.bond_features(bond),dtype=np.uint8)
            for src, dst in [(u,v),(v,u)]:
                edges[i,src] += values
                adj[i,src,dst] = 1
    deg = adj.sum(-1)
    assert deg.max() <= 4
    d.mask = r.t(mask,d.dev,torch.bool)
    d.atoms = r.t(atoms,d.dev)
    d.edges = r.t(edges,d.dev)
    d.adj = r.t(adj,d.dev)
    d.degree = r.t(deg,d.dev,torch.long)


def external_data(d):
    q = copy.copy(d)
    q.ctx = np.zeros(n,np.int64)
    q.n = n
    q.dose = dose
    q.z = r.t(dose, d.dev)
    q.c = r.t(q.ctx,d.dev,torch.long)
    q.nc = torch.nn.functional.one_hot(q.c,2).float()
    q.times = np.full(n,24,np.float32)
    q.hours = r.t(q.times,d.dev)
    if d.name in ['LPM','chemCPA']:
        large = (d.name == 'chemCPA')
        encoder = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048 if large else 1024,
                                                           includeChirality=large)
        fp = np.stack([encoder.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in rows.smiles])
        old = r.fp if large else r.prepare_fp()
        match = rows.reset_index(drop=True).reset_index().merge(
            r.f.reset_index(),on=['parent_key','smiles'],validate='1:1',suffixes=('_new','_old'))
        assert len(match) == 167
        np.testing.assert_array_equal(fp[match.index_new],old[match.index_old])
        if large:
            q.mi = torch.arange(n,device=d.dev)
            q.emb = torch.nn.Embedding.from_pretrained(r.t(fp,d.dev),freeze=True)
        else:
            q.x = r.t(fp,d.dev)
    elif d.name == 'ExPO':
        with np.load(output/'ExPO_external.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            q.x = r.t(z['features'],d.dev)
    elif d.name == 'CellGemma':
        with np.load(output/'CellGemma_external.npz') as z:
            assert z['source_hash'].item() == sha(request)
            np.testing.assert_array_equal(z['ids'],table.parent_key)
            x = z['hidden']
        pos = pd.MultiIndex.from_product([ids,[4,6,8]]).get_indexer(
            pd.MultiIndex.from_frame(table[['parent_key','dose_level']]))
        assert min(pos) >= 0 and len(set(pos)) == 3*n
        z = np.zeros((n*3, *x.shape[1:]), dtype='f8')
        np.add.at(z,pos,x)
        z /= np.bincount(pos)[:,None,None]
        q.cg = dict(hidden=r.t(z.reshape(n,3,*x.shape[1:]),d.dev))
    elif d.name == 'DeepCE':
        make_graph(q)
    else:
        raise ValueError(d.name)
    return q


def fourier(train, new, rows):
    t = train.times[rows]
    amt = train.dose[rows].astype('f8')
    def design(q):
        time = np.repeat(q.times,3).astype('f8')
        dose = q.dose.ravel().astype('f8')
        log = np.log(dose + 1.e-3)
        tn = (time - t.min()) / (t.max() - t.min())
        dn = (log - np.log(amt.min()+.001)) / (np.log(amt.max()+.001)-np.log(amt.min()+.001))
        features = []
        for k in range(1,17):
            w = 2*np.pi*k
            features.extend([np.sin(w*tn),np.cos(w*tn),np.sin(w*dn),np.cos(w*dn)])
        return np.column_stack([*features,time,log]).reshape(-1,3,66)
    np.testing.assert_allclose(design(train),train.expo.cpu().numpy(),rtol=1e-6,atol=1e-6)
    new.expo = r.t(design(new),new.dev)


def run(name, folds):
    if name == 'DeepCE':
        from gene_model import GraphData, Decoder
        d = GraphData()
    else:
        d = r.Data(name)
    q = external_data(d)
    assert d.n == 2780 and q.n == 310
    for outer in folds:
        tic = time.time()
        path = source/'rna/main'/name/str(outer)/'x'
        selected = json.loads((path/'selection.json').read_text())
        _, tr, te, _ = r.split(d,outer,())
        assert (selected['tr_hash'],selected['te_hash']) == (r.anchors(tr),r.anchors(te))
        assert not selected['perm'] and selected['n_capped'] == 0
        qpred, spred = [], []
        lr = selected['rates'][selected['selected']]
        for j, seed in enumerate(r.seeds):
            e = selected['refit_epochs'][j]
            if name == 'CellGemma':
                d.train_parts(tr)
                net = r.make(d)
                net.load_state_dict(torch.load(path/f'refit_{seed}.pt',map_location='cuda',weights_only=True))
                q.cent = d.cent
            else:
                kw = dict(build=Decoder,epoch0=False) if name == 'DeepCE' else {}
                net, ack = r.learn(d,tr,np.array([],dtype=int),seed,lr,refit=e,**kw)
                assert ack['epoch'] == e and ack['tr_hash'] == selected['tr_hash']
            spred.append(r.infer(net,d,te).cpu().numpy())
            q.prior = d.prior
            if name == 'chemCPA':
                object.__setattr__(net.net, 'drug_embeddings', q.emb)
            if name == 'ExPO':
                fourier(d,q,tr)
            qpred.append(r.infer(net,q,np.arange(n)).cpu().numpy())
            del net
        target = np.mean(qpred,axis=0)
        assert target.shape == (n,3,969) and np.isfinite(target).all()
        with np.load(path/'response.npz') as z:
            np.testing.assert_array_equal(z['te'], te)
            err = (np.mean(spred,axis=0)-z['mean'])
            print(name,outer,'max abs',np.abs(err).max(),'mean abs',np.abs(err).mean(),
                  'seconds',round(time.time()-tic,1),flush=True)
            np.testing.assert_allclose(err, 0, rtol=0,atol=1.e-6)
        np.savez_compressed(output/f'{name}_{outer}.npz',ids=ids,mean=target,dose=dose,seed=r.seeds,
                            epoch=selected['refit_epochs'],max_error=np.abs(err).max(),
                            mean_error=np.abs(err).mean(),source=sha(path/'selection.json'),
                            original=sha(path/'response.npz'),request=sha(request))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name', choices=['chemCPA','ExPO','LPM','DeepCE','CellGemma'])
    ap.add_argument('--folds', nargs='+', type=int, default=range(1,6))
    args = ap.parse_args()
    run(args.name,args.folds)
