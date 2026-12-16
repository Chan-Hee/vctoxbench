"""Encode the external compounds using the identical ChemBERTa weights and tokenizer."""
import os
from pathlib import Path
import sys
import tempfile
import torch
import numpy as np
import pandas as pd
from safetensors.torch import load_file, save_file

source = Path(os.environ['W'])
dest = Path(os.environ['XF'])
sys.path.insert(0, str(source / 'src'))
from expo_setup import expo_cfg, ExPOModel

snap = Path.home()/'.cache/huggingface/hub/models--seyonec--ChemBERTa-zinc-base-v1/snapshots'
torch.manual_seed(20261214)
torch.set_num_threads(1)
config = expo_cfg()
req = pd.read_table(source/'raw/external_HepaRG.tsv')
query = req.drop_duplicates('parent_key', keep='first').sort_values('parent_key')
assert len(query) == 310 and req.groupby('parent_key').smiles.nunique().eq(1).all()
master = pd.read_table(Path(os.environ['MS'])/'analysis/panel/compounds.tsv')
with tempfile.TemporaryDirectory() as folder:
    for sub in ('761d6a18cf99db371e0b43baf3e2d21b3e865a20', 'dc423621097c5803bd6dc0fe57f6c2f6f0de36d6'):
        for file in (snap/sub).iterdir():
            if file.suffix in ['.json','.txt']:
                (Path(folder)/file.name).symlink_to(file.resolve())
    safe = load_file(str(snap/sub/'model.safetensors'), device='cpu')
    raw = torch.load(snap/'761d6a18cf99db371e0b43baf3e2d21b3e865a20/pytorch_model.bin',
                     weights_only=True, map_location='cpu')
    name = 'roberta.embeddings.word_embeddings.weight'
    safe[name] = safe['lm_head.decoder.weight'].clone()
    assert torch.equal(safe[name],raw[name])
    save_file(safe,str(Path(folder)/'model.safetensors'),metadata={'format':'pt'})
    config.chem.pretrained_model_name = folder
    model = ExPOModel(2,66,config,n_genes=969).cuda().eval()
    enc = model.chem_encoder.requires_grad_(False)
    for k in ('pooler.dense.weight','pooler.dense.bias','embeddings.word_embeddings.weight'):
        assert torch.equal(enc.backbone.state_dict()[k].cpu(),raw['roberta.'+k])
    chunks = []
    with torch.inference_mode():
        for start in range(0,len(query),128):
            part = query.smiles.iloc[start:start+128].tolist()
            tokens = enc.tokenizer(part,truncation=False,return_length=True)
            assert max(tokens.length) <= enc.max_length and all(enc.tokenizer.unk_token_id not in x for x in tokens.input_ids)
            chunks.append(enc(part,device=torch.device('cuda')).cpu().numpy())
    x = np.vstack(chunks)
    assert np.isfinite(x).all() and x.shape == (310,768)
intersection = query.reset_index(drop=True).reset_index().merge(
    master.reset_index(),on=['parent_key','smiles'],validate='1:1',suffixes=('_new','_old'))
assert len(intersection) > 0
with np.load(source/'profiles/chembert.npz') as z:
    np.testing.assert_array_equal(z['ids'], master.parent_key)
    v = z['features'][intersection.index_old]
    diff = np.abs(x[intersection.index_new] - v)
    print('Max absolute error on',len(intersection),'shared structures',diff.max())
    assert diff.max() < .00005
np.savez_compressed(dest/'ExPO_external.npz',features=x,ids=query.parent_key.values.astype(str))
