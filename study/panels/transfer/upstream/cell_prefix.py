"""Apply the frozen CellGemma prefix to the additional study without any labels or RNA.

Optional upstream step in the authors' development workspace. W/src hosts the
original extraction routine. XF is an isolated destination. Use the original
HepaRG vehicle reference and the same two prompt positions for each request.
"""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

source = Path(os.environ['W'])
output = Path(os.environ['XF'])
sys.path.insert(0, str(source / 'src'))
import cell_tokens as ct

ct.D = output/'prefix'
ct.ms = ct.D
ct.D.mkdir(parents=True, exist_ok=True)
cache = ct.ms / 'cache_inputs'
cache.mkdir(exist_ok=True)
rows = pd.read_table(source/'raw/external_HepaRG.tsv')
assert rows.shape[0] == 996 and rows.cell.eq('HepaRG').all()
assert rows.dose_level.isin([4,6,8]).all()
mode = 'transfer'
for cell in ('HepaRG','MCF7'):
    rows.loc[rows.cell == cell, ['smiles','dose_uM']].to_csv(
        cache/f'{mode}_{cell}.tsv', sep='\t', index=False)
sys.argv = [sys.argv[0], '--mode', mode, '--batch', '4']
ct.main()
origin = source/'profiles/cell'
audit = json.loads((ct.D/'manifest_transfer.json').read_text())
baseline = json.loads((origin/'manifest_matched.json').read_text())
for key in ('control_hash','genes_sha256'):
    assert audit['HepaRG'][key] == baseline['HepaRG'][key]
all_parts = [load_file(p) for p in sorted((ct.D / mode).glob('*.safetensors'))]
order = torch.cat([d['idx'] for d in all_parts])
perm = torch.argsort(order)
assert torch.equal(order[perm], torch.arange(audit['n_unique']))
hidden = torch.cat([d['hidden'] for d in all_parts])[perm].float()
lookup = pd.read_table(ct.D/'rows_transfer.tsv')
assert len(lookup) == len(rows) and lookup.cell.eq('HepaRG').all()
assert np.array_equal(lookup.request_row, np.arange(len(rows)))
q = hidden[lookup.lookup.to_numpy()]
original = pd.read_table(origin/'rows_matched.tsv').drop_duplicates('prompt_hash')
matches = lookup.reset_index().merge(original, on='prompt_hash', validate='m:1', suffixes=('','_initial'))
old = {}
needed = set(matches.lookup_initial)
for p in sorted((origin / 'matched').glob('*.safetensors')):
    batch = load_file(p)
    for i, j in enumerate(batch['idx'].tolist()):
        if j in needed:
            old[j] = batch['hidden'][i].float()
assert set(old) == needed
if needed:
    similarity = torch.cosine_similarity(torch.stack([old[j] for j in matches.lookup_initial]).flatten(1),
                                         q[matches['index'].to_numpy()].flatten(1))
    print('Overlapping prompts',len(matches),'minimum median cosine',
          float(similarity.min()),float(similarity.median()),flush=True)
    assert float(similarity.min()) > .99
np.savez_compressed(output/'CellGemma_external.npz',
                    source_hash=ct.digest(source/'raw/external_HepaRG.tsv'),
                    hidden=q.numpy(), ids=rows.parent_key.values.astype(str))
print('External query features', q.shape, flush=True)
