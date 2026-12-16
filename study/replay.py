"""Offline entry points for the published edition. See README.md for inputs and environments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'benchmark'
REF=ROOT/'analysis'
CODE=ROOT/'extension'
PUB=ROOT/'publication'
def sha(path):
    dig=hashlib.sha256()
    with path.open('rb') as src:
        for seg in iter(lambda:src.read(2**20),b''):
            dig.update(seg)
    return dig.hexdigest()
def verify():
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        digest,name=line.split('  ',1)
        f=(ROOT/name).resolve()
        if not f.is_relative_to(ROOT) or not f.is_file() or sha(f)!=digest:
            raise ValueError("Input missing or changed: "+name)
    print(f'Archive verified ({len(lines):,} files).',flush=True)

def equal_table(path,source):
    import pandas as pd
    if sha(path)==sha(source):
        return 'sha256'
    def read(f):
        return pd.read_table(f,float_precision="round_trip",keep_default_na=False,na_values=[""])
    a,b=read(path),read(source)
    if path.name=='external_matrices.tsv':
        # This column documents access to the optional earlier matrix archive.
        for t in (a,b):
            t.drop(columns=['original_array_equal'],inplace=True,errors='ignore')
    pd.testing.assert_frame_equal(a,b,rtol=1e-10,atol=1e-10,check_dtype=False,check_exact=False,obj=path.name)
    return 'values'
def compare_scores(out):
    import numpy as np
    files=sorted((out/'scores').glob('*.npz'))
    if len(files)!=170:raise ValueError('Expect 170 score archives.')
    for path in files:
        with np.load(path) as a,np.load(REF/'scores'/path.name) as b:
            if set(a.files)!=set(b.files):raise ValueError(path)
            for key in a.files:
                if a[key].dtype.kind=='f':
                    np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-10)
                else:np.testing.assert_array_equal(a[key],b[key])
    print('Score files verified:',len(files),flush=True)
def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['check','ranking','inference','readouts','prediction','size','analyses','figures','workbook'])
    ap.add_argument('--counts',type=Path,help='Directory printed by the benchmark counts command.')
    ap.add_argument('-j',type=int,default=4)
    ap.add_argument('--training',type=Path,help='Optional fresh training directory containing qfit/.')
    ap.add_argument('--output',type=Path,help='A new or empty directory. Default is a unique run folder.')
    a=ap.parse_args()
    if a.j<1:ap.error('Specify a positive worker count.')
    if sys.flags.optimize:ap.error('Keep Python assertions enabled.')
    verify()
    if a.action=='check':return
    if a.action=='analyses':
        if not a.counts or not (a.counts/'study/cache_rna/HepaRG/common_delta.npy').is_file():
            ap.error('analyses requires --counts pointing to a completed counts run.')
    if a.training and a.action not in ('readouts','analyses'):
        ap.error('Use --training with readouts or analyses.')
    if a.output:
        out=a.output.resolve()
        out.mkdir(parents=True,exist_ok=True)
        if any(out.iterdir()):ap.error('Specify a new or empty output directory.')
    else:
        runs=ROOT/'runs'
        runs.mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix=a.action+'_',dir=runs))
    print('Run directory:',out,flush=True)
    logs=out/'logs'
    logs.mkdir()
    env=dict(os.environ)
    for k in ['PYTHONPATH','MS','DD','PR','W','X','RC','AOT_PROOF_ATLAS']:
        env.pop(k,None)
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',NUMBA_CACHE_DIR=str(out/'numba'),
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
               AOT_BASE=str(BASE),AOT_ANALYSIS=str(REF),AOT_OUT=str(out),MPLCONFIGDIR=str(out/'mpl'))
    ledger=[]
    def command(path,args):
        log=logs/(f'{len(ledger)+1:02d}_'+path.stem+'.log')
        started=time.monotonic()
        print(log.name,' '.join(args)[:55],flush=True)
        cmd=[sys.executable,'-B','-u',str(path),*args]
        with log.open('w') as outlog:
            job=subprocess.run(cmd,stdout=outlog,stderr=subprocess.STDOUT,env=env,cwd=out)
        ledger.append(dict(log=log.name,args=cmd,seconds=round(time.monotonic()-started,2),exit=job.returncode))
        (out/'steps.json').write_text(json.dumps(ledger,indent=2)+'\n')
        if job.returncode:
            print(log.read_text()[-1800:],file=sys.stderr)
            raise SystemExit(f'Failed. See {log}')
    def step(script,*args):
        cmd=list(args)+['--archive',str(BASE),'--out',str(out)]
        if script not in ['verify_series','prepare_cultures','ahr_positions']:
            cmd+=['-j',str(a.j)]
        command(CODE/(script+'.py'),cmd)
    if a.action=='figures':
        command(ROOT/'draw.py',['--output',str(out/'edition')])
        print('Six main and 41 supplementary figures in',out/'edition')
        print('Figure source archive verified against the published inventory.')
        return
    if a.action=='workbook':
        command(PUB/'workbook.py',['--final'])
        print((logs/'01_workbook.log').read_text())
        return
    results=out/'results'
    results.mkdir()
    copied=[]
    def seed(relative,reference=REF):
        f=reference/relative
        d=out/relative
        d.parent.mkdir(parents=True,exist_ok=True)
        if f.is_dir():shutil.copytree(f,d,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        else:
            copied.append(relative)
            shutil.copyfile(f,d)
    def execute(*names):
        for name in names:step(*name.split())
    if a.action in ['readouts','analyses']:
        for p in ['*.npz','*.json']:
            for f in (REF/'qfit').glob(p):
                seed('qfit/'+f.name,a.training.resolve() if a.training else REF)
        seed('results/screening_reference.tsv')
        execute('fit inventory','fit rna','fit score','fit bridge','verify_training extra','verify_training labels')
        for tab in ['inner_moves.tsv','partitions.tsv']:
            equal_table(out/tab,REF/tab)
        compare_scores(out)
    elif a.action=='inference':
        seed('scores')
    if a.action=='analyses':
        raw=['--counts',str(a.counts.resolve())]
        for p in ['transfer/graph','transfer/profiles','transfer/M.npz','transfer/exact_symbols.npz',
                  'transfer/doses.tsv','transfer/libraries.tsv']:seed(p)
        step('dose',*raw)
        step('dose','--all-labels',*raw)
        step('prepare_cultures',*raw)
        execute('culture_fit','culture_score','plate_holdout','plate_shuffle',
                'summary_response','summary_plates','summary_predicted','biology','marker_panels','stress_factor')
        step('ahr_positions',*raw)
        execute('ahr_series','ahr_contrast')
        step('transport_new',*raw)
        step('verify_series',*raw)
    elif a.action=='inference':
        for p in ['dose_scores_verified','dose_scores_broad_verified','ahr_location_cases','ahr_location_series','ahr_location_wells']:
            seed('results/'+p+'.tsv')
        execute('biology','marker_panels','stress_factor','ahr_series','ahr_contrast')
    elif a.action=='prediction':
        seed('scores')
        seed('results/label_budget.tsv')
        for f in (REF/'qfit').glob('AllLabels_*.npz'):
            seed('qfit/'+f.name)
    elif a.action=='size':
        seed('scores')
        seed('outofsample/chemical')
        seed('results/crossed_scores.tsv')
        execute('thinning')
    if a.action in ('ranking','inference','analyses'):
        for part in (['primary'] if a.action=='ranking' else ['primary','extended','broad']):
            for script in ['discrimination','neighbours','yield_cost']:
                step(script,part)
            if part!='extended':
                step('pair_stability',part)
                step('sharing',part)
        if a.action!='ranking':
            execute('label_budget','sharing full','exposure_budget','allocation primary','allocation broad','placement','endpoints')
    if a.action in ['prediction','analyses']:
        seed('nominal')
        execute('nominal_fit','nominal_effects','components','crossed')
        if a.action=='analyses':
            execute('thinning')
    verified={}
    for path in sorted(results.glob('*.tsv')):
        if 'results/'+path.name not in copied:
            verified[path.name]=equal_table(path,REF/'results'/path.name)
    if a.action=='prediction':
        expected={'nominal_'+x+'.tsv' for x in ('scores','checks','selection','effects')}
        expected.update(x+'_'+y+'.tsv' for x in ('component','crossed') for y in ('scores','effects'))
        assert set(verified)==expected
    if a.action=='size':
        assert set(verified)=={'thinned_effects.tsv','thinned_scores.tsv'}
    if a.action=='analyses':
        absent={p.name for p in (REF/'results').glob('*.tsv')}-set(verified)
        assert absent=={'screening_reference.tsv','graph_provenance.tsv'},absent
    (out/'verified.json').write_text(json.dumps(verified,indent=2)+'\n')
    print('Result tables verified:',len(verified),'in',out,flush=True)
if __name__=='__main__':run()

