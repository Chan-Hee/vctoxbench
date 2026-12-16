"""Regenerate publication figures and their source tables in a fresh output directory."""
import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PUB = ROOT / 'publication'


def render(out, main_only):
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError('Specify an empty output directory.')
    if out.is_relative_to(ROOT/'panels') or out.is_relative_to(ROOT/'figure2'):
        raise ValueError('Keep output outside the two plotting directories.')
    env = os.environ.copy()
    for key in ('PYTHONPATH','MS','DD','PR','W','X','AOT_PROOF_ATLAS'):
        env.pop(key, None)
    env.update(AOT_OUT=str(out), AOT_BASE=str(ROOT/'benchmark'), AOT_ANALYSIS=str(ROOT/'analysis'),
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', MPLBACKEND='Agg',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MPLCONFIGDIR=str(out/'mpl'), SOURCE_DATE_EPOCH='1797292800')

    def run(work, *args):
        print(work.name, *args[:1], flush=True)
        subprocess.run([sys.executable, '-B', '-u', *args], cwd=work, env=env, check=True)

    run(PUB, '-c', 'from overview_main import overview\noverview()')
    names = ['2', '3', '4', '5', '6']
    if not main_only:
        names.extend('S'+str(i) for i in range(33,42))
        run(PUB, 'si_figures.py')
    for folder in ['panels','figure2']:
        shutil.copytree(ROOT/folder, out/'build'/folder, ignore=shutil.ignore_patterns('proofs','__pycache__'))
    for name in names:
        script = 'plot_figure2.py' if name=='2' else 'fig'+name+'.py'
        here = out/'build'/('figure2' if name=='2' else 'panels')
        run(here,script)
        dest = out/('Figures' if name.isdigit() else 'Supplementary_Figures')
        dest.mkdir(exist_ok=True)
        stem = 'Fig'+name
        proof = here/'proofs'
        for suffix in (['.pdf','.svg'] if name.isdigit() else ['.pdf']):
            shutil.copy2(proof/(stem+suffix),dest/(stem+suffix))
        if name.isdigit():
            run(here,'pdf_to_eps.py',str(dest/(stem+'.pdf')),str(dest/(stem+'.eps')))
        if (proof/(stem+'.json')).exists():
            shutil.copy2(proof/(stem+'.json'), out/'layout')
    assert len(list((out/'Figures').glob('Fig*.pdf')))==6
    if not main_only:
        assert len(list((out/'Supplementary_Figures').glob('Fig*.pdf')))==41
        run(PUB, 'source_tables.py')
        expected = json.loads((PUB/'source_inventory.json').read_text())
        found = json.loads((out/'final/source_inventory.json').read_text())
        if found!=expected:
            raise ValueError('Source data differ for '+', '.join(x for x in set(found)|set(expected) if found.get(x)!=expected.get(x)))
        print('All 47 figure inventories verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--main-only',action='store_true')
    options=parser.parse_args()
    if sys.flags.optimize:
        parser.error('Keep Python assertions enabled.')
    render(options.output, options.main_only)

