"""Recompute estimates with fixed predictions. The input archive remains read only."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json,os,shutil,sys,subprocess,tempfile,time
from replay import equal_table
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--only',nargs='+',choices=['figure2','adaptation','readouts','joint','ranking','mechanism','stress','assays','pathway','response','allocation','switches','transfer','controlled','cultures','nesting','exchange'])
    p.add_argument('-j',type=int,default=2)
    opt=p.parse_args()
    if opt.only and len(opt.only)!=len(set(opt.only)):p.error('Select each job at most once.')
    if sys.flags.optimize or opt.j<1:raise ValueError('Use a positive worker count and keep Python assertions enabled.')
    if opt.output:
        root=opt.output.resolve()
        root.mkdir(parents=True,exist_ok=True)
        if any(root.iterdir()):raise ValueError('Specify a new or empty output directory.')
    else:
        runs=ROOT/'runs'
        runs.mkdir(exist_ok=True)
        root=Path(tempfile.mkdtemp(prefix='estimates_',dir=runs))
    print('Output directory',root,flush=True)
    for folder in ['panels','figure2']:
        shutil.copytree(ROOT/folder,root/folder,ignore=shutil.ignore_patterns('*.pyc','__pycache__','proofs'))
    jobs={
        'nesting':(['figure2/nested_selection','figure2/nested_effects'],
                   ['figure2/source_data/nested_'+k+'.tsv' for k in ('configurations','validation','choices','effects')]),
        'exchange':(['panels/biology/profile_exchange'],['biology/profile_exchange.tsv','biology/exchange_draws.tsv.gz']),
        'figure2':(['figure2/estimate8','figure2/sensitivity'],['figure2/source_data/'+k+'.tsv' for k in ('tasks','summary','sensitivity','tie_checks')]),
        'adaptation':(['panels/direct/evaluate','panels/model_choice/evaluate'],['direct/effects.tsv','direct/held_out.tsv.gz','direct/training.tsv.gz','model_choice/selection_effects.tsv']),
        'readouts':(['panels/readouts/evaluate'],['readouts/effects.tsv','readouts/paired.tsv']),
        'joint':(['panels/readouts/compare_selection'],['readouts/chosen_effects.tsv','readouts/selections.tsv','readouts/chosen_scores.tsv.gz']),
        'ranking':(['panels/ranking/rerank','panels/ranking/neighbours','panels/ranking/budget','panels/ranking/matched_calibration','panels/ranking/pooled_cutoffs'],['ranking/'+k+'.tsv.gz' for k in ('pairs','screens','decisions','adjacent','neighbours','budget','calibration_lists')]+['ranking/'+k+'.tsv' for k in ('neighbour_effects','examples','component_ranking','matched_calibration','pooled_cutoffs')]),
        'mechanism':(['panels/biology/independent'],['biology/stress_'+k+'.tsv' for k in ('rotations','individual','independent')]),
        'stress':(['panels/biology/stress_link'],['biology/stress_summary.tsv','biology/stress_pathways.tsv']),
        'assays':(['panels/biology/shared_eval'],['biology/shared_stress.tsv','biology/shared_settings.tsv']),
        'response':(['panels/biology/'+i for i in ('repeatability','components','pathway_readout','matched_response')],
                    ['biology/'+i+'.tsv' for i in ('repeatability','repeatability_omit','repeatability_paths','repeatability_paths_omit',
                     'components','directions','score_panels','pathway_random','pathway_utility','matched_response')]+
                    ['biology/pathway_oof.tsv.gz','biology/matched_scores.tsv.gz']),
        'allocation':(['panels/ranking/paired_assays'],['ranking/paired_lists.tsv.gz','ranking/paired_turnover.tsv','ranking/paired_assays.tsv']),
        'transfer':(['panels/transfer/pathway_ranks','panels/transfer/resolution','panels/transfer/transfer_assays'],
                    ['transfer/'+k+'.tsv' for k in ('transfer_ranks','transfer_paths','transfer_eligibility','transfer_resolution',
                                                    'external_predictions','external_effects')]+['transfer/external_folds.tsv.gz']),
        'controlled':(['panels/biology/controlled','panels/biology/readout_order','panels/biology/within_call'],
                    ['biology/'+k+'.tsv' for k in ('controlled_panels','controlled_effects',
                                                   'readout_order','within_call')]+['biology/controlled_scores.tsv.gz']),
        'cultures':(['panels/ranking/culture_orders','panels/ranking/culture_margins'],['ranking/culture_orders.tsv',
                    'ranking/culture_pairs.tsv.gz','ranking/culture_terms.tsv.gz','ranking/culture_margins.tsv']),
        'switches':(['panels/ranking/order_changes'],['ranking/order_changes.tsv']),
        'pathway':(['panels/biology/pathway_link'],['biology/pathway_'+k+'.tsv' for k in ('effects','recovery','weights','link')])}
    env=dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OMP_NUM_THREADS='1',
               NUMBA_CACHE_DIR=str(root/'numba_cache'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    limit = min(8, max(1, available // opt.j), max(1, int(env.get('NUMBA_NUM_THREADS', '8'))))
    env.update(THREADS=str(limit),NUMBA_NUM_THREADS=str(limit),VC_BENCHMARK=str(ROOT/'benchmark'),VC_ANALYSIS=str(ROOT/'analysis'))
    for k in ('MS','DD','W','PR','AOT_BASE','AOT_ANALYSIS','AOT_OUT'):
        env.pop(k,None)
    env.pop('PYTHONPATH',None)
    def run(name):
        scripts,files=jobs[name]
        loc=[Path(x) if x.startswith('figure2/') else Path('panels')/x.split('/')[0]/'results'/x.split('/')[1] for x in files]
        # Require new outputs. No copied reference table may satisfy its own check.
        for path in loc:(root/path).unlink(missing_ok=True)
        started=time.monotonic()
        with open(root/(name+'.log'),'wb') as log:
            for script in scripts:
                f=root/(script+'.py')
                print(name,f.name,flush=True)
                ans=subprocess.run([sys.executable,'-B','-u',str(f)],cwd=f.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
                if ans.returncode:raise RuntimeError('Check '+str(root/(name+'.log')))
        comparison={str(path):equal_table(root/path,ROOT/path) for path in loc}
        print('Verified',name,len(loc),'tables in',round(time.monotonic()-started,1),'s',flush=True)
        return comparison
    reports={}
    errors={}
    with ThreadPoolExecutor(max_workers=opt.j) as pool:
        futures={pool.submit(run,q):q for q in (opt.only or jobs.keys())}
        for task in as_completed(futures):
            try:reports.update(task.result())
            except Exception as exc:errors[futures[task]]=str(exc);print(futures[task],repr(exc),flush=True)
            (root/'verified.json').write_text(json.dumps(reports,indent=2,sort_keys=True)+'\n')
    if errors:raise SystemExit('Unverified comparisons '+str(errors))
    print(len(reports),'tables verified')
if __name__=='__main__':main()

