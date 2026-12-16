"""Derive panel tables for Figs. 2–6 and S33–S41. Figs. 1 and S1–S32 register tables while plotting."""
import csv,gzip,hashlib,json,os,io
from pathlib import Path
HOME=Path(__file__).resolve().parents[1]
OUT=Path(os.environ['AOT_OUT']).resolve()
def panel_tables():
    listing={}
    def panel(fig,name,source,condition=None):
        tag='Fig'+str(fig)
        f=HOME/'panels'/source
        if not f.name.endswith(('.tsv','.gz')):f=f.with_suffix('.tsv')
        if not f.exists():f=Path(str(f)+'.gz')
        content=f.read_bytes()
        if f.suffix=='.gz':content=gzip.decompress(content)
        if condition:
            rows=csv.DictReader(io.StringIO(content.decode('utf8')),delimiter='\t')
            dest=io.StringIO()
            w=csv.DictWriter(dest,fieldnames=rows.fieldnames,delimiter='\t',lineterminator='\n')
            w.writeheader()
            w.writerows(r for r in rows if condition(r))
            content=dest.getvalue().encode('utf8')
        dest=OUT/'Source_data'/tag
        dest.mkdir(parents=True,exist_ok=True)
        file=dest/(name+'.tsv')
        file.write_bytes(content)
        listing.setdefault(tag,[]).append(dict(file=file.name,rows=len(content.splitlines())-1,source=f.relative_to(HOME).as_posix(),sha256=hashlib.sha256(content).hexdigest()))
    for dest,orig in [('a_to_d_summary','summary'),('a_to_d_tasks','tasks'),('b_selection','selections'),('b_validation','validation'),('b_ties','tie_checks'),('b_sensitivity','sensitivity')]:
        panel(2,dest,'source_data/Fig2/'+orig)
    for dest,orig in [('a_profile_gain','gains'),('b_correlations','negative_control'),('c_identification','b'),('d_profiles_and_assays','c'),('e_objectives','d'),('e_means','d_means'),('f_assay_training','direct_effects')]:
        panel(3,dest,'source_data/Fig3/'+orig)
    def paired(t):return t['design']=='paired'
    panel(4,'a_adjacent','ranking/results/adjacent',paired)
    panel(4,'b_d_ranking','ranking/results/pairs',paired)
    panel(4,'c_reversals','ranking/results/order_changes',lambda r:r['rule']=='adjacent')
    panel(4,'e_structures','ranking/results/examples')
    panel(5,'a_virtual_cells','source_data/FigS20/b')
    panel(5,'a_measured','source_data/FigS20/a')
    panel(5,'a_aggregate','biology/input/aggregate_reference')
    for key,source in [('b_paired','controlled_effects'),('b_pathways','controlled_panels'),('e_f_independent','stress_independent'),('e_f_individual','stress_individual'),('e_f_rotations','stress_rotations')]:
        panel(5,key,'biology/results/'+source)
    for dest,orig in [('c_all','d'),('c_single','e'),('c_all_fit','d_trend'),('c_single_fit','e_trend'),('c_all_rho','d_correlation'),('c_single_rho','e_correlation'),('d_doses','b'),('d_markers','c')]:
        panel(5,dest,'source_data/Fig5/'+orig)
    panel(6,'a_shortlist','ranking/results/decisions',lambda t:t['design']=='all' and t['context']=='MCF7' and t['endpoint']=='MMP' and t['candidate']=='True')
    panel(6,'b_c_active_calls','ranking/results/screens',lambda t:t['design']=='all')
    panel(6,'d_capacity','ranking/results/budget',lambda t:t['design']=='all' and t['policy']=='cutoff')
    assert listing['Fig6'][0]['rows']==123
    for dest,orig in [('a_concentrations','4/c'),('b_auc','5/g'),('b_doses','5/g_doses'),('c_cultures','4/d'),('d_summaries','4/summary_plate_effects')]:
        panel('S33',dest,'source_data/Fig'+orig)
    panel('S34','a_b_shared','biology/results/shared_settings')
    panel('S34','c_stress','biology/results/shared_stress')
    def group(fig,area,items):
        for item in items.split():
            name, t = item.split(':') if ':' in item else (item,item)
            panel('S'+str(fig),name,area+'/results/'+t)
    group(35,'ranking','a_similarity:neighbours b_ranking:neighbour_effects c_d_reversals:order_changes')
    group(36,'biology','a_b_c_ranks:repeatability a_b_c_paths:repeatability_paths d_components:components d_axes:directions')
    group(37,'biology','a_link:pathway_link a_recovery:pathway_recovery a_auroc:pathway_effects a_weights:pathway_weights')
    group(37,'biology','b_effects:pathway_utility b_panel:score_panels c_permutations:pathway_random d_same_chemicals:matched_response')
    group(38,'biology','a_order:readout_order a_by_assay_call:within_call b_effects:controlled_effects b_sets:controlled_panels')
    group(39,'transfer','a_groups:transfer_eligibility a_scores:transfer_ranks a_signatures:transfer_paths a_ties:transfer_resolution b_discrimination:external_effects b_scores:external_predictions')
    group(40,'ranking','a_changes:paired_turnover b_c_allocation:paired_assays b_c_selected:paired_lists')
    group(41,'biology','a_b_contrasts:profile_exchange a_b_draws:exchange_draws')
    (OUT/'layout').mkdir(exist_ok=True)
    for tag,manifest in listing.items():
        assert len(manifest)==len({row['file'] for row in manifest})
        assert min(row['rows'] for row in manifest)>0
        (OUT/'layout'/(tag+'.data.json')).write_text(json.dumps(manifest,indent=1)+'\n')
if __name__=='__main__':panel_tables()
