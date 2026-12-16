"""Numerical results for the matched, extended and sensitivity analyses.
Values are stored estimates. No estimation takes place during workbook construction.
"""
from pathlib import Path
import pandas as pd
import numpy as np

FAMILIES = ['Qi','Kim','DeepICER','Hetzel','Spadaro','LPM','CellGemma','DeepCE',
            'Lv','Yu','MultiDCP','Tong','XPert']

def register(summary, W, X):
    from bibliography import references
    def read(name):
        p=X/'results'/(name+'.tsv')
        summary.sources.add("analysis/results/"+p.name)
        return pd.read_table(p,keep_default_na=False,na_values=[''],float_precision='round_trip')
    def concat(names, col='analysis_set'):
        return pd.concat([read(n).assign(**{col:k}) for k,n in names.items()],ignore_index=True)
    def order(t,cols):
        cols=cols.split()
        return t[cols+[k for k in t if k not in cols]]
    def report(k, title, note, data, section="Questions", freeze=2):
        if isinstance(data,str):data=read(data)
        d=data.copy()
        for f in ['context','subset','group','analysis_set','population']:
            if f in d:
                d[f]=d[f].replace({'MCF7':'MCF-7','no_pilot':'Absent from pilot',
                    'pilot':'In pilot','original_Tox21':'Original Tox21','H_minus_F':'HepaRG minus MCF-7'})
        if 'endpoint' in d:
            d['endpoint']=d.endpoint.replace({'PPARg':'PPARγ','AR_LBD':'AR-LBD','ER_LBD':'ER-LBD'})
        for j in d:
            if j.endswith('_B'):
                d[j]=d[j].astype("Int64")
        summary.add(k,title,note,d,section,freeze,sort=False)
    base=summary.file('provenance/models.tsv').copy()
    assert len(base)==len(FAMILIES)
    for (i,r),key in zip(base.iterrows(),FAMILIES):
        a=references[key]
        assert a.source_url.lower()==r.reference.lower(), (key,a.source_url,r.reference)
        base.at[i,'citation']=a.cite
        base.at[i,'title']=a.title
    report("Model register","Thirteen response models and their source releases",
           "Table S9 and Supplementary Notes 4–6 and 12. References and repository revisions identify the implementations. The first eight families cover both settings and the three selected concentrations.",
           base[['family','evaluation','citation','title','reference','repository','revision','note','analysis_modules']],"Main",1)
    t=concat({'Paired':'means_primary','Expanded':'means_broad','Additional assays':'means_extended'})
    t=t[t.subset.isin(['primary','broad','extended'])].drop(columns='subset')
    report("Mean contrasts","AUROC and average precision by assay panel and training population",
        "Supplementary Figs. S25–S26. Original two-model selections. Tasks have equal weight. Expanded uses all structural training labels and paired calibration. QS_all uses all labels for structural calibration. B counts valid draws. Original denotes paired training.",
        order(t,'analysis_set group metric scope arm reference tasks score baseline change change_lo change_hi'),freeze=2)
    report("Label coverage","Effects of expanding structural fitting and calibration",
        "Supplementary Fig. S26. Original two-model rule. Paired uses profiled training chemicals. Expanded adds labels for structure. Full also extends structural calibration. RNA uses paired data on this sheet. For prediction with all labels see Predicted with labels.",
        order(read('label_budget'),'context endpoint metric arm reference score baseline change change_lo change_hi'),freeze=2)
    report("Predicted with labels","Do frozen predictors benefit from all available activity labels?",
        "Supplementary Fig. S32c. Original two-model rule with extra labels for RNA classifiers. All structural fits use all labels. Ranking identifies the reference for forming pairs and shortlists. See the guide for dose, readout and calibration choices.",
        order(read('nominal_effects'),'context endpoint structure ranking arm reference metric tasks score baseline change change_lo change_hi'),"Questions",3)
    report("Score components","Retaining the original structural weights or removing the RNA contribution",
        "Supplementary Note 16. Joint uses the fitted combination. Zero sets its standardized RNA score to zero. Fixed adds its RNA term to the original structural logit. Hits sum active calls. Accuracy changes are in percentage points.",
        order(read('component_effects'),'context endpoint design metric arm reference tasks pairs tests hits initial score baseline change change_lo change_hi'),"Questions")
    report("Plate exclusions","Withholding all test plate groups at the original and full label coverage",
        "Fig. S32c and Note 17. M_held omits all training parents sharing a test plate group. M_joint and V_joint use their original scores. Fixed and zero follow Score components. Counts and per-task rates are different summaries. Correct pairs is a percentage.",
        order(read('crossed_effects'),'design subset context endpoint metric arm reference tasks pairs tests hits base_hits entered displaced score baseline change change_lo change_hi'),"Questions",3)
    report("Training size control","Removing the same number of training parents within inner folds and classes",
        "Note 17. Each draw removes the same numbers of actives and inactives from each calibration fold as plate exclusion, sampled at random. The structural scores are unchanged. Each row reports a task or the equal-task mean. Totals are summed across tasks.",
        order(read('thinned_effects'),'design context endpoint arm tasks n pairs tests hits AUROC AP correct_percent per_100'),"Questions")
    report("Prediction choices","PRnet and LDM selection on fixed concentration grids",
        "Supplementary Note 16. An omitted block of zero denotes outer prediction. Positive numbers identify held-out calibration blocks. PRnet and LDM columns give inner AUROC. H and F in the setting choice denote HepaRG and MCF-7.",
        "nominal_selection","Questions")
    report("Endpoint dependence","Sensitivity to assay choice and structural training labels",
        "Fig. S32. The final contrast subtracts gains in the four other assays from those in ARE and MMP. Score and baseline then give changes within each group. Adjacent is a fraction. Counts refer to the same design across metrics.",
        order(read("endpoint_sensitivity"),'design subset metric arm reference tasks score baseline change change_lo change_hi'),"Questions")
    report("Active calls","Active calls, distinct parents and distinct parent–assay combinations",
        "Supplementary Note 16. Gained and lost are active calls after adding measured landmarks. For ARE and MMP together, active, inactive and unknown refer to the other stress assay. Unique counts pool lists after selection. A parent can appear in several lists.",
        'active_summary',"Screening")
    report("Training shift","Effect of expanding structural training on the increment from RNA",
        "Supplementary Note 16. Effects are AUROC gains over the named reference after adding the indicated RNA source. Shifts subtract the original gain from the gain with additional labels in fitting. Calibration remains paired.",
        "label_change")
    report("Additional assays","Eight additional Tox21 assays in the same exposure series",
        "Fig. S25. Two outer tests contained no positives. They contribute to pooled metrics and supply no positive–negative pairs for within-fold AUROC. The p53 and HSE assays appeared in the pilot.",
        order(read('metrics_extended').drop(columns='subset'),'context endpoint metric scope arm reference n positive score baseline change change_lo change_hi'))
    labels={'Paired':'primary','Expanded':'broad','Additional assays':'extended'}
    t=concat({n:'pair_means_'+s for n,s in labels.items()})
    t['group']=t.group.fillna("all")
    report("Adjacent pairs","Ranking active and inactive chemicals with similar structural scores",
        "Original two-model rule. See Rank resolution for Fig. 4. Fraction gives concordance. Difference subtracts the comparator. The score used to form pairs is the reference. Only adjacent0 and adjacent1 use disjoint pairs.",
        order(t,'analysis_set group reference rule arm comparator tasks pairs fraction difference difference_lo difference_hi'))
    t=concat({n:'pairs_'+s for n,s in labels.items()})
    report("Pairs by task","Concordance for each assay, setting and pairing rule",
        "Supplementary Note 11. Fractions give half credit to ties. Gaps refer to the probability used to order candidates. Vs structure compares concordance with that of the structural reference.",
        order(t,'analysis_set context endpoint reference rule arm comparator pairs fraction difference difference_lo difference_hi'),freeze=3)
    t=concat({"Paired":"pair_robustness_primary","Expanded":"pair_robustness_broad"})
    t['subset']=t['subset'].replace({'all':'All pairs','within':'Same group','between':'Different groups','gap001':'Gap ≤0.01'})
    report("Pair robustness","Concordance after restricting or omitting structural groups",
        "Fig. S27. Subsets refer to groups within pairs or the probability gap. Populated counts tasks with informative pairs. Restricted estimates need not have 12 populated tasks. Exclusions remove one group at a time.",
        order(t,'analysis_set context endpoint rule subset pairs arm reference contrast contrast_lo contrast_hi'))
    report("Partitions","Reforming pairs after changing the outer partition",
        "Fig. S27. The original partition, three alternate assignments and identical-fingerprint grouping each define a new ensemble ranking. Omit large excludes the largest linked group. M minus V gives a difference in concordance.",
        'pair_partitions')
    t=concat({"Paired":"doses_verified","Expanded":"doses_broad_verified"})
    report("Concentration","Landmark RNA by concentration on a fixed evaluation set",
        "Supplementary Fig. S33a. Low, Mid and High identify the three concentrations. NoHigh averages the lower two. M averages all three. Each RNA classifier was refitted on its own inputs. Design uses experimental metadata.",
        order(t,'analysis_set context endpoint metric arm reference tasks score baseline change change_lo change_hi'))
    report("Exposure contrast","Comparing cell settings on the same parents",
        "Supplementary Note 14. Original prediction rule. H and F denote combined scores in HepaRG and MCF-7 cells. F minus H is positive when MCF-7 gives the higher value. Named uses an assay-associated marker programme. The same structural ensemble serves both settings.",
        'paired_settings')
    t=concat({n:'yield_means_'+s for n,s in labels.items()})
    t['analysis_set']=t.analysis_set.mask(t.reference.eq("QS_all"),"Full")
    report("Targeted yield","Yield near the structural cutoff under the three label designs",
        "Supplementary Note 16. Counts sum across lists. Rates weight tasks equally per 100 tests. Here the Full design extends structural fitting and calibration only. See Reranking yield for Fig. 6. This table uses the two-model rule.",
        order(t,'analysis_set context reference arm tasks tests initial final gained lost gain gain_lo gain_hi'))
    t=concat({n:'yield_'+s for n,s in labels.items()})
    t['analysis_set']=t.analysis_set.mask(t.reference.eq("QS_all"),"Full")
    report("Targeted tasks","Numbers added, displaced and recovered in each task",
        "Supplementary Figs. S25–S26. Protected is the size of the retained leading group. Gained and lost count actives. Prediction here uses paired labels. See Reranking yield for Fig. 6 and Predicted with labels for the nominal dose analysis.",
        order(t,'analysis_set context endpoint reference arm tests initial final gained lost gain gain_lo gain_hi'),"Screening")
    report("Profiling location","Candidate choice at matched profiling and testing budgets",
        "Supplementary Note 11. Paired, Expanded and Full follow Label coverage. Targeted and initial are counts. Random hits gives the exact expectation. Placement is targeted minus random per 100 tests. MC columns check expectations by independent draws.",
        order(read('placement'),'design context endpoint arm tasks tests initial targeted random_hits near_gain random_gain placement placement_lo placement_hi'),"Screening")
    t=concat({'Paired':'sharing_summary_primary','Expanded':'sharing_summary_broad','Full':'sharing_summary_full'})
    report("Shared profiling","Assay-specific profiling versus reusing one profile within a setting",
        "Supplementary Note 17. The profile count is for test-time measurements. Each chemical can contribute one profile per setting under shared accounting. Censored counts draws without a crossover on the grid.",
        order(t,'analysis_set context accounting'),"Screening")
    t=concat({'Paired':'sharing_curve_primary','Expanded':'sharing_curve_broad','Full':'sharing_curve_full'})
    report("Cost grid","Advantage of profiling over extra tests at each assumed cost ratio",
        "Supplementary Fig. S26. Each point compares measured landmarks against spending the same marginal budget on additional functional assays. Differences are actives per 100 original tests. Limits are pointwise.",
        order(t,'analysis_set context accounting profile_cost_ratio'),"Screening")
    for name,title,note,path in [
       ("Measurement budget","Distributing measurements across candidates and concentrations",
        "Fig. S29. Compare three_near and high_wider for equal numbers of parent–concentration measurements. Other strategies need different totals. Rates and contrasts give actives per 100 tests.",'exposure_budget'),
       ("Candidate pool","Reopening leading selections and changing the number profiled",
        "Fig. S29. Near and wide refer to candidate pools. Protected retains the leading half of the test quota, whereas open allows the whole list to change. The number of measurements varies across these policies.",'allocation')]:
        t=concat({'Paired':path,'Expanded':path+'_broad'})
        report(name,title,note,order(t,'analysis_set context endpoint'),"Screening")
    report("Plate holdout","Profiling on complete triplicates with or without plate exclusion",
        "Supplementary Fig. S33c. The reference uses structural information. The two gains compare adding measured landmarks with or without overlap in plate groups. Difference subtracts the shared gain from the excluded gain.",
        'plate_holdout','Profiles')
    report("Culture identity","Sensitivity to the cultures used at training and prediction",
        "Fig. S28. Numeric suffixes indicate culture positions for training and testing, respectively. Triplicate uses all three. Disjoint separates cultures. Same uses corresponding positions. NoHigh excludes the highest exposure.",
        order(read("culture_effects"),'context endpoint metric arm reference tasks score baseline change change_lo change_hi'),"Profiles")
    report("Response features","Magnitude and response similarity with or without a gene-level score",
        "Fig. S30. Same measured landmark inputs. Sim preserves gene identity when correlating responses with the training mean. Adjacent % is a percentage. Hits are counts and rates are per 100 tests. Supplementary Note 17 gives the fitting scheme.",
        'summary_effects','Profiles')
    report("Predicted features","Contribution of summary features derived from predicted responses",
        "Supplementary Note 17. Summary features use training means and the selected response predictor. The directly measured and predicted scores are included for comparison. Adjacent % is a percentage.",
        'predicted_summary_effects','Profiles')
    report("Features by plate","Increment from a gene-level score after plate exclusion",
        "Supplementary Fig. S33d. Estimates are changes relative to the indicated reference. Shared allows overlap between plate groups. Held excludes the test plate group during RNA training and calibration. Difference is held minus shared.",
        'summary_plate_effects','Profiles')
    t=read('independent_effects_wide')
    t['subset']=t['subset'].replace({'all':'Mapped','exact':'Exact string'})
    report("External assays","Assay discrimination on new scaffolds in GSE296254",
        "Fig. S5. Evaluation used 835 landmarks and 14,975 matched genes. Mapped denotes parent matching. Exact string also requires the same molecular string. The measured responses came from a different experiment. Activity labels came from the same sources.",
        t,'Profiles')
    report("External repeatability","Response similarity on chemicals shared with GSE296254",
        "Supplementary Note 9. Common denotes eligible chemicals in both HepaRG studies. The aligned subset restricts the concentration comparison. Spearman correlations are across chemicals. These are separate from the new-scaffold tests.",
        'study_repeatability','Profiles')
    report("Fixed controls","ARE and MMP pathway effects with the same negative controls",
        "Fig. 5c uses shared MCF-7 chemicals at level 8, negatives = neither. All includes dual positives in both assays. Single excludes them. Assay uses the negatives of each assay separately. Rho is across 62 pathway effects.",
        'stress_factor','Pathways')
    report("Removing dual positives","Change in agreement after excluding chemicals active in both assays",
        "Fig. 5 and Fig. S23. Drop dual neither keeps the double negatives fixed. Drop dual assay keeps each assay’s own negatives. Original two changes also changes the reference. Each contrast uses paired resamples.",
        'stress_factor_contrasts','Pathways')
    report("Stress discrimination","Activity contrasts among the four joint response groups",
        "Supplementary Note 14. Predictions use the two-model rule. The classifiers were trained on the original assay labels. A difference in percentiles is a contrast of assay-specific scores. Each comparison uses only its own eligible test groups.",
        order(read('stress_subsets'),'context analysis metric scope arm reference n positive score baseline change change_lo change_hi'),'Pathways')
    report("AhR response","A rise in CYP1A1 versus its magnitude and a four-target score",
        "Supplementary Note 15. Both requires both settings. Additional refers to an independent set of chemicals in the same exposure series. Novel restricts these to new structural groups. Complete requires triplicates.",
        order(read('ahr_comparison'),'context subset complete metric scope arm reference n positive score baseline change change_lo change_hi'),'Markers')
    report("AhR by level","AhR discrimination using the same compounds at each concentration",
        "Supplementary Fig. S33b. Three or eight denotes the number of levels required in each setting. Difference is HepaRG minus MCF-7. The comparison with high uses the highest exposure for each setting.",
        'ahr_matched','Markers')
    report("AhR concentration shift","Change in AhR discrimination at the two highest selected concentrations",
        "Supplementary Figs. S33b and S31. Eight levels and log_diff reproduce the main comparison of vehicle-adjusted log₂ CYP1A1. High vs mid is the change in AUROC. Rows labelled HepaRG minus MCF-7 give the paired difference of these changes.",
        'ahr_dose_contrasts','Markers')
    report("AhR expression","CYP1A1 responses for the 582 parents with eight exposure levels",
        "Supplementary Figs. S33b and S31. Y identifies the assay call. Concentrations are in µM and responses are in log₂ units relative to the vehicle. The 25th and 75th percentiles describe variation among chemicals.",
        'ahr_trace','Markers')

