"""Quantities in the matched eight-family comparison and its sensitivity analyses."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def register(summary):
    def add(key,title,note,file,group='Figures',freeze=2):
        relative='panels/'+file.replace('F2/', 'source_data/Fig2/')
        if not relative.startswith('panels/source_data'):
            parent,stem=file.split('/',1)
            relative='panels/'+parent+'/results/'+stem
        if file.startswith("nested/"):
            relative = "figure2/source_data/nested_" + file.split("/")[1]
        relative+='.tsv'
        if not (ROOT/relative).exists():relative+='.gz'
        data=pd.read_table(ROOT/relative,float_precision='round_trip',keep_default_na=False,na_values=[''])
        for k in ['assay','endpoint']:
            if k in data:data[k]=data[k].replace({'ERa':'ERα'})
        for k in ['setting','context']:
            if k in data:data[k]=data[k].replace({'both':'Both settings'})
        summary.sources.add(relative)
        summary.add(key,title,note,data,group,freeze=freeze,sort=False)
    add('RNA increment','Fig. 2 • Change in discrimination on held-out scaffolds',
        'Equal weights for the 12 tasks. Reference denotes the structural model in Base. V8 as reference compares measured and predicted RNA directly. AP denotes average precision. Fold mean and within-fold estimates complement pooled AUROC.', 'F2/summary')
    add('RNA by task','Fig. 2a–d • Incremental discrimination in each assay and setting',
        'Each prediction is combined with the indicated structural model. V8 holds the validation choice against Q fixed across baselines. M uses the same 969 genes. The reference is the structural baseline unless V8 is specified.', 'F2/tasks')
    add('Eight model choices','Fig. 2b • Which predictor did validation select?',
        'Each row represents one outer test fold. The last eight columns give mean inner validation gains over the single QSAR across four folds. The held-out chemicals do not enter selection. Ties count all maximizers.', 'F2/selections')
    add('Selection checks','Fig. 2b • Tie resolution and retention of QSAR',
        'Each rule is applied only to the validation results. The change in AUROC compares the resulting score with the indicated structural baseline.', 'F2/sensitivity','Checks')
    add('CellGemma classifiers','Fig. 3f • Predicting an assay directly or through RNA',
        'Single denotes the RNA or direct model alone. Q and QS add its score to a structural predictor. Head and LabelLoRA target assay calls. CG and LoRA predict RNA. The Reference column specifies the comparator in each contrast.', 'direct/effects')
    add('CellGemma stopping','Supplementary Note 6 • Stopping epochs for assay training',
        'Patience rows record validation and the restored loss. Each refit uses the ceiling of the median selected epoch at the same seed and held-out block. The check of all validation trajectories is in Online Resource 4.', 'direct/training','Training',3)
    add('Adapted selection','Supplementary Table S13 • Does a larger choice of models help?',
        'Each pool is reselected for each structural baseline. Choose8, choose15 and choose17 specify the number of candidates. Gate retains structure alone when the best mean gain is non-positive. Change subtracts the reference score.', 'model_choice/selection_effects','Training')
    add('Adapted choices','Supplementary Table S13 • Outer-fold selections in each candidate pool',
        'Size counts model configurations. Each inner gain is a four-fold mean for the selected model. The 15 configurations include seven adaptations. Two variations in model inputs extend the pool to 17.', 'model_choice/choices','Training',3)
    add('RNA classifiers','Supplementary Table S14 • Eight fixed classifiers for each RNA source',
        'The RNA source and classifier vary independently. V8 applies the decisions in Eight model choices. Single gives standalone performance. Gain compares the combined score with structure and Vs LR1 compares classifiers at the same source.', 'readouts/effects','Training')
    add('Classifier contrasts','Supplementary Table S14 • Measured minus predicted RNA',
        'Paired across classifiers and tasks for both structural baselines. RNA choices are fixed as in Fig. 2b. The intervals use 2,000 scaffold draws.', 'readouts/paired','Training')
    add('Joint selection','Supplementary Note 12 • Joint choice of the virtual cell and classifier',
        'Q and QS select by added discrimination over the respective baseline. Standalone selects by RNA discrimination. Joint searches all 64 pairings. Classifier only fixes the family first. Measured selects among eight classifiers using measured landmarks.', 'readouts/chosen_effects','Training')
    add('Joint choices','Supplementary Note 12 • Model and classifier choices by fold',
        'Fixed LR searches the eight families at C = 1. Validation is the mean inner AUROC or mean inner gain under the specified rule. All outer test outcomes were excluded from these decisions.', 'readouts/selections','Training',3)
    add('Rank resolution','Fig. 4a,b,d • Can RNA resolve close structural scores?',
        'Adjacent pairs are disjoint. Score intervals use all opposite-label pairs in each test fold. Paired uses profiled training chemicals. Fraction gives ranking accuracy. Gain is relative to structure. Vs eight compares the two combined scores.', 'ranking/pairs')
    add('Similarity pairs','Supplementary Fig. S35a,b • Pairing by predicted activity or fingerprint similarity',
        'Mutual denotes reciprocal nearest neighbours. Greedy rules form disjoint pairs above the Tanimoto threshold. Correct is the mean within-task fraction. Arms are added to the ensemble. Counts refer to pairs.', 'ranking/neighbour_effects')
    add('Structure examples','Fig. 4e • Adjacent ranks in two stress assays',
        'The most similar eligible pair in each specified task, independent of the RNA results. The same decision rule is used for both assays. Each arm supplies the two predicted probabilities. The last columns identify molecular structures.', 'ranking/examples')
    add('Rank controls','Supplementary Note 11 • Structural reweighting and chemical ranking',
        'Fixed pairs of adjacent ranks. Structural only removes the RNA term from the combination. Frozen structure keeps the coefficient on the structural score fixed and adds the RNA term.', 'ranking/component_ranking','Checks')
    add('Pathway linkage','Supplementary Fig. S37a • Does recovery of assay-related pathways predict added value?',
        'Correlations across eight models within each task. Macro denotes the mean across tasks. The recovery weights are learned on training chemicals. Intervals resample scaffold groups jointly.', 'biology/pathway_link')
    add('Pathway recovery by task','Supplementary Fig. S37a • Recovery of biological responses in each test set',
        'Salience weights pathways by |2 × training AUROC − 1|. Equal uses uniform weights. Top10 uses the ten most discriminating pathways. The reference uses non-landmarks in a separate culture.', 'biology/pathway_recovery','Pathways')
    add('Pathway scores','Supplementary Fig. S37a • Discrimination on chemicals used for pathway evaluation',
        'Each reference and combined AUROC or average precision uses the subset with independent replicate information. Gain is the paired difference on these chemicals.', 'biology/pathway_effects','Pathways')
    add('Pathway weights','Supplementary Fig. S37a • Training weights for the 62 signatures',
        'Weights are calculated separately by task and outer fold. The number of chemicals used to estimate weights may differ from the number with independent profiles in a test fold.', 'biology/pathway_weights','Pathways',3)
    add('Dual activity','Fig. 5e,f • Group effects and within-pathway rankings',
        'Triplicate measurements allow an independent culture to be the reference in each rotation. Across pathways compares 62 group effects. Within pathway gives the mean rank correlation across chemicals. Within status restricts ranking to a given activity group.', 'biology/stress_independent')
    add('Dual pathways','Fig. 5e • Pathway effects for dual actives versus double negatives',
        'The reference uses non-landmark genes from an independent culture. Each effect compares the two activity groups. Rho measures agreement in the chemical ordering for one pathway.', 'biology/stress_individual','Pathways')
    add('Shared settings','Supplementary Fig. S34 • Same training and test chemicals in both settings',
        'The classifier is fitted on chemicals shared by the two screens. F minus H compares MCF-7 at 6 h with HepaRG at 24 h. V8 selection is repeated separately within each screen.', 'biology/shared_settings','Checks')
    add('Stress comparisons','Supplementary Fig. S34 • Stress response and assay specificity',
        'The two assay classifiers use their original training labels. Analysis specifies the test groups. Gain compares with the same structural ensemble. Vs selected compares with V8.', 'biology/shared_stress','Checks')
    add('Reranking yield','Fig. 6a–c • Active calls gained and lost at fixed test capacity',
        'Select All in Design for the main comparison. All extends structural fitting and calibration. Combined scores use paired RNA. Counts sum over test lists. Rates average over tasks. Unique actives counts distinct parent chemicals with at least one recovered positive.', 'ranking/screens')
    add('Testing capacity','Fig. 6d • Screening yield at seven testing capacities',
        'Cutoff retains the leading half of each test list and reranks the next group. The alternative ranks all candidates. Percent specifies the quota in each task. Gain is the change in active calls per 100 tests averaged over tasks.', 'ranking/budget')
    add('Ranking reversals','Fig. 4c and Supplementary Fig. S35c,d • Corrections and new errors',
        'Corrected and spoiled are fractions of all pairs. Change is their sum and net their difference. Success divides corrected by change. Task means precede division. Undefined fractions are blank. Each d_ field is relative to the eight-model selection.', 'ranking/order_changes','Figures',3)
    add('Matched pathway tests','Fig. 5b and Supplementary Fig. S38 • Assay-matched ranking and discrimination',
        'Common16 selects shared pathways. Screen16 uses each training screen separately. Gaps are measured minus the specified source. Macro averages the six assays. MCF7_minus_HepaRG reports the paired difference. Omit excludes the largest group from the test.', 'biology/controlled_effects','Figures',3)
    add('Common training sets','Fig. 5b • Pathway repeatability in training chemicals',
        'The two correlations use complete triplicates from the same training chemicals. Selection retains the 16 highest means. Inner 0 indicates the outer fit. Inner 1–4 also exclude the stated calibration block.', 'biology/controlled_panels','Pathways',3)
    add('Pathway readouts','Supplementary Fig. S38 • Ordering actives before adding structure',
        'Pathway classifiers alone. Correct is accuracy over within-fold pairs with opposite calls. Close restricts the QSAR gap to ≤0.01. Gaps subtract the row from measurements. Structure rho is the rank correlation with the ensemble within each test fold.', 'biology/readout_order','Pathways',3)
    add('Within assay classes','Supplementary Fig. S38 • Score agreement within active and inactive groups',
        'Correlations between the pathway classifier and QSAR. Overall groups by fold, within call by fold and observed class. Minus measured is the row value less the measured correlation. Eligible counts rows in strata with at least two chemicals.', 'biology/within_call','Pathways',3)
    add('Repeatable rankings','Supplementary Fig. S36 • Training repeatability and out-of-fold rank recovery',
        'Repeat compares two independent non-landmark cultures. M2 uses the other two cultures for measured landmarks. Mean8 averages eight correlations. Groups refer to training ranks. Level labels give nominal µM. Integrated averages concentrations before pathway scoring.', 'biology/repeatability','Pathways',3)
    add('Repeatability sensitivity','Supplementary Note 18 • Pathway ordering without the largest scaffold',
        'As in Repeatable rankings, after excluding the most frequent scaffold from both training-set pathway selection and evaluation. Fitted virtual cell parameters are unchanged.', 'biology/repeatability_omit','Checks',3)
    add('Fold repeatability','Supplementary Note 18 • Pathway selection by outer fold',
        'Training rho averages the three training culture pairs. The remaining source columns give test-fold rank agreement. Ordering uses training data only. The top group contains 16 pathways.', 'biology/repeatability_paths','Pathways',3)
    add('Common variation','Supplementary Fig. S36d • Decomposition of rank agreement',
        'First and other sum to total. First is the contribution along the leading training component. Other is the contribution in orthogonal directions. Omit excludes the largest scaffold from component estimation and evaluation.', 'biology/components','Pathways',3)
    add('Pathway loadings','Supplementary Note 18 • Leading component in the training set',
        'Weight gives one element of the first eigenvector. Train PC1 and PC2 are fractions of training rank variation along the first two directions.', 'biology/directions','Pathways',3)
    add('Signature classifiers','Supplementary Fig. S37b,c • Does selecting repeatable signatures improve activity prediction?',
        'Changes in AUROC and average precision over Q or QS. Vs62 and vs969 compare the 16-pathway change to 62 pathways and 969 genes. Null as large counts matched panels with at least as large a gain, out of 50.', 'biology/pathway_utility','Pathways',3)
    add('Pathway controls','Supplementary Fig. S37c • Classifiers based on randomly sampled pathways',
        'Fifty panels of 16 pathways match the training-set number of Hallmark and PROGENy signatures. Each measurement gives a difference from the indicated baseline. Sample is the draw index.', 'biology/pathway_random','Pathways',3)
    add('Complete cultures','Supplementary Fig. S37d • Pathway ranks and added discrimination on the same chemicals',
        'Held-out records with complete triplicates. The classifier uses the 16 most repeatable training pathways in each screen. Measurements use two cultures for classification and the third as reference. Gaps are measured minus the specified source.', 'biology/matched_response','Pathways',3)
    add('Study transfer','Supplementary Fig. S39a • Pathway recovery in a second HepaRG study',
        'Shared and aligned compare the two studies. New and strict compare scores with the external measurements. Only the shared and aligned comparisons separate cultures for measured RNA. Target identifies the source of reference ranks.', 'transfer/transfer_ranks','Pathways',3)
    add('Transfer ties','Supplementary Note 20 • Ties and variable predictions',
        'Undefined counts constant pathway rankings. Rho includes them as zero. Nonconstant rho excludes them. Tied fraction averages within-ranking proportions. The reference uses non-landmark genes from the second series.', 'transfer/transfer_resolution','Checks',3)
    add('Transfer to new scaffolds','Supplementary Fig. S39b • Assay discrimination for new external chemicals',
        'Each comparison uses 835 genes. V8 retains the original model choices in ARE and MMP. Same requires an identical structure in the label inventory. The additional p53 assay has no selection. Gain is relative to the indicated QSAR.', 'transfer/external_effects','Checks',3)
    add('Calibrating lists','Supplementary Table S16 • Structural calibration and list selection',
        'Expanded is Fig. 6. Matched recalibrates the expanded structural reference on paired records. Fixed retains its original logit. Paired restricts both training and calibration. Gain averages task changes per 100 tests. Pooled gain combines all counts first.', 'ranking/matched_calibration','Screening',3)
    add('Testing two assays','Supplementary Fig. S40 • Joint and separate testing for ARE and MMP',
        'Common uses 582 chemicals. Omit excludes the largest scaffold. Complete uses all parents with both calls per setting. Observed gives counts or means across settings. Rate and all differences use 100 tests. Counts are blank for unequal denominators.', 'ranking/paired_assays','Screening',3)
    add('Calls gained and lost','Supplementary Fig. S40a • Activity in the other stress assay',
        'Original screening lists. Other call is 1 for active, 0 for inactive and −1 if the other assay lacks a call. Counts refer to a test in a specific task. Negative net values denote more displaced than newly recovered active calls.', 'ranking/paired_turnover','Screening',3)

    add('Ranks across cultures','Supplementary Table S17 • Do judgements on close pairs recur across cultures?',
        'One uses the mean over single test cultures. Three uses three cultures. Agreement compares RNA contributions alone. Same indicates identical calls. Unlinked excludes shared scaffold groups. Accuracy uses the original QSAR logit plus each RNA term.', 'ranking/culture_orders','Checks',3)
    add('Pooled cutoffs','Supplementary Note 21 • One ranking across five outer test folds',
        'Within each task, all test scores share a cutoff. The original fold-specific calibration and model choices are unchanged. Gains are active calls per 100 tests over structure. Vs eight compares each strategy with the selected predictor.', 'ranking/pooled_cutoffs','Screening',3)
    add('Repeated reversals','Supplementary Note 22 • How much overlap follows from marginal rates?',
        'Fractions of opposite-call pairs. Expected uses the two reversal rates within each task, fold, training position and initial QSAR outcome. Net subtracts new errors from corrections. Excess subtracts expected from observed.', 'ranking/culture_margins','Checks',3)

    add('Calibration sensitivity','Supplementary Note 12 • Sensitivity to the construction of calibration scores',
        'Separate_stopping omits each calibration block from graph stopping. Separate_selection also omits the block from structural model selection. Gain uses structure as the reference. Change uses the original eight-model choice. Hits count assay calls and rates weight all tasks equally.', 'nested/effects','Checks',4)
    add('Calibration choices','Supplementary Note 12 • Predictors selected in the original and repeated comparisons',
        'Each model column gives mean validation gain over the single QSAR. For each rule, validation and test blocks remain held out. Ties count the maximizers at 12 decimal places. The first maximizer in Fig. 2a is retained.', 'nested/choices','Checks',4)
    add('Structural choices','Supplementary Note 12 • Structural configuration for each calibration block',
        'Inner gives the validation block. Calibration identifies the block receiving a score. Fixed uses the other three blocks relative to validation. Reselected uses only the two remaining blocks. N counts chemicals in the calibration block.', 'nested/configurations','Checks',4)
    add('Calibration gains','Supplementary Note 12 • Matched gains in each inner validation block',
        'Each inner block is held out of the full selection and calibration process. QSAR identifies the structural model used to score the validation block. The rules differ in how the scores for calibration are obtained on the other blocks.', 'nested/validation','Checks',4)
    add('Profile exchange','Supplementary Fig. S41 • Agreement across pathways after exchanging chemical profiles',
        'Observed is Spearman correlation across 62 group contrasts. Exchange permutes profiles within the indicated strata. Random matches the number crossing groups per fold. P025 and P975 describe exchanges. Difference subtracts the exchange median from the original correlation. Blank correlations are undefined.', 'biology/profile_exchange','Pathways',5)
