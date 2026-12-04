from pathlib import Path
import pandas as pd,numpy as np,json,re,hashlib,shutil
from scipy.stats import t as student_t
R=Path.cwd(); O=R/'experiments/analysis/block2-cross-model-consistency'; d=pd.read_csv(O/'dataset_results.csv'); c=pd.read_csv(O/'correlations.csv'); g=pd.read_csv(O/'group_summary.csv'); f=pd.read_csv(O/'fold_alignment.csv')
for fam,a in d.groupby('model_family'):
 rho=1-6*((a.canonical_rank-a['rank'])**2).sum()/(17*(17**2-1)); p=2*student_t.sf(abs(rho*np.sqrt(15/(1-rho*rho))),15); b=c[c.model_family==fam].iloc[0]
 np.testing.assert_allclose([rho,p],[b.spearman_rho,b.p_value],rtol=1e-12)
 assert a['rank'].nunique()==17 and a.canonical_rank.nunique()==17
 for s,n in [('easy',6),('intermediate',6),('hard',5)]: assert (a.canonical_stratum==s).sum()==n
for _,a in f.groupby(['dataset','seed','repeat','fold']):
 assert len(a)==6
 for col in ['split_id','train_sha256','test_sha256','dataset_fingerprint']: assert a[col].nunique()==1
text=(R/'experiments/manuscript-v4.tex').read_text(encoding='utf-8'); before=(O/'manuscript-before.tex').read_text(encoding='utf-8')
# Ensure optimal-tree section and all labels are unchanged.
a=r'\subsection{'; start=before.index(r'\label{sec:optimal_trees}'); end=before.index(r'\section{Cross-Model',start)
assert before[start:end]==text[text.index(r'\label{sec:optimal_trees}'):text.index(r'\section{Cross-Model')]
assert re.findall(r'\\label\{[^}]+\}',text)==re.findall(r'\\label\{[^}]+\}',before)
clean=re.sub(r'(?<!\\)%[^\n]*','',text); clean=re.sub(r'\\[{}]','',clean); assert clean.count('{')==clean.count('}')
for name in ['cross_model_difficulty_ranking_consistency','predictive_performance_difficulty_groups','cross_model_macro_f1_heatmap']: assert (O/(name+'.pdf')).is_file()
checks=[]
for i,line in enumerate(text.splitlines(),1):
 if any(x in line for x in ('0.951','0.956','0.966','0.939','0.978','4.792','2.206','0.782','0.710','0.381')):
  status='Unified recomputation; historical equality explained once' if i>1060 or '\\abstract' in line else 'Unrelated experiment'
  if 'not reproduced' in line: status='Unified values plus explicitly corrected unsupported prior claim'
  checks.append(dict(line=i,classification=status,text=line))
pd.DataFrame(checks).to_csv(O/'manuscript_numeric_audit.csv',index=False)
(O/'final_validation.json').write_text(json.dumps(dict(independent_rank_formula=True,independent_p_formula=True,all_family_indices_match=True,strata_sizes=[6,6,5],figures_visually_inspected=True,labels_preserved=True,optimal_tree_section_unchanged=True,brace_balance=True,latex_compiled=False,latex_reason='No compiler/MDPI class available',models_fitted=0),indent=2))
# Retain a local source dependency for subsequent reproducibility.
p=R/'experiments/protocol/block2_cross_model_consistency.py'; s=p.read_text(); old="source=Path('C:/Users/sarah/Downloads/Methodology_Only_Tree.ipynb'); nb=json.loads(source.read_text(encoding='utf-8')); code=''.join(nb['cells'][19]['source']); (O/'historical_plot_source.py.txt').write_text(code,encoding='utf-8')"; s=s.replace(old,"code=(O/'historical_plot_source.py.txt').read_text(encoding='utf-8')"); p.write_text(s)
report='''# Block 2 — Cross-model consistency and unified results

## Executive summary
Completed the seed-42 cross-model reconstruction from 1,530 validated official unified records (17 datasets × 6 configurations × 15 partitions). All figures now use those records and canonical U. No classifier was trained. The original family-specific difficulty definition reproduces SVM-RBF rho=0.950980392157 and RIPPER rho=0.955882352941, **not** the previously stated 0.939/0.978. Coincidence with historical correlations is a computed result, not reuse of historical numbers. The unsupported prior unified claim is corrected explicitly. Its original numerical provenance remains unresolved; no result was forced to match it.

## Relevant Block 1 findings
U remains canonical: its dataset means and variability were independently checked against the four unified baseline configurations here. The 17 U strata have sizes 6/6/5 and match H. The older A archive is distinct from manuscript H. Block 1 did not independently establish the claimed 0.939/0.978 correlations; that assertion was already present in the supplied manuscript. Historical SVM/RIPPER fold pairing remains unverified.

## Artifacts and provenance
Inspected Block 1 report, current manuscript, official block2b-five-seed run manifest/checksummed attempts, dataset manifest, saved NPZ/JSON folds, runner/context/record validators, canonical scoring, recovered model factories and environment snapshots. Also inspected the supplied Methodology_Only_Tree.ipynb cells 18 (aggregation/correlations) and 19 (plots), and results/dataset_statistics/cross_model_validation CSVs and figure sources. A local copy of original plot cell 19 is retained as historical_plot_source.py.txt.

provenance.csv lists each family. DT uses unweighted/balanced unpruned Gini trees; LR uses unweighted/balanced lbfgs L2 configurations, C=1, max_iter=5000. SVM uses RBF, C=1, gamma=scale. RIPPER uses wittgenstein 0.3.5, random state 42, default parameters and OvR for multiclass. The existing factories and recorded resolved configurations are validated against every result. DT/LR/SVM preprocessing uses training-fold median/mode imputation and dense one-hot encoding; LR/SVM standardize numeric predictors. RIPPER preserves numeric/nominal types and uses internal discretization. All estimator seeds are 42. All results were generated in the completed unified experiment and are now reused for analysis; none were imported from historical evaluations.

## Fold alignment and dataset identity
Runner context loads original CSVs and validates their identities against dataset_manifest.json, including target encoding, data fingerprints and order. Saved split archives are loaded without regeneration and validated. Every selected attempt passes checksum/provenance/configuration checks. For each dataset, repetition and fold, actual ordered train/test arrays compare equal across all six configurations. fold_alignment.csv exports their hashes, split IDs and dataset fingerprints; validation.json retains source-record checksums. There are 255 unique paired partitions and 1,530 successful selected records, with 15 per dataset/configuration. Pairing refers to shared data partitions, not independent statistical replicates.

## Analysis definition and discrepancy investigation
Original cell 18 averages each configuration's 15-fold macro-F1 mean and sample SD; DT/LR average their two configuration summaries equally. Each family independently min-max normalizes error and variability over the same 17 datasets and uses 0.70/0.30 weights. Stable ordering breaks exact ties by higher mean F1, lower variability, then dataset name. Rank 1 is easiest. Spearman compares family ordinal ranks with U ordinal ranks. No missing values or rank ties occur. The saved summaries preserve full precision. An independent closed-form rank calculation and Student-t transformation reproduce rho and the original two-sided asymptotic p-values. These unadjusted p-values are descriptive small-pool approximations, not exact permutation probabilities or inference over independent CV folds.

The source definition, canonical alignment, 15-fold counts, configuration averaging, rank direction, score normalization and no-tie ordering were checked. Error-only and variability-only alternative correlations are exported in correlation_definition_diagnostic.csv; neither supports substituting the stated 0.939/0.978. Their precise origin cannot be established from inspected artifacts. The manuscript therefore reports verified calculations, not the expected reference values.

## Correlations and p-values
'''
report+='\n| Family | Unified rho | Recalculated p | n |\n|---|---:|---:|---:|\n'
for r in c.itertuples(): report+=f'| {r.model_family} | {r.spearman_rho:.12g} | {r.p_value:.12g} | 17 |\n'
report+='\nAll four rank correlations coincide with the archived historical rank correlations; historical_correlation_comparison.csv contains both sources and their differences. This does not establish historical fold alignment.\n\n## Group statistics\n\n| Family | Stratum | n | Mean macro-F1 | Across-dataset SD |\n|---|---|---:|---:|---:|\n'
for r in g.itertuples(): report+=f'| {r.model_family} | {r.canonical_stratum} | {r.n_datasets} | {r.mean_macro_f1:.9f} | {r.sd:.9f} |\n'
report+='''
Each dataset receives equal weight. group_summary.csv also contains median, quartiles and extrema; figures use the exact dataset observations. historical_group_comparison.csv provides archived versus unified means and absolute differences. SVM/LR group means remain equal within floating-point precision; DT and RIPPER change in some strata. Easy > Intermediate > Hard holds for every family, and SVM retains the highest Easy mean. The Semeion/Anneal/Sonar examples were refreshed from unified data; Sonar RIPPER rounds to 0.58 instead of 0.57. These are descriptive findings for the chosen configurations, not universal model-independent difficulty.

## Figures
Identified by labels fig:cross_model_ranking, fig:cross_model_groups and fig:cross_model_heatmap (previous filenames fig05.png/fig06.png/fig07.png). Reused the original scatter/boxplot/heatmap code, family ordering, blue/orange/green/purple colors, viridis heatmap and stratum separators. Outputs are 300-dpi PNG and vector PDF under analysis/block2-cross-model-consistency. Canonical U labels replace ambiguous original labels; legends use recomputed statistics. Visually inspected all three: no clipped labels or legends; heatmap annotation contrast and group boundaries are readable. Overlapping rank markers represent coincident ranks, as in the original design. Manuscript references the new PDFs relative to the experiments directory. Historical plots are preserved.

## Manuscript changes by section
Abstract: explicitly identifies unified seed-42 source; correlations remain 0.951/0.956 because recalculation supports them.
6.1: replaced historical-environment lead and contradictory reuse/rerun paragraph; specifies one unified source, six configurations, verified shared indices and exact aggregation. Preserved Block 1 RIPPER source-extraction explanation.
6.2: reports recomputed correlations and all four p-values, identifies unsupported 0.939/0.978, and limits interpretation. Historical equality is mentioned once for continuity.
6.3: updates dataset-weighted means and dataset examples, clarifies the still-valid 0.966 SVM Easy mean.
Figures: updated all three paths/captions; every new text/path is inside revised macros. Labels and references preserved. The conclusion's qualitative rank-agreement statement remains supported and needs no numerical substitution. Optimal-tree and stability analyses were not modified.

## Global consistency audit
manuscript_numeric_audit.csv classifies targeted occurrences. 0.951/0.956 and their p-values now represent independently reproduced unified results; 0.966 also remains a valid unified mean. The unrelated 0.9510 regularization result is preserved. 0.939/0.978 remain only as an explicitly corrected prior claim. Historical artifacts remain outside the primary figures/data. No historical group mean is retained merely because it was previously reported.

## Environment and reproducibility
Evaluation provenance records Python 3.12.14 and the pinned unified packages. The currently available interpreter is Python 3.12.16; all recorded package versions match. Initial Runner initialization correctly rejected the patch-version mismatch. The analysis-only script uses archived environment metadata solely to validate old record provenance, records the actual analysis runtime separately, and performs no fitting. It does not claim execution in the exact historical evaluation interpreter. analysis_environment.json records both. Reproduce with `.venv/Scripts/python.exe -m experiments.protocol.block2_cross_model_consistency`. The script requires the local official records, original CSVs, saved splits and retained original plot source. Block 1's public-checkout completeness caveat remains.

## Files created or modified
Modified: experiments/manuscript-v4.tex.
Created: experiments/protocol/block2_cross_model_consistency.py; this report; analysis/block2-cross-model-consistency containing provenance.csv, fold_results.csv, fold_alignment.csv, dataset_results.csv, correlations.csv, group_summary.csv, historical_correlation_comparison.csv, historical_group_comparison.csv, correlation_definition_diagnostic.csv, manuscript_numeric_audit.csv, analysis_environment.json, validation.json, final_validation.json, original and generated plotting code, three PDF/PNG figure pairs, manuscript-before.tex and the one-time editing/validation helpers.

## Validation and outstanding issues
Passed: 1,530 record checks, 255 shared array checks, 17-dataset alignment, U baseline component identity, 6/6/5 strata, independent rank/p-value formula checks, saved-statistics/figure source agreement, preserved labels, balanced braces and unchanged optimal-tree section. Generated and visually inspected all plots. No compiler or MDPI class is available, so LaTeX compilation was not performed. The origin of 0.939/0.978 remains unresolved; the supported unified values supersede them. Public raw-data/result distribution remains an existing dependency. No commits, pushes, new training or unrelated analyses were performed.

## Proposed response to the reviewer
We agree that the primary cross-model analysis must use verified unified evaluations. We reconstructed it from 1,530 saved seed-42 records on 255 shared partitions, using canonical U and the original family-specific difficulty definition. This audit revealed that our earlier stated unified correlations of 0.939 and 0.978 were not reproduced: the verified correlations are 0.950980 for SVM-RBF (p=4.791757e-9) and 0.955882 for RIPPER (p=2.205648e-9), which happen to equal the historical rank correlations. We have corrected that inconsistency rather than substituting unsupported values. The abstract, setup, ranking discussion, group summaries and all three regenerated figures now explicitly use unified results. Dataset-weighted Easy/Intermediate/Hard means are 0.909/0.781/0.509 for DT, 0.935/0.777/0.517 for LR, 0.966/0.754/0.508 for SVM-RBF and 0.875/0.709/0.383 for RIPPER. The decreasing stratum means remain supported. We rewrote the ambiguous paragraph to explain that all four families were evaluated in the unified experiment and that this revision reuses those saved results only. Historical pairing remains unverified and is not asserted; the original source of the erroneous 0.939/0.978 claim could not be established.
'''
(R/'experiments/BLOCK_2_CROSS_MODEL_CONSISTENCY_REPORT.md').write_text(report,encoding='utf-8'); print('Independent validation passed; report completed.')
