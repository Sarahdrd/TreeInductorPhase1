from pathlib import Path
import pandas as pd,numpy as np,re,json
R=Path.cwd();O=R/'experiments/analysis/block4-stability-selection';p=R/'experiments/manuscript-v4.tex';t=p.read_text(encoding='utf-8');rev=lambda s:r'\revised{'+s+'}'
a=t.index('To examine how component weighting affects');b=t.index('\n\n',a);t=t[:a]+rev(r'The mixed-weight analysis reweights fixed U normalized components and compares each resulting ranking and 6/6/5 partition with U at $\alpha=0.70$. The single-component endpoints remain an explicitly historical H analysis, separate from the five-weight grid.')+t[b:]
# Explicitly identify preserved historical rank trajectory image, no unsupported unified provenance.
a=t.index(r'\caption{Predictive-difficulty rank trajectories');b=t.index('\n',a);t=t[:a]+r'\caption{'+rev(r'Historical seed-specific predictive-difficulty rank trajectories, retained as a historical illustration. Dashed lines mark the 6/6/5 boundaries. Unified per-seed rank statistics and U-referenced seed agreement are reported separately in the text and stability tables; this historical image is not relabeled as a unified result.')+'}'+t[b:]
p.write_text(t,encoding='utf-8')
s=pd.read_csv(O/'stability_summary.csv');g=pd.read_csv(O/'weight_assignments.csv');m=pd.read_csv(O/'weight_metrics.csv');hu=pd.read_csv(O/'H_U_perturbation_comparison.csv');se=pd.read_csv(O/'seed_metrics.csv')
for ref in ['H','U','F']:
 a=g[g.reference==ref];assert len(a)==85 and a.groupby('alpha').size().eq(17).all();assert a[a.alpha==.7].matches.all()
 counts=a.groupby('dataset').matches.sum();np.testing.assert_array_equal(s.set_index('dataset').loc[counts.index,ref+'_weight_count'],counts);assert counts.between(1,5).all()
# All updated canonical table counts and unchanged F counts verified in order.
for label,col in [('table:difficulty_ranking','U_weight_count'),('tab:seed_weight_label_stability','F_weight_count')]:
 a=t.index(r'\label{'+label+'}');b=t.index(r'\end{table}',a); rows=[x for x in t[a:b].splitlines() if re.search(r'[1-5]/5',x) and '&' in x]
 assert len(rows)==17
 for line,(_,r) in zip(rows,s.sort_values('U_rank').iterrows()):assert int(re.findall(r'([1-5])/5',line)[-1])==r[col]
clean=re.sub(r'(?<!\\)%[^\n]*','',t);clean=re.sub(r'\\[{}]','',clean);assert clean.count('{')==clean.count('}')
# Inventory restricted to stability artifacts; numbers remain provisional until compilation.
inventory=[]
for label,ref,source,weights,seeds in [('table:difficulty_ranking','U; DT-only historical H','stability_summary.csv','.51,.60,.70,.80,.90','7,21,42,84,123'),('tab:weight_sensitivity','U','weight_metrics.csv','.51,.60,.70,.80,.90','42'),('tab:score_ablation','H','historical manuscript/characterization outputs','0,1','42'),('tab:seed_weight_label_stability','U seed reference; F weight reference','stability_summary.csv','.51,.60,.70,.80,.90','7,21,42,84,123'),('fig:cv_seed_rank_stability','historical seed reference','fig02.png (not present in this checkout)','0.70','7,21,42,84,123')]:
 inventory.append(dict(latex_label=label,number='Provisional: locate by label; compilation unavailable',reference=ref,grouping=ref,saved_result=source,evaluation_environment='H: Python 3.11.5/sklearn 1.3.0; U/F: Python 3.12.14/sklearn 1.9.0',analysis_environment='Python 3.12.16; see validation.json',seeds=seeds,weights=weights,script='experiments/protocol/block4_stability_selection.py for reconstructed tables',reproducibility='Saved local inputs required; figure external/missing' if label.startswith('fig:') else 'Reconstructed tables reproducible from saved components; historical inputs may be untracked'))
pd.DataFrame(inventory).to_csv(O/'block5_stability_provenance.csv',index=False)
measures=[('Canonical weight agreement','U','weights',5,'A_U=sum_alpha I[g_U(alpha)=g_U(.70)]','yes'),('Five-seed weight agreement','F','weights',5,'A_F=sum_alpha I[g_F(alpha)=g_F(.70)]','yes'),('Seed agreement','U','partition seeds',5,'B_U=sum_seed I[g_seed(.70)=g_U(.70)]','yes, seed42'),('Seed rank correlation/displacement','U','four alternative seeds',4,'Spearman(rank_seed,rank_U); mean/max absolute displacement','reference excluded'),('U versus F','U','aggregation',1,'rank correlation/displacement and label changes','not a count grid'),('Endpoint ablation','H','component removal',2,'alpha=0 or 1 versus H(.70)','no')]
pd.DataFrame(measures,columns=['measure','reference','perturbation','settings','definition','reference_included']).to_csv(O/'measure_inventory.csv',index=False)
report='''# Block 4 — Stability measures and dataset selection

## Executive summary
Both weight-agreement measures are now explicitly defined in Methods, with U as the default canonical reference and F as complementary. Independent reconstruction found a material H-to-U sensitivity change: at alpha=0.60, U preserves Sonar's Hard label and Parkinsons' Intermediate label, unlike H. Consequently canonical Sonar agreement is **2/5**, not historical 1/5; Parkinsons is **4/5**, not historical 3/5. F counts remain unchanged (Sonar 4/5). Table 3, the mixed-weight table, Methods, abstract and associated discussion were corrected. No training or full manuscript-wide provenance table was introduced.

## Prior blocks and inspected artifacts
Read the Block 1–3 reports. U remains canonical, H historical and F supplementary. Preserved the verified cross-model section and optimal-tree statistical results/claims. Found a stale Methods paragraph asserting H remained canonical and recommending direct F adoption; this conflicted with Block 1 and has been replaced. Inspected protocol/block5_analysis.py (older experimental Block 5, not current revision Block 5), block3_analysis.py and canonical_scoring.py, historical profile, unified U/F/per-seed exports, seed_model_statistics.csv, archived weight_stability.csv and manuscript stability locations. Historical artifacts remain intact.

## Characterizations and construction of F
H comes from results/new_characterization_experiments/tables/dataset_experimental_profile.csv, generated by New_Characterization_Experiments.ipynb; it is distinct from older archive A. U and F come from experiments/analysis/block3-five-seed-v1, generated by protocol/block3_analysis.py from the unified evaluations. All use the same 17 eligible datasets and four equally weighted configurations: unweighted/balanced unpruned DT and unweighted/balanced LR. Each seed uses three repetitions of stratified five-fold CV; model seeds remain 42. H and U use partition seed 42; F uses 7,21,42,84,123.

For every dataset/model/seed, compute mean macro-F1 and sample SD across 15 folds (ddof=1). F averages these means and within-seed SDs across five seeds and then four models, before forming error=1-mean F1. This construction was independently verified against saved model summaries. F is not mean score, mean rank, pooled 75-fold SD or majority-vote labeling. Each characterization separately min-max normalizes error and variability on its own pool extrema. Nominal weights are 0.70/0.30. Sorting uses ascending score, descending F1, ascending variability and dataset name, with exact ties and stable ordering. Rank groups are 6/6/5. H evaluation metadata records Python 3.11.5/sklearn 1.3.0; U/F record Python 3.12.14/sklearn 1.9.0. Reconstruction runs under Python 3.12.16 with the currently recorded packages in validation.json; this does not change historical evaluation provenance.

## Definitions and measure inventory
For C in {U,F}, fixed characterization-specific normalized components are reweighted on W={0.51,0.60,0.70,0.80,0.90}; the pool is reranked and repartitioned each time. A_d^C=sum over W of I[g_d^C(alpha)=g_d^C(0.70)], and a_d^C=A_d^C/5. Both counts include the reference and range 1–5. One is guaranteed; 1/5 means nominal-only agreement, not a confidence/probability statement. F agreement does not count agreement with U.

B_d^U counts seed-specific unified labels at alpha=.70 matching U over S={7,21,42,84,123}. Reference seed42 is included. This differs from weight perturbation and from aggregation into F. Seed rank statistics compare the four alternative seeds with U, excluding seed42 from aggregate ranges. U/F rank comparisons assess aggregation rather than repeated perturbations. Endpoint ablation remains H-derived, uses alpha=0/1 and is excluded from five-weight counts. measure_inventory.csv records definitions and denominators.

The existing older block5_analysis implementation also exports F-referenced seed and combined 25-setting diagnostics. These are not the counts printed in manuscript Table A3; they were inspected, not substituted for U-referenced seed agreement or introduced as new manuscript measures.

## Reconstructed mixed-weight metrics
'''
report+='\n| Reference | alpha | rho | Changed labels | Mean rank displacement |\n|---|---:|---:|---:|---:|\n'
for r in m.itertuples():report+=f'| {r.reference} | {r.alpha:.2f} | {r.rho:.6f} | {r.changes} | {r.mean_displacement:.6f} |\n'
report+='\n## Dataset-level comparison\n\n| Dataset | H weights | U weights | F weights | Seeds matching U |\n|---|---:|---:|---:|---:|\n'
for r in s.itertuples():report+=f'| {r.dataset} | {r.H_weight_count}/5 | {r.U_weight_count}/5 | {r.F_weight_count}/5 | {r.seed_count_U}/5 |\n'
report+='''
Fourteen datasets have equal U/F weight counts; Balance Scale, Parkinsons and Sonar differ. Semeion, Ionosphere, Balance Scale, Parkinsons and Sonar vary under both weight protocols (counts below 5); this describes observed variation without defining an arbitrary stable/unstable threshold. H_U_perturbation_comparison.csv records all per-weight rank and label differences, rather than inferring them from nominal equivalence. weight_assignments.csv and stability_summary.csv contain scores, ranks, labels and every weight assignment. The U nominal profile is preserved. F counts match the archived five-seed weight_stability.csv exactly.

## Sonar reconstruction
H and U reference labels are Hard; F is Intermediate. At weights .51/.60/.70/.80/.90:
- H labels: Intermediate/Intermediate/Hard/Intermediate/Intermediate; agreement 0/0/1/0/0 = 1/5.
- U labels: Intermediate/Hard/Hard/Intermediate/Intermediate; agreement 0/1/1/0/0 = 2/5.
- F labels: Intermediate/Intermediate/Intermediate/Hard/Intermediate; agreement 1/1/1/0/1 = 4/5.

sonar_details.csv supplies full scores, ranks and indicators. The common grid and denominator do not imply a common reference or predictive components. The H historical value and F value were both valid; adoption of U requires recomputation and changes the canonical value. Both reference-label differences and responses to reweighting explain the U/F distinction.

## Seed sensitivity
Reconstructed alternative-seed rho values range 0.987745–0.992647, mean 0.990196, with maximum displacement two. Anneal retains U in 4/5 seeds, Parkinsons 2/5 and Sonar 1/5; all other 14 retain it in all five. These agree with manuscript numerical claims. U/F differ only in Parkinsons/Sonar labels, plus within-stratum rank exchange Credit Approval/Ionosphere. The historical fig02.png was unavailable for independent image verification; its caption now explicitly identifies it as a historical illustration, not a newly verified unified graphic. Its missing asset and provenance verification are handed off to Block 5.

## Dataset selection guidance
Default membership comes from U. Consult U weight agreement and U-referenced seed agreement with scores/ranks when choosing canonical representatives. Use F and F weight agreement to assess alternative aggregation/grouping in downstream sensitivity analyses. Do not automatically substitute F or exclude low-count datasets. More consistent representatives may suit separated groups; boundary cases may suit uncertainty investigations. No mandatory threshold is imposed. All labels remain conditional on models, protocol, formulation and pool.

## Manuscript changes and before/after explanations
Methods previously defined only F weight agreement while a stale paragraph called H canonical; now a common C-indexed equation defines U and F counts and a separate equation defines seed agreement. F construction and default selection are explicit.
Table 3 previously used historical weight counts under ambiguous 'Weights kept'; now it uses verified U counts and A_U/5, alongside B_U/5. Sonar changes 1→2 and Parkinsons 3→4. Canonical score/rank/labels are unchanged.
The mixed-weight table now reports U metrics, including zero label changes at .60. Its old claim that every non-reference weight changes labels was corrected. H endpoint ablations are explicitly separated, not silently relabeled.
Table A3 retains verified F counts, changes H labeling to equivalent canonical U labeling for seed agreement, and clearly names A_F/5. Results explain Sonar; the abstract changes canonical weight agreement from one to two of five. The full cross-model and optimal-tree results sections remain unchanged. method_changes.json records before/after paragraphs.

## Block 5 handoff
block5_stability_provenance.csv inventories only directly relevant stability tables and figure, with labels, sources, references, grids, evaluation versus analysis environments and reproducibility caveats. Numbering is provisional because compilation is unavailable; labels are authoritative. No manuscript-wide provenance table has been constructed or inserted. Missing historical trajectory image, exact compiled numbering, historical endpoint input packaging and general public-checkout completeness remain Block 5/build concerns.

## Files and validation
Created experiments/protocol/block4_stability_selection.py; this report; analysis/block4-stability-selection containing weight_assignments.csv, stability_summary.csv, weight_metrics.csv, H_U_perturbation_comparison.csv, seed_metrics.csv, sonar_details.csv, measure_inventory.csv, block5_stability_provenance.csv, validation.json, final_validation.json, method_changes.json, manuscript-before.tex and editing/report helpers. Modified only experiments/manuscript-v4.tex among existing files.

Reproduce from repository root with `.venv/Scripts/python.exe -m experiments.protocol.block4_stability_selection`. Passed: 17-dataset pool, F predictive-summary reconstruction, 85 assignments per characterization, nominal self-agreement, bounds 1–5, per-assignment count reconstruction, archived F counts, updated canonical and appendix table counts, preserved labels and brace balance. No training or solver evaluation occurred. Full original-fold checks from prior blocks were not repeated; this reconstruction uses saved summaries. No LaTeX compiler/class is available, so compilation and rendered table inspection were not performed. No commits or pushes.

## Proposed reviewer response
We agree that the two weight-agreement counts needed explicit definitions and selection guidance. Methods now defines canonical U weight agreement and five-seed F weight agreement on the common grid {0.51,0.60,0.70,0.80,0.90}, each against its own nominal label, and separately defines seed agreement with U. Both weight counts include the reference setting and are descriptive, not confidence probabilities. Reconstructing the canonical sensitivity from U revealed that Sonar retains Hard at .60 and .70, so its updated canonical count is 2/5 rather than historical H's 1/5. Under F it retains Intermediate at four weights, giving 4/5. We updated Table 3 and the mixed-weight results, preserved verified F counts, and clarified their headings/captions. Readers should use U membership and its weight/seed diagnostics for default dataset selection, using F for complementary sensitivity analysis without automatic relabeling or exclusion. Stability-related provenance information is prepared for Block 5; the complete manuscript-wide provenance table has not yet been added. The historical seed-trajectory figure remains explicitly historical and requires its missing original asset for independent visual verification.
'''
(R/'experiments/BLOCK_4_STABILITY_AND_DATASET_SELECTION_REPORT.md').write_text(report,encoding='utf-8');(O/'final_validation.json').write_text(json.dumps(dict(reference_included=True,counts_verified=True,canonical_counts_updated=True,F_counts_preserved=True,sonar_U=2,sonar_F=4,latex_braces_balanced=True,compiled=False,training_runs=0),indent=2));print('Report, inventory and table validations completed.')
