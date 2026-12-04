from pathlib import Path
import pandas as pd,numpy as np,json,re,hashlib
R=Path.cwd(); O=R/'experiments/analysis/block3-optimal-tree-statistics'; d=pd.read_csv(O/'dataset_gains.csv'); s=pd.read_csv(O/'descriptive_statistics.csv'); p=pd.read_csv(O/'permutation_tests.csv'); l=pd.read_csv(O/'leave_one_out.csv'); audit=json.loads((O/'validation.json').read_text()); claims=json.loads((O/'claim_changes.json').read_text())
# Recheck counts from exported distributions, observed membership, zero-centered reference.
for row in p.itertuples():
 dist=pd.read_csv(O/f'permutations_{row.solver}.csv',float_precision='round_trip'); assert len(dist)==12376
 assert int((dist.statistic>=row.statistic-1e-12).sum())==row.one_sided_count
 assert int((dist.statistic.abs()>=abs(row.statistic)-1e-12).sum())==row.two_sided_count
 assert abs(dist.statistic.mean())<1e-14
 np.testing.assert_allclose([row.p_one_sided,row.p_two_sided],[row.one_sided_count/12376,row.two_sided_count/12376],rtol=1e-14)
 expected=set(d[(d.solver==row.solver)&(d.stratum_U=='easy')].dataset); observed=dist.iloc[row.observed_assignment_index]; assert set(observed.easy_datasets.split(';'))==expected; np.testing.assert_allclose(observed.statistic,row.statistic,atol=1e-15)
labels=d[['dataset','stratum_U','stratum_F']].drop_duplicates(); assert set(labels[labels.stratum_U!=labels.stratum_F].dataset)=={'sonar','parkinsons'}
# Summary export check against prior full-precision means.
prior=pd.read_csv(R/'experiments/analysis/block8-scientific-v1/stratum_paired_deltas.csv'); prior=prior[(prior.stratification=='H')&(prior.reference=='representation_matched_depth2_CART')]
for row in s[(s.labels=='U')&(s.stratum!='non_easy')].itertuples(): np.testing.assert_allclose(row.mean,prior[(prior.model==row.solver)&(prior.stratum==row.stratum)].mean_delta.item(),atol=1e-15)
text=(R/'experiments/manuscript-v4.tex').read_text(encoding='utf-8'); before=(O/'manuscript-before.tex').read_text(encoding='utf-8'); clean=re.sub(r'(?<!\\)%[^\n]*','',text); clean=re.sub(r'\\[{}]','',clean); assert clean.count('{')==clean.count('}')
assert re.findall(r'\\label\{[^}]+\}',before)==re.findall(r'\\label\{[^}]+\}',text)
assert re.findall(r'\\(?:begin|end)\{[^}]+\}',before)==re.findall(r'\\(?:begin|end)\{[^}]+\}',text)
# Store compact U/F comparison and dataset influence ordering.
s[s.stratum!='non_easy'].to_csv(O/'U_vs_F_summary.csv',index=False,float_format='%.17g')
d.sort_values(['solver','gain'],ascending=[True,False]).to_csv(O/'ranked_dataset_effects.csv',index=False,float_format='%.17g')
config=json.loads((R/'experiments/analysis/block8-scientific-v1/configuration_summary.json').read_text()); (O/'solver_provenance.json').write_text(json.dumps(config,indent=2))
report='''# Block 3 — Optimal-tree statistical analysis and evidence-based claims

## Executive summary
The original interpretation was stronger than the evidence warranted. Full-precision, paired five-seed gains show smaller mean gains on Easy datasets, but exhaustive dataset-level tests give directional p=0.131060 for MurTree and p=0.141645 for Quant-BnB. Two-sided absolute-statistic p-values are 0.264625 and 0.282644. MurTree Intermediate/Hard mean ordering reverses under F labels. The manuscript now treats the experiments as an illustration of stratified evaluation and the observed gain pattern as an exploratory tendency, not a validated general property. No solver or CART training was rerun.

## Relevant prior-block findings
U remains the canonical numerical characterization, with the same labels as H. All new gain rows include U score/rank/label and authoritative F labels. The historical scores in the older optimal-tree exports are not silently relabeled as U scores. Block 2's verified unified cross-model section and canonical Table 3 are unchanged. Analysis runs under current Python 3.12.16; evaluation provenance records Python 3.12.14, as already distinguished in Block 2. The recorded scientific package versions match; no environment was reconstructed or modified.

## Artifacts inspected and authoritative source
Inspected both prior revision reports, manuscript methods/results/appendix, protocol/block8_scientific.py, full-run configuration, official checksummed records, saved split hashes, source hashes and fit/prediction artifact hashes; analysis/block8-scientific-v1 dataset_performance.csv, dataset_paired_deltas.csv, stratum_paired_deltas.csv, provenance.json, configuration_summary.json and runtime/status exports. The new script invokes only the existing read-only load_records/paired audit helpers. It verifies 5,100 successful full-run records, 38,250 saved fit artifacts, 253 source/split files and the separate 1,275 unrestricted-CART records required by the legacy reader (the latter are not used in the new gains). The earlier audit recomputed predictions; this block checks their saved hashes rather than rerunning predictions. All new gain means agree with the authoritative saved full-precision exports.

## Solver and matched-CART provenance
Both solver comparisons cover the same 17 eligible datasets, named in dataset_gains.csv, on seeds 7, 21, 42, 84 and 123 with three repetitions of five-fold stratified CV per seed. Sample/target fingerprints, split IDs, representation IDs, configuration IDs and environments are matched by dataset/seed/repeat/fold. Saved split archives and their provenance are verified. Each solver has its own depth-two unweighted Gini CART baseline: cart_depth2_murtree and cart_depth2_quant_bnb. They are not interchangeable, and unrestricted CART is not the reference for these gains.

Training-fold median/mode imputation, one-hot categorical encoding, constant-column removal and unknown-category handling are shared within each matched pair. MurTree uses binary numerical threshold indicators, capped at 16 midpoint cuts per feature; Quant-BnB retains continuous numerical predictors. Both solve training misclassification problems at depth two (at most three decision nodes); CART greedily optimizes Gini splits with depth two, min_samples_leaf=1, random_state=42 and no class weighting/pruning. MurTree has zero sparsity penalty. Quant-BnB settings are s=3, mid_method=2, mid_ratio=0.2 and greedy training-error upper bound multiplied by 1+1e-6. Evaluation metric is validation macro-F1, distinct from the optimization objective.

All fits use one thread, a 120-second external wall budget and 4-GiB committed-memory budget; MurTree also has a 120-second internal limit. Recorded environment: Python 3.12.14/scikit-learn 1.9.0, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1; C++14 via Zig 0.13.0 for MurTree, Julia 1.10.10 for Quant-BnB. solver_provenance.json preserves complete settings and source commits. All 1,275 MurTree fits are certified within the constrained binary representation; all 1,275 Quant-BnB fits are feasible but uncertified. Both CART references have 1,275 heuristic completions. No missing fits, timeouts or failures occur; the original design records such outcomes explicitly without imputed scores. Finishing within budget is not an optimality certificate.

## Dataset gain and descriptive statistics
Gain is solver mean validation macro-F1 minus its own matched CART mean. Each dataset mean equally averages five seed means, each from 15 folds. This equals the mean of 75 paired differences for this balanced grid. There are exactly 34 rows, once per dataset/solver. Datasets, not folds or seeds, are the units of stratum analysis. No labels are recomputed and no datasets are excluded.

'''
report+='| Solver | Labels | Stratum | n | Mean | Median | Sample SD |\n|---|---|---|---:|---:|---:|---:|\n'
for r in s.itertuples(): report+=f'| {r.solver} | {r.labels} | {r.stratum} | {r.n} | {r.mean:.6f} | {r.median:.6f} | {r.sd:.6f} |\n'
report+='''
Full statistics include min/max, quartiles (linear interpolation), IQR and exact positive/zero/negative counts. U group sizes are 6/6/5, Non-Easy 11. Main-table solver/CART means are preserved at four decimal places; mean gains, medians and SD now appear alongside them. Existing runtime summaries remain in the accompanying text and original artifacts. Table A5's 34 six-decimal gains all match within rounding tolerance and are unchanged; only its U-label/provenance wording changed. Full precision is saved in dataset_gains.csv.

## Exact permutation procedure and results
For each solver independently, fix 17 gains, enumerate every six-dataset pseudo-Easy group and use the eleven remaining datasets as pseudo-Non-Easy. T = mean(Non-Easy) - mean(Easy). The directional tail includes T_perm >= T_obs - 1e-12; the complementary two-sided convention includes abs(T_perm) >= abs(T_obs) - 1e-12. The observed assignment is included. No Monte Carlo +1 correction is used. Both distributions have exactly 12,376 rows, saved with pseudo-Easy identifiers. The observed assignment reproduces T and the distribution mean is numerically zero.

| Solver | Easy mean | Non-Easy mean | T | Directional count / 12376 | p one-sided | Absolute-tail count / 12376 | p two-sided |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for r in p.itertuples(): report+=f'| {r.solver} | {r.easy_mean:.9f} | {r.non_easy_mean:.9f} | {r.statistic:.9f} | {r.one_sided_count} | {r.p_one_sided:.9f} | {r.two_sided_count} | {r.p_two_sided:.9f} |\n'
report+='''
These results agree with the reviewer's approximate 13–14% directional frequencies; full-precision values were used rather than rounded Table A5 values. Individual exact tests are reported without multiplicity adjustment and are exploratory. No alternative tests were searched to obtain significance.

## F sensitivity
Only Parkinsons (Intermediate to Hard) and Sonar (Hard to Intermediate) switch strata. MurTree U means Intermediate=0.021977, Hard=0.022870 reverse under F to Intermediate=0.027024, Hard=0.016812. Quant-BnB retains Intermediate above Hard (U: 0.018537 vs 0.016968; F: 0.020069 vs 0.015130). The same gains are used throughout. Easy and pooled Non-Easy membership do not change, so exact tests and pooled contrasts are identical algebraically; this is not independent robustness evidence. U_vs_F_summary.csv includes all sizes, means, medians and SDs. Smaller Easy gains, Intermediate/Hard ordering and a monotonic difficulty/gain relationship are distinct claims: only the first is a descriptive tendency; the second is label-sensitive, and the third is not established.

## Dataset contributions and leave-one-out sensitivity
'''
for solver,a in d.groupby('solver'):
 top=a.nlargest(4,'gain'); bottom=a.nsmallest(3,'gain'); z=l[l.solver==solver]
 report+=f'\n{solver}: largest gains '+', '.join(f'{r.dataset} {r.gain:+.6f}' for r in top.itertuples())+'; smallest '+', '.join(f'{r.dataset} {r.gain:+.6f}' for r in bottom.itertuples())+f'. Full-pool contrast {z.full_statistic.iloc[0]:.6f}; leave-one-out range {z.leave_one_out_statistic.min():.6f}–{z.leave_one_out_statistic.max():.6f}. Largest absolute influence: '+z.loc[z.change.abs().idxmax(),'removed_dataset']+'.\n'
report+='''
Anneal and Sonar are the largest gains for both solvers. Cylinder Bands is third for MurTree; Parkinsons is third for Quant-BnB. Other positive datasets also contribute, so the pattern is not attributed exclusively to the four reviewer-named datasets. Individual effects span -0.028247 to +0.072933, exceeding pooled mean contrasts of about 0.012–0.015. contributions.csv exports each gain's signed contribution to T; leave_one_out.csv records every deletion's contrast and change. All leave-one-out contrasts remain positive, but this descriptive sign persistence is not a significance result. No iterative exclusion or relabeling was performed.

## Inferential limitations and revised interpretation
The analysis is exploratory and requested after observing the data. Strata are small; this pool is not a random sample of all classification problems. Labels derive from predictive behavior, and gain and characterization inputs share related performance information. Dataset exchangeability under arbitrary assignment may not hold strictly. These p-values measure extremeness under that reference within this pool, not a universal or causal relationship. Non-significance proves neither equivalence nor absence of an effect. Feasible uncertified Quant-BnB outputs must not all be described as proven optimal trees.

The defensible interpretation is: solver gains tended to be smaller on Easy datasets, within this pool's dataset-level variability. Stratified evaluation is a useful illustration of the characterization, regardless of whether an optimization-benefit relationship is established.

## Manuscript changes and principal claims
Abstract, Section 2's third distinguishing feature, optimal-tree methods/results, main table, Table A5 caption/header, discussion and conclusion were revised. All added wording and numerical table cells use revised macros; no alignment tokens are wrapped across table cells. Labels and citations are preserved. Block 2's full cross-model section and canonical Table 3 remain byte-for-byte unchanged. The general runtime paragraph remains supported by unchanged original results. No new figure was necessary.

'''
for x in claims[:4]: report+='**Before:** '+x['before']+'\n\n**After:** '+x['after']+'\n\n'
report+='''
## Files and reproduction
Created experiments/protocol/block3_optimal_tree_statistics.py, this report, and experiments/analysis/block3-optimal-tree-statistics with dataset_gains.csv, descriptive_statistics.csv, permutation_tests.csv, permutations_murtree.csv, permutations_quant_bnb.csv, label_comparison.csv, U_vs_F_summary.csv, ranked_dataset_effects.csv, contributions.csv, leave_one_out.csv, solver_provenance.json, validation.json, final_validation.json, claim_changes.json, manuscript-before.tex and one-time edit/report helpers. Modified only experiments/manuscript-v4.tex among pre-existing files. Historical artifacts remain intact.

Run `.venv/Scripts/python.exe -m experiments.protocol.block3_optimal_tree_statistics` from the repository root. It reads and validates local stored records/artifacts and computes summaries without training. Original records and external source archives are needed for its full integrity audit; a fresh public checkout may lack them, as noted in Block 1.

## Validation and outstanding issues
Passed: original source/split and 38,250 artifact hash checks; complete 5,100-record grid; solver-specific paired representations; all 34 gains versus full-precision exports; all Table A5 values; U and F alignment; exact assignment counts, observed assignment, tail proportions and zero-centered reference; unchanged gains under F; preserved cross-model section and canonical table; LaTeX brace, label and environment structure checks. Analysis executed under Python 3.12.16 with recorded packages; original evaluation provenance remains Python 3.12.14. No training was performed. No LaTeX compiler or MDPI class is available, so compilation and rendered table inspection were not performed. The compact table has eight columns and should be checked in the complete manuscript build. No unresolved statistical input gap was found. Public-artifact completeness and final compilation remain dependencies. No commits or pushes.

## Proposed reviewer response
We agree that our original interpretation was stronger than the evidence warranted. We reconstructed the gains from full-precision saved results, retaining each solver's own representation-matched CART baseline and treating datasets as the units of analysis. The revised table includes sample size, mean, median and sample SD of gains. Exhaustive enumeration of all 12,376 assignments gives Non-Easy-minus-Easy contrasts of 0.014641 for MurTree and 0.012094 for Quant-BnB, with directional p-values 1622/12376=0.131060 and 1753/12376=0.141645, respectively; complementary absolute-statistic two-sided p-values are 0.264625 and 0.282644. These agree with your approximate frequencies. F exchanges only Parkinsons and Sonar and reverses MurTree's Intermediate/Hard mean ordering; the pooled Easy-versus-rest test is unchanged by construction. We added label and leave-one-dataset-out sensitivity analyses and revised the abstract, distinguishing feature, results, discussion and conclusion to describe an illustration and a tendency within dataset-level variability, not a validated general relationship. Table A5's correct numerical gains were retained. No solver or baseline training was rerun.
'''
(R/'experiments/BLOCK_3_OPTIMAL_TREE_STATISTICAL_ANALYSIS_REPORT.md').write_text(report,encoding='utf-8')
(O/'final_validation.json').write_text(json.dumps(dict(assignments_per_solver=12376,observed_assignment_verified=True,tail_counts_verified=True,zero_centered=True,A5_values_unchanged=True,prior_means_match=True,only_F_changes=['parkinsons','sonar'],cross_model_section_preserved=True,canonical_table_preserved=True,latex_structure_checked=True,latex_compiled=False,training_runs=0),indent=2))
print('Final statistical and manuscript checks passed; report written.')
