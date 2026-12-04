from pathlib import Path
import pandas as pd,numpy as np,re,json
R=Path.cwd(); O=R/'experiments/analysis/block3-optimal-tree-statistics'; p=R/'experiments/manuscript-v4.tex'; old=p.read_text(encoding='utf-8'); t=old; (O/'manuscript-before.tex').write_text(old,encoding='utf-8'); rev=lambda s:r'\revised{'+s+'}'
d=pd.read_csv(O/'dataset_gains.csv'); stats=pd.read_csv(O/'descriptive_statistics.csv'); tests=pd.read_csv(O/'permutation_tests.csv'); loo=pd.read_csv(O/'leave_one_out.csv')
# Verify all existing supplementary values before modifying only labels/caption.
a=t.index(r'\label{tab:optimal_dataset_deltas}'); b=t.index(r'\end{table}',a); lines=[x for x in t[a:b].splitlines() if re.search(r'\$[+-]0\.',x)]; ordered=d[d.solver=='murtree'].sort_values('canonical_rank').dataset.tolist()
assert len(lines)==17
for line,ds in zip(lines,ordered):
 values=[float(x) for x in re.findall(r'\$([+-][0-9.]+)\$',line)]
 np.testing.assert_allclose(values,[d[(d.dataset==ds)&(d.solver==s)].gain.item() for s in ['murtree','quant_bnb']],atol=5.01e-7,rtol=0)
claims=[]
def replace(before,after):
 global t
 assert before in t,before
 t=t.replace(before,rev(after)); claims.append({'before':before,'after':after})
replace('whereas depth-two optimal trees (MurTree and Quant-BnB) improved on matched CART more in the Intermediate and Hard strata than in Easy','while depth-two solver comparisons illustrated a tendency toward smaller gains on Easy datasets, within the dataset-level variability of this pool')
replace(r'Third, it evaluates whether the strata distinguish the behavior of induction strategies (Sections~\ref{sec:baseline_sensitivity} and~\ref{sec:optimal_trees}).',r'Third, it provides a structured basis for stratified evaluation of induction strategies, illustrated by regularization analyses and comparisons of depth-two solvers with matched CART (Sections~\ref{sec:baseline_sensitivity} and~\ref{sec:optimal_trees}); differences in optimization gains are empirical observations, not an established property of the characterization.')
replace('The evaluation of depth-two MurTree and Quant-BnB provides a second application, showing that exhaustive search improved on greedy CART less in the Easy stratum than in the Intermediate and Hard strata.','The depth-two MurTree and Quant-BnB comparisons provide a second illustration of stratified evaluation. Gains tended to be smaller on Easy datasets, but the small strata, dataset-level dispersion and sensitivity of Intermediate--Hard ordering to alternative labels limit this evidence. The usefulness of organizing these comparisons does not depend on establishing a general relationship between difficulty and optimization benefit.')
replace('Depth-two MurTree and Quant-BnB improved on matched CART more in the Intermediate and Hard strata than in Easy, illustrating how the strata can be used to compare induction strategies, although this comparison does not establish improved algorithm selection.','The depth-two solver comparisons illustrate the use of difficulty strata for algorithm evaluation. Gains tended to be smaller on Easy datasets, but the exploratory evidence does not establish a robust general or monotonic relationship between difficulty and optimization benefit, nor does it establish equivalence or absence of an effect.')
replace('within the fixed historical strata H (6 Easy, 6 Intermediate, 5 Hard).','within canonical U strata, whose memberships equal H (6 Easy, 6 Intermediate, 5 Hard).')
needle='Paired performance differences use identical folds and representations.'
methods=r'For solver $s$ and dataset $d$, we define $\Delta_{d,s}$ as its five-seed mean validation macro-F1 minus that of its own representation-matched CART baseline. Datasets are the units of analysis, with equal weights. We report mean, median and sample SD of gains. In an exploratory analysis requested after observing the results, we contrast $T_s=\overline{\Delta}_{\mathrm{NonEasy},s}-\overline{\Delta}_{\mathrm{Easy},s}$. Keeping the 17 gains fixed, we enumerate all $\binom{17}{6}=12{,}376$ assignments of six datasets to pseudo-Easy and eleven to pseudo-Non-Easy. Directional and complementary two-sided p-values are the proportions with $T_{\mathrm{perm}}\geq T_s$ and $|T_{\mathrm{perm}}|\geq|T_s|$, respectively, using tolerance $10^{-12}$ and including the observed assignment without a Monte Carlo correction. Labels and difficulty scores are not recomputed. We repeat descriptive summaries with F labels and examine leave-one-dataset-out contrasts without relabeling or excluding datasets from the primary analysis.'
t=t.replace(needle,needle+'\n\n'+rev(methods))
replace('Table~\\ref{tab:additional_tree_strata} reports validation performance and process wall time using the unchanged historical strata.',r'Table~\ref{tab:additional_tree_strata} reports solver and matched CART performance and dataset-level gain dispersion under canonical U.')
a=t.index(r'\caption{Additional induction strategies'); b=t.index(r'\end{table}',a)
caption=r'Depth-two solvers versus their own representation-matched CART baselines, grouped by canonical U. Performance columns are equally weighted dataset means of five-seed validation macro-F1. Gain is solver minus matched CART. Median and sample SD describe variation across datasets, not CV folds. MurTree is certified only within its constrained search space; Quant-BnB is feasible but uncertified.'
block=r'\caption{'+rev(caption)+'}\n'+r'\label{tab:additional_tree_strata}'+'\n\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{llrrrrrr}\n\\toprule\n'
block+=' & '.join(rev(x) for x in ['Solver','Stratum','$n$','Solver F1','CART F1','Mean gain','Median gain','SD gain'])+r' \\'+'\n\\midrule\n'
for solver,name in [('murtree','MurTree'),('quant_bnb','Quant-BnB')]:
 for label in ['easy','intermediate','hard']:
  r=stats[(stats.solver==solver)&(stats.labels=='U')&(stats.stratum==label)].iloc[0]
  vals=[name,label.title(),str(int(r['n']))]+[f'{r[k]:.4f}' for k in ['solver_mean','cart_mean','mean','median','sd']]
  block+=' & '.join(rev(x) for x in vals)+r' \\'+'\n'
block+='\\bottomrule\n\\end{tabular}\n'; t=t[:a]+block+t[b:]
a=t.index('Both solvers attain lower mean'); b=t.index('\n\n',a)
result=r'The gain from the depth-two solvers tended to be smaller on Easy datasets, although the contrast was within the dataset-level variability of this pool (Table~\ref{tab:additional_tree_strata}). '
for row in tests.itertuples():
 name='MurTree' if row.solver=='murtree' else 'Quant-BnB'
 result+=f'{name} has an Easy-versus-Non-Easy contrast of {row.statistic:.5f} macro-F1, with exact directional $p={row.p_one_sided:.4f}$ ({row.one_sided_count}/12,376 assignments) and complementary two-sided $p={row.p_two_sided:.4f}$. '
result+=r'These results do not establish a general relationship and are not evidence of equivalence. Individual effects span '+f'{d.gain.min():.5f} to {d.gain.max():.5f}'+r'; Anneal and Sonar have the largest gains for both solvers, with Cylinder Bands particularly influential for MurTree and Parkinsons for Quant-BnB. Both solvers lose to CART on Iris, Credit Approval and Haberman (Table~\ref{tab:optimal_dataset_deltas}). '
t=t[:a]+rev(result)+t[b:]
fstat=stats[(stats.labels=='F')&(stats.solver=='murtree')].set_index('stratum')
sensitivity=f'Under F, only Parkinsons and Sonar exchange Intermediate and Hard membership. MurTree\'s mean gains become {fstat.loc["intermediate","mean"]:.5f} (Intermediate) and {fstat.loc["hard","mean"]:.5f} (Hard), reversing their U ordering. Easy membership and the pooled Non-Easy group are unchanged, so the contrast and permutation results are identical by construction, not independent robustness evidence. '
for solver in ['murtree','quant_bnb']:
 values=loo[loo.solver==solver].leave_one_out_statistic; sensitivity+=f'{"MurTree" if solver=="murtree" else "Quant-BnB"} leave-one-dataset-out contrasts range from {values.min():.5f} to {values.max():.5f}. '
sensitivity+='A monotonic increase in optimization benefit with difficulty is therefore not established.'
t=t.replace(rev(result),rev(result)+'\n\n'+rev(sensitivity))
limitations='This post hoc analysis is exploratory: strata contain only six, six and five datasets, and the pool was not randomly sampled from all classification problems. Difficulty labels and matched CART gains share related predictive-performance information. Exchangeability under arbitrary label assignments may not hold strictly; permutation p-values describe the evaluated pool under that reference assumption, not a causal or universal relationship.'
t=t.replace(rev(sensitivity),rev(sensitivity)+'\n\n'+rev(limitations))
replace('Historical canonical strata H are preserved; values are rounded only for display.','Canonical U strata equal the historical H assignments. Values are rounded to six decimals only for display; full-precision gains and statistical summaries are provided in the Block 3 analysis artifacts.')
replace('Dataset & Historical stratum H &',r'Dataset & Canonical stratum U &') # Fix alignment: revision must not span & tokens.
t=t.replace(rev('Dataset & Canonical stratum U &'),'Dataset & '+rev('Canonical stratum U')+' &')
# Protect the entire verified Block 2 section and canonical table.
for start,end in [(r'\section{Cross-Model',r'\section{Practical'),(r'\label{table:difficulty_ranking}',r'\end{table}')]:
 def region(s):
  a=s.index(start); return s[a:s.index(end,a)]
 assert region(t)==region(old)
assert re.findall(r'\\label\{[^}]+\}',t)==re.findall(r'\\label\{[^}]+\}',old)
p.write_text(t,encoding='utf-8'); (O/'claim_changes.json').write_text(json.dumps(claims,indent=2)); print('Manuscript updated; A5 numerical values verified and preserved.')
