from pathlib import Path
import pandas as pd, re
R=Path.cwd(); p=R/'experiments/manuscript-v4.tex'; t=p.read_text(encoding='utf-8'); old=t
O=R/'experiments/analysis/block1-canonical-provenance'
(O/'manuscript-before.tex').write_text(t,encoding='utf-8')
u=pd.read_csv(R/'experiments/analysis/block3-five-seed-v1/unified_seed42.csv').sort_values('rank')
rev=lambda s:r'\revised{'+s+'}'
start=t.index('The canonical characterization presented'); end=t.index('\n\n',start)
t=t[:start]+rev('We adopt the unified seed-42 characterization (U) as the canonical numerical reference for Table~\\ref{table:difficulty_ranking} and dataset selection. The historical characterization (H) is retained for provenance; the five-seed aggregate (F) provides a complementary robustness analysis. H was recorded under Python 3.11.5, NumPy 1.23.5, pandas 2.3.3, SciPy 1.15.3, and scikit-learn 1.3.0. The earlier manuscript attribution of H to scikit-learn 1.9.0, NumPy 2.5.3, and pandas 3.0.5 was incorrect: these versions describe the subsequent unified evaluation. Both seed-42 characterizations use three repetitions of stratified five-fold cross-validation and serial execution.')+t[end:]
start=t.index('To ensure comparability across'); end=t.index('\n\n',start)
t=t[:start]+rev('Direct comparison of saved training and validation indices confirms that all 255 seed-42 partitions match between H and U. Both characterizations contain the same 17 eligible datasets and have identical ranks and stratum assignments. Error and variability are independently min--max normalized over this pool using each execution\'s own extrema. The maximum absolute H--U differences in mean macro-F1, within-model CV variability, and predictive difficulty are 0.002382 (Haberman), 0.002528 (Heart Disease), and 0.009931 (Heart Disease), respectively; the corresponding mean absolute differences are 0.000591, 0.000442, and 0.001924. Thus, adopting U changes the numerical reference without changing dataset selection.')+t[end:]
t=t.replace('The four canonical baseline configurations were also reevaluated under this protocol, providing an additional consistency check without replacing the historical characterization.',rev('The seed-42 results for the four canonical baseline configurations define U; their five-seed aggregation defines F.'))
needle='The resulting five-seed evaluations support the supplementary robustness and sensitivity analyses presented in this study.'
t=t.replace(needle,needle+'\n\n'+rev('The repository provides the unified runner, saved partitions, analysis code, and pinned requirements for U and F. Re-execution requires the original dataset files; reconstruction from saved evaluations additionally requires the official result store. Some historical inputs and raw results are local artifacts rather than tracked repository files, so a fresh public checkout alone does not establish complete numerical reproducibility. Historical metadata records the principal H versions, but a complete historical dependency lock has not been recovered.'))
a=t.index('\\caption{Historical canonical ranking'); b=t.index('\n\\label',a)
t=t[:a]+r'\caption{'+rev(r'Canonical unified seed-42 ranking (U). Mean macro-F1, normalized error, normalized variability, and difficulty are computed from U. Final labels equal H. The DT-only and weight-agreement columns retain the historical H analysis; the seed counts compare unified per-seed labels with the common H/U labels. These auxiliary historical quantities are not relabeled as unified estimates.')+'}'+t[b:]
a=t.index('Banknote Authentication &',t.index('\\label{table:difficulty_ranking}')); b=t.index('\\bottomrule',a)
lines=t[a:b].splitlines(); rows=iter(u.itertuples())
for i,line in enumerate(lines):
 if '&' in line:
  row=next(rows); parts=line.split('&')
  for j,key in enumerate(('mean_macro_f1','normalized_error','normalized_variability','difficulty_score'),1): parts[j]=' '+rev(f'{getattr(row,key):.4f}')+' '
  lines[i]='&'.join(parts)
t=t[:a]+'\n'.join(lines)+'\n'+t[b:]
# Refresh numerical narrative only in the ranking subsection.
a=t.index('The ranking reveals'); b=t.index('Overall, the ranking',a); sub=t[a:b]
h=pd.read_csv(R/'results/new_characterization_experiments/tables/dataset_experimental_profile.csv').set_index('dataset')
for row in u.itertuples():
 for hk,uk in [('baseline_macro_f1_mean','mean_macro_f1'),('cv_variability_score','normalized_variability'),('predictive_difficulty_score','difficulty_score')]:
  before=f'{h.loc[row.dataset,hk]:.4f}'; after=f'{getattr(row,uk):.4f}'
  if before!=after: sub=sub.replace(before,rev(after))
means=u.groupby('stratum').mean_macro_f1.mean()
for before,key in [('0.9218','easy'),('0.7798','intermediate'),('0.5132','hard')]: sub=sub.replace(before,rev(f'{means[key]:.4f}'))
t=t[:a]+sub+t[b:]
t=t.replace('The five-seed and unified-environment analyses are supplementary and do not replace the historical canonical characterization in Table~\\ref{table:difficulty_ranking}.',rev('U supplies the canonical numerical characterization in Table~\\ref{table:difficulty_ranking}; F remains supplementary. Historical analyses retain their H provenance, with unchanged H/U ranks and labels.'))
t=t.replace('In the recovered RIPPER implementation,',rev(r'The RIPPER adapter was extracted from the supplied historical notebook \texttt{Methodology\_Only\_Tree.ipynb}; archived source cells and an AST comparison document preservation of the original definitions. Here, recovery refers to source extraction, not restoration of the historical software environment. In this implementation,'))
# Explicit scope for retained H-dependent analyses.
needle='\\label{sec:ResultsAndDiscussion}'
t=t.replace(needle,needle+'\n\n'+rev(r'Table~\ref{table:difficulty_ranking} and its numerical discussion use U. Previously computed metadata associations, weight sensitivity and ablation, historical per-seed comparisons, baseline sensitivity, and default-tree measurements retain their H inputs. Their numerical values are not asserted to be recalculated from U. Analyses grouped solely by H labels also use the U partition because these labels are identical. Recomputing score-dependent historical analyses is a separate dependency; the cross-model and optimal-tree revisions are outside this block.'))
assert re.findall(r'\\label\{([^}]+)\}',old)==re.findall(r'\\label\{([^}]+)\}',t)
p.write_text(t,encoding='utf-8')
print('Updated Table 3, provenance, ranking narrative, limitations and RIPPER terminology.')
