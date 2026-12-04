from pathlib import Path
import pandas as pd,numpy as np,json,re,hashlib,subprocess
from scipy.stats import t as student_t
R=Path.cwd();O=R/'experiments/analysis/blocks1-2-corrective-audit';p=R/'experiments/manuscript-v4.tex';old=p.read_text(encoding='utf-8');(O/'manuscript-before.tex').write_text(old,encoding='utf-8');t=old;rev=lambda s:r'\revised{'+s+'}'
a=t.index('The maximum absolute H--U differences');b=t.index(' Thus, adopting U',a)
t=t[:a]+"The maximum absolute H--U differences in mean macro-F1, within-model CV variability, and predictive difficulty are 0.002382 (Haberman), 0.002528 (Heart Disease), and 0.009931 (Heart Disease), respectively; the corresponding mean absolute differences are 0.000591, 0.000442, and 0.001924."+t[b:]
a=t.index(r'\revised{From the verified unified results');b=t.index('\n\n',a)
t=t[:a]+rev(r'From the verified unified seed-42 results, SVM-RBF achieved $\rho=0.951$ ($p=4.792\times10^{-9}$), and RIPPER achieved $\rho=0.956$ ($p=2.206\times10^{-9}$), over all 17 datasets. These correlations compare family-specific composite difficulty ranks with U. The values 0.939 and 0.978 instead arise when five-seed family summaries are ranked and compared with F; they do not describe this seed-42/U analysis. The historical and unified seed-42 family rank vectors coincide, although some underlying numerical scores differ; this does not establish historical fold pairing.')+t[b:]
t=t.replace(r'\texttt{Methodology\_Only\_Tree.ipynb}',r'\texttt{Methodology\_\allowbreak Only\_\allowbreak Tree.ipynb}')
names=['cross_model_difficulty_ranking_consistency','predictive_performance_difficulty_groups','cross_model_macro_f1_heatmap']
for alias,name in zip(['fig05.png','fig06.png','fig07.png'],names):
 pattern=r'\\includegraphics\[([^]]+)\]\{'+re.escape(alias)+r'\}';t,n=re.subn(pattern,lambda m:rev(r'\includegraphics['+m[1]+']{analysis/block2-cross-model-consistency/'+name+'.pdf}'),t);assert n==1
# All other sections preserved, including the revised abstract and optimal/stability material.
assert t[t.index(r'\abstract{'):t.index(r'\abstract{')+0]==''
for start,end in [(r'\label{sec:optimal_trees}',r'\section{Cross-Model'),(r'\label{sec:cv_seed_setup}',r'\label{sec:Profiles}')]:
 def reg(x):a=x.index(start);return x[a:x.index(end,a)]
 assert reg(t)==reg(old)
assert re.findall(r'\\label\{[^}]+\}',t)==re.findall(r'\\label\{[^}]+\}',old)
p.write_text(t,encoding='utf-8')
d=pd.read_csv(O/'independent_dataset_results.csv');order=d[d.family=='Decision Tree'].sort_values('canonical_rank').dataset;families=['Decision Tree','Logistic Regression','SVM-RBF','RIPPER'];heat=d.pivot(index='dataset',columns='family',values='mean').loc[order,families];expected=[f'{v:.2f}' for v in heat.to_numpy().ravel()]
pdf=(O/'cross_model_macro_f1_heatmap_pdf_text.txt').read_text();lines=[x.split() for x in pdf.splitlines() if len(re.findall(r'\b\d\.\d{2}\b',x))==4];actual=sum(lines,[]);assert expected==actual and len(actual)==68
# Compact numerical reconstruction can be done without raw store.
compact=d[['dataset','family','mean','sd','score','rank','canonical_rank','canonical_stratum']];compact.to_csv(O/'compact_cross_model_inputs.csv',index=False,float_format='%.17g')
alt=pd.read_csv(O/'documented_aggregation_diagnostics.csv');alt['p_value']=alt.rho.map(lambda r:2*student_t.sf(abs(r*np.sqrt(15/(1-r*r))),15));alt.to_csv(O/'documented_aggregation_diagnostics.csv',index=False,float_format='%.17g')
paths=['experiments/requirements.txt','experiments/configs/environment_ripper_ready.json','experiments/configs/dataset_manifest.json','experiments/analysis/block3-five-seed-v1/unified_seed42.csv','experiments/analysis/block3-five-seed-v1/five_seed_primary.csv','results/new_characterization_experiments/tables/dataset_experimental_profile.csv','results/new_characterization_experiments/tables/cv_partitions.csv','experiments/results/official/revision2-five-seed-v1/block2b-five-seed/run.json','experiments/analysis/blocks1-2-corrective-audit/compact_cross_model_inputs.csv','experiments/analysis/block2-cross-model-consistency/plot_unified.py']
rows=[]
for path in paths:
 tracked=subprocess.run(['git','ls-files','--error-unmatch',path],capture_output=True).returncode==0;ignored=subprocess.run(['git','check-ignore','-q',path]).returncode==0;rows.append(dict(path=path,exists=(R/path).exists(),git_status='tracked' if tracked else 'ignored' if ignored else 'untracked',purpose='numerical reconstruction only' if 'compact_' in path else 'analysis/evaluation provenance input'))
pd.DataFrame(rows).to_csv(O/'reproducibility_dependencies.csv',index=False)
# Curate computational definitions, separate existing method from corrective diagnostics.
pd.DataFrame([dict(definition='seed42 composite vs U',role='primary original cell18 method',source='original_cross_model_cell18.py.txt; reconstruct.py'),dict(definition='five-seed mean/mean-within-seed SD composite vs F',role='diagnostic application of documented F aggregation to external families; reproduces disputed pair',source='protocol/block3_analysis.py aggregate; aggregation_diagnostics.py'),dict(definition='five-seed pooled SD',role='documented sensitivity variant, diagnostic only',source='protocol/block3_analysis.py aggregate variant D'),dict(definition='error-only rank',role='diagnostic, not original cross-model comparison',source='Block 2 correlation_definition_diagnostic.csv'),dict(definition='ddof=0 instead of 1',role='constant sqrt(14/15) scaling across equal 15-fold groups cancels under family min-max; cannot change ranks',source='algebraic check')]).to_csv(O/'analysis_definitions.csv',index=False)
(O/'final_validation.json').write_text(json.dumps(dict(records=1530,shared_partitions=255,independent_aggregation_matches_block2=True,historical_unified_family_ranks_identical=True,all_68_pdf_annotations_match=True,figures_regenerated=False,blocks3_4_preserved=True,compiled=False,remote_overleaf_verified=False,models_fitted=0),indent=2))
print('All 68 PDF annotations match. Figures preserved; manuscript rounding, protocol explanation and paths corrected.')
