from pathlib import Path
import json,hashlib,re,platform
import pandas as pd,numpy as np
O=Path('experiments/analysis/blocks3-4-corrective-audit');P=Path('experiments/analysis/block3-five-seed-v1');B=Path('experiments/analysis/block3-optimal-tree-statistics')
read=lambda p:pd.read_csv(p,float_precision='round_trip')
# Verify complete exported exhaustive distributions and summaries with the same observed enumeration.
from itertools import combinations
D=read(B/'dataset_gains.csv')
for solver,a in D.groupby('solver'):
 a=a.sort_values('dataset');y=a.gain.to_numpy();v=[]
 for ids in combinations(range(17),6):
  mask=np.zeros(17,dtype=bool);mask[list(ids)]=True;v.append(y[~mask].mean()-y[mask].mean())
 np.testing.assert_allclose(v,read(B/f'permutations_{solver}.csv').statistic,rtol=1e-13,atol=1e-15)
new=read(O/'optimal_descriptive.csv').set_index(['solver','labels','stratum']).sort_index();old=read(B/'U_vs_F_summary.csv').set_index(['solver','labels','stratum']).sort_index();np.testing.assert_allclose(new.loc[old.index,old.columns.intersection(new.columns)],old[new.columns.intersection(old.columns)],atol=1e-14)
# Extend the protected asset manifest with verified cross-model files.
manifest=json.loads((O/'figure_manifest.json').read_text());t=Path('experiments/manuscript-v4.tex').read_text(encoding='utf-8');refs=re.findall(r'\\includegraphics[^\n]*?\{(analysis/block2-cross-model-consistency/[^}]+)\}',t)
manifest['protected_cross_model']=[dict(path='experiments/'+p,sha256=hashlib.sha256((Path('experiments')/p).read_bytes()).hexdigest()) for p in refs];assert len(refs)==3
manifest['source_rankings']=dict(path=str(P/'per_seed_rankings.csv'),sha256=hashlib.sha256((P/'per_seed_rankings.csv').read_bytes()).hexdigest());manifest['plot_script']=str(O/'reproduce.py');manifest['visual_check']='PNG inspected; labels legible, discrete seeds, U color assignment, 6/6/5 boundaries; no full manuscript render.';(O/'figure_manifest.json').write_text(json.dumps(manifest,indent=2))
items=[('tab:additional_tree_strata','Five-seed solver/CART performance and gain dispersion','block8-optimal-trees-v1/official-depth2-v1','7,21,42,84,123','U labels','optimal_descriptive.csv',''),('tab:optimal_dataset_deltas','34 dataset-level solver gains','block8-optimal-trees-v1/official-depth2-v1','7,21,42,84,123','U labels','../block3-optimal-tree-statistics/dataset_gains.csv',''),('table:difficulty_ranking','Canonical profile and U weight/seed counts','block3-five-seed-v1 saved unified baseline summaries','42; seeds 7,21,42,84,123 for seed agreement','U; DT-only column remains H','dataset_stability_validation.csv',''),('tab:seed_weight_label_stability','U-referenced seed counts and F weight counts','block3-five-seed-v1 saved unified baseline summaries','7,21,42,84,123','U for seeds; F for weights','dataset_stability_validation.csv',''),('tab:weight_sensitivity','Mixed-weight sensitivity','block3-five-seed-v1/unified_seed42.csv','42','U','mixed_weight_validation.csv',''),('tab:score_ablation','Single-component endpoints','block3-five-seed-v1/unified_seed42.csv','42','U','endpoint_rankings.csv; endpoint_comparison.csv',''),('fig:cv_seed_rank_stability','Unified seed-rank trajectories','block3-five-seed-v1/per_seed_rankings.csv','7,21,42,84,123','U colors and seed reference','../block3-five-seed-v1/per_seed_rankings.csv','unified_seed_rank_trajectories.pdf')]
rows=[]
for label,desc,source,seeds,ref,support,fig in items:rows.append(dict(latex_label=label,artifact=desc,evaluation_source='experiments/'+source,evaluation_seeds=seeds,reference=ref,evaluation_environment='Unified Python 3.12.14, sklearn 1.9.0; solver rows additionally C++14/Zig 0.13.0 and Julia 1.10.10',analysis_environment='Python '+platform.python_version()+'; see final_validation.json and original solver_provenance.json',source_script=str(O/'reproduce.py')+'; original protocol/block3_optimal_tree_statistics.py or block4_stability_selection.py',full_precision_table=str(O/support),figure_file=str(O/fig) if fig else '',dependencies='Saved compact gains or U/F/per-seed baseline summaries; NumPy/pandas/SciPy; Matplotlib for figure; raw experimental reproduction additionally requires data, splits, configurations, runtimes and source snapshots',status='Unified affected results; historical DT-only column preserved' if label=='table:difficulty_ranking' else 'Unified'))
pd.DataFrame(rows).to_csv(O/'block5_provenance_handoff.csv',index=False)
# Certification review inventory, including retained accurate descriptions.
pd.DataFrame([dict(location=l,finding=f,action='Retained; supported by solver_status.csv and configuration/provenance exports') for l,f in [('Methods depth-two solvers','MurTree certification restricted to its supplied representation and constraints; Quant-BnB feasible uncertified; separate CART preprocessing'),('Results 5.3.2','1275 certified MurTree; 1275 feasible uncertified Quant-BnB; 2550 heuristic CART; no failures or timeouts'),('Table 11 caption','Explicit restricted certification and dataset-level dispersion'),('Abstract; Section 2; Section 7; Conclusion','Stratified-evaluation illustration, no universal/monotonic optimization-benefit claim'),('Limitations and Results','Training-error optimality does not guarantee validation macro-F1 improvement; uncertified does not imply suboptimal')]]).to_csv(O/'certification_terminology_audit.csv',index=False)
(O/'REPRODUCTION.txt').write_text('''Numerical reconstruction (from repository root):
  .venv/Scripts/python.exe experiments/analysis/blocks3-4-corrective-audit/reproduce.py --optimal-only
Input: experiments/analysis/block3-optimal-tree-statistics/dataset_gains.csv (reused, not duplicated).
One row per dataset/solver, 34 rows. Fields include solver_macro_f1, cart_macro_f1,
gain, stratum_U, stratum_F, matched_cart and canonical identifiers.
Outputs: optimal_descriptive.csv (U/F, equal-dataset means, median, sample SD, extrema),
permutation_validation.csv (all 12376 assignments, directional and absolute tails with
1e-12 tolerance), leave_one_out.csv (dataset removal and contrast).
Table A5 is the input gain column rounded for display; gains can also be reconstructed
as solver_macro_f1 minus cart_macro_f1 within floating point tolerance.
No solver, raw prediction artifact or complete official store is needed for this mode.
Dependencies: Python, NumPy, pandas, SciPy, Matplotlib (imported by shared script).

Full saved-summary numerical reconstruction:
  .venv/Scripts/python.exe experiments/analysis/blocks3-4-corrective-audit/reproduce.py
Additional inputs: block3-five-seed-v1/{unified_seed42,five_seed_primary,per_seed_rankings}.csv,
historical dataset_experimental_profile.csv, block4-stability-selection/weight_assignments.csv,
and the previous permutation_tests.csv for validation. Outputs include endpoints, mixed-weight
metrics/counts, seed metrics/counts and PDF/PNG figure. No training is performed.

Audit validation:
  .venv/Scripts/python.exe experiments/analysis/blocks3-4-corrective-audit/validate.py
This additional audit requires existing source-record JSON files only for hash verification,
plus saved original numerical exports and manuscript-before.tex. It is intentionally separate
from compact numerical reconstruction. It does not repeat the fit/prediction integrity audit.
Full experimental reproduction additionally requires original datasets, saved splits, exact
configuration/source snapshots and solver/compiler/interpreter dependencies. Publication and
repository packaging remain Block 6 work. No public availability is asserted.
''',encoding='utf-8')
print('Created provenance, certification and reproduction handoffs; complete distributions match.')

