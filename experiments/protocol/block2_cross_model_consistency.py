"""Validate saved seed-42 evaluations and reproduce cross-model analysis; no fitting."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .runner import Runner, plan
from .block3_analysis import rank_components
R=Path(__file__).resolve().parents[2]; O=R/'experiments/analysis/block2-cross-model-consistency'; O.mkdir(exist_ok=True)
FAMILIES={'Decision Tree':['decision_tree_default','decision_tree_balanced'],'Logistic Regression':['logistic_regression','logistic_regression_balanced'],'SVM-RBF':['svm_rbf'],'RIPPER':['ripper']}
def main():
 # Analysis-only provenance validation uses the archived evaluation environment.
 # Current Python patch differs; never use this context for evaluation/fitting.
 from unittest.mock import patch
 from .infrastructure import environment
 archived=json.loads((R/'experiments/configs/environment_ripper_ready.json').read_text())
 current=environment()
 assert current['packages']==archived['packages']
 (O/'analysis_environment.json').write_text(json.dumps({'current':current,'evaluation':archived},indent=2))
 with patch('experiments.protocol.runner.environment',return_value=archived):
  runner=Runner('block2b-five-seed',official=True)
 runner.store.check_manifest()
 models=sum(FAMILIES.values(),[]); records=[]; arrays={}; checks=[]; hashes={}
 for key in plan(models=models):
  if key[2]!=42: continue
  obj,pair,meta,expected=runner.context(key)
  attempts=runner.store.attempts(key); assert attempts
  for record in attempts: runner.validate_attempt(record,expected,meta)
  record=attempts[-1]; assert record['execution_status']=='success'
  d,m,s,r,f=key; group=(d,s,r,f)
  if group in arrays:
   for x,y in zip(pair,arrays[group]): np.testing.assert_array_equal(x,y)
  else: arrays[group]=pair
  checks.append(dict(dataset=d,model=m,seed=s,repeat=r,fold=f,split_id=record['split_id'],train_sha256=hashlib.sha256(pair[0].tobytes()).hexdigest(),test_sha256=hashlib.sha256(pair[1].tobytes()).hexdigest(),dataset_fingerprint=record['dataset_fingerprint']))
  records.append({k:record[k] for k in ('dataset','model','seed','repeat','fold','macro_f1','split_id','dataset_fingerprint','environment_id','configuration_id','evaluation_id')})
  for p in runner.store.folder(key).glob('attempt_*.json'): hashes[str(p.relative_to(runner.store.root))]=hashlib.sha256(p.read_bytes()).hexdigest()
 assert len(records)==1530 and len(arrays)==255
 raw=pd.DataFrame(records); raw.to_csv(O/'fold_results.csv',index=False,float_format='%.17g'); pd.DataFrame(checks).to_csv(O/'fold_alignment.csv',index=False)
 stats=raw.groupby(['dataset','model']).macro_f1.agg(['mean','std','count']).reset_index(); assert stats['count'].eq(15).all()
 u=pd.read_csv(R/'experiments/analysis/block3-five-seed-v1/unified_seed42.csv').set_index('dataset'); rows=[]; cor=[]
 for family,models in FAMILIES.items():
  a=stats[stats.model.isin(models)].groupby('dataset')[['mean','std']].mean().reset_index().rename(columns={'mean':'mean_macro_f1','std':'variability'})
  a=rank_components(a,family).set_index('dataset'); assert set(a.index)==set(u.index)
  a['canonical_rank']=u['rank']; a['canonical_stratum']=u.stratum; a['canonical_score']=u.difficulty_score; a['model_family']=family
  rho,p=spearmanr(a.canonical_rank,a['rank']); cor.append(dict(model_family=family,spearman_rho=rho,p_value=p,n_datasets=17,variables='U ordinal difficulty rank vs family ordinal difficulty rank',test='scipy.stats.spearmanr two-sided asymptotic; unadjusted'))
  rows.append(a.reset_index())
 data=pd.concat(rows,ignore_index=True); data.to_csv(O/'dataset_results.csv',index=False,float_format='%.17g'); corr=pd.DataFrame(cor); corr.to_csv(O/'correlations.csv',index=False,float_format='%.17g')
 base=stats[stats.model.isin(sum(list(FAMILIES.values())[:2],[]))].groupby('dataset')[['mean','std']].mean()
 np.testing.assert_allclose(base['mean'],u.loc[base.index].mean_macro_f1,atol=1e-14); np.testing.assert_allclose(base['std'],u.loc[base.index].variability,atol=1e-14)
 groups=data.groupby(['model_family','canonical_stratum']).mean_macro_f1.agg(n_datasets='count',mean_macro_f1='mean',sd='std',median='median',minimum='min',maximum='max',q1=lambda x:x.quantile(.25),q3=lambda x:x.quantile(.75)).reset_index(); groups.to_csv(O/'group_summary.csv',index=False,float_format='%.17g')
 historical=R/'results/dataset_statistics/cross_model_validation'
 old=pd.read_csv(historical/'rank_correlations.csv'); cmp=corr.merge(old[['model_family','spearman_rho','p_value']],on='model_family',suffixes=('_unified','_historical')); cmp['absolute_rho_difference']=(cmp.spearman_rho_unified-cmp.spearman_rho_historical).abs(); cmp.to_csv(O/'historical_correlation_comparison.csv',index=False)
 old=pd.read_csv(historical/'difficulty_group_summary.csv').rename(columns={'original_difficulty_label':'canonical_stratum'})
 cmp=groups.merge(old,on=['model_family','canonical_stratum'],suffixes=('_unified','_historical')); cmp['absolute_difference']=(cmp.mean_macro_f1_unified-cmp.mean_macro_f1_historical).abs(); cmp['affected']='Section 6.3; cross_model_groups and cross_model_heatmap'; cmp.to_csv(O/'historical_group_comparison.csv',index=False)
 pd.DataFrame([dict(model_family=f,models=';'.join(ms),datasets=17,partition_seed=42,estimator_seed=42,repetitions=3,folds=5,source=str(runner.store.root),generator='protocol/runner.py',status='Unified evaluations reused for analysis; no new training',environment_id=runner.env['environment_id'],preprocessing='train-fold median/mode; dense one-hot; numeric standardization for LR/SVM' if f!='RIPPER' else 'train-fold median/mode preserving types; internal 10-bin discretization; multiclass OvR') for f,ms in FAMILIES.items()]).to_csv(O/'provenance.csv',index=False)
 (O/'validation.json').write_text(json.dumps(dict(records=1530,partitions=255,configurations=6,datasets=17,actual_arrays_equal=True,canonical_components_match=True,models_fitted=0,environment=runner.env,input_hashes=hashes),indent=2))
 # Reuse original plotting source with new frames; preserve palette and structure.
 code=(O/'historical_plot_source.py.txt').read_text(encoding='utf-8')
 code=code.replace('plt.show()','pass').replace('Original difficulty','Canonical U difficulty').replace('rho={corr.spearman_rho:.2f}','rho={corr.spearman_rho:.3f}')
 (O/'plot_unified.py').write_text(code,encoding='utf-8')
 import matplotlib; matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 family=data.rename(columns={'mean_macro_f1':'f1_macro_mean','canonical_rank':'original_difficulty_rank','rank':'family_difficulty_rank','canonical_stratum':'original_difficulty_label'})
 profile=u.reset_index().rename(columns={'rank':'predictive_difficulty_rank','stratum':'predictive_difficulty_label'}).assign(ranking_eligible=True)
 exec(compile(code,'plot_unified.py','exec'),dict(pd=pd,np=np,plt=plt,CROSS_FAMILIES=FAMILIES,CROSS_DIR=O,CROSS_LABELS=['easy','intermediate','hard'],cross_profile=profile,cross_eligible=list(u.index),cross_rank_correlations_df=corr,cross_family_df=family,complete_cross=family))
 print(corr.to_string(index=False)); print(groups[['model_family','canonical_stratum','mean_macro_f1']].to_string(index=False))
if __name__=='__main__': main()

