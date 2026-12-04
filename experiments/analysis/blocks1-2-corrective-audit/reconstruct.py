"""Independent corrective analysis: no runner or prior scoring implementation imported."""
from pathlib import Path
import json,hashlib,itertools,subprocess,re
import numpy as np,pandas as pd
from scipy.stats import spearmanr,t as student_t
R=Path.cwd();O=R/'experiments/analysis/blocks1-2-corrective-audit';O.mkdir(exist_ok=True)
read=lambda p:pd.read_csv(R/p,float_precision='round_trip')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=R/'experiments/results/official/revision2-five-seed-v1/block2b-five-seed';prev=json.loads((R/'experiments/analysis/block2-cross-model-consistency/validation.json').read_text())
records=[]
for rel,h in prev['input_hashes'].items():
 p=base/rel;assert sha(p)==h;env=json.loads(p.read_text());r=env['payload'];assert r['execution_status']=='success' and r['seed']==42
 records.append(r)
raw=pd.DataFrame(records);assert len(raw)==1530 and not raw.duplicated(['dataset','model','seed','repeat','fold']).any();assert raw.groupby(['dataset','model']).size().eq(15).all()
manifest=json.loads((R/'experiments/configs/dataset_manifest.json').read_text());entries={e['dataset']:e for e in manifest['datasets']};folds=[]
for ds,a in raw.groupby('dataset'):
 npz=R/f'experiments/splits/saved_cv_indices/revision2-five-seed-v1/{ds}/seed_42.npz';meta=json.loads(npz.with_suffix('.json').read_text());assert a.dataset_fingerprint.eq(entries[ds]['dataset_fingerprint']).all()
 with np.load(npz) as ar:
  for (rep,fold),b in a.groupby(['repeat','fold']):
   i=(rep-1)*5+fold-1;assert len(b)==6 and b.split_id.nunique()==1 and b.split_id.iloc[0]==meta['partitions'][i]['split_id'];folds.append(dict(dataset=ds,repeat=rep,fold=fold,split_id=b.split_id.iloc[0],train_sha256=hashlib.sha256(ar[f'train_{i:02d}'].tobytes()).hexdigest(),test_sha256=hashlib.sha256(ar[f'valid_{i:02d}'].tobytes()).hexdigest()))
assert len(folds)==255
raw[['dataset','model','seed','repeat','fold','macro_f1','configuration_id','split_id','dataset_fingerprint']].to_csv(O/'verified_fold_scores.csv',index=False,float_format='%.17g');pd.DataFrame(folds).to_csv(O/'verified_partitions.csv',index=False)
u=read('experiments/analysis/block3-five-seed-v1/unified_seed42.csv').set_index('dataset');f=read('experiments/analysis/block3-five-seed-v1/five_seed_primary.csv').set_index('dataset')
families={'Decision Tree':['decision_tree_default','decision_tree_balanced'],'Logistic Regression':['logistic_regression','logistic_regression_balanced'],'SVM-RBF':['svm_rbf'],'RIPPER':['ripper']}
conf=raw.groupby(['dataset','model']).macro_f1.agg(mean='mean',sd=lambda x:np.std(x,ddof=1)).reset_index();conf.to_csv(O/'configuration_summaries.csv',index=False,float_format='%.17g')
rows=[];corr=[]
for fam,models in families.items():
 a=conf[conf.model.isin(models)].groupby('dataset')[['mean','sd']].mean(); e=1-a['mean'];v=a.sd;a['score']=.7*(e-e.min())/(e.max()-e.min())+.3*(v-v.min())/(v.max()-v.min());a=a.reset_index().sort_values(['score','mean','sd','dataset'],ascending=[True,False,True,True],kind='stable');a['rank']=np.arange(1,18);a['canonical_rank']=a.dataset.map(u['rank']);a['canonical_stratum']=a.dataset.map(u.stratum);a['family']=fam;a['rank_difference']=a['rank']-a.canonical_rank;a['squared_difference']=a.rank_difference**2
 rho=1-a.squared_difference.sum()/816;pv=2*student_t.sf(abs(rho*np.sqrt(15/(1-rho*rho))),15);np.testing.assert_allclose(rho,spearmanr(a['rank'],a.canonical_rank).statistic)
 corr.append(dict(family=fam,ssd=int(a.squared_difference.sum()),rho=rho,p_value=pv,n=17));rows.append(a)
d=pd.concat(rows);d.to_csv(O/'independent_dataset_results.csv',index=False,float_format='%.17g');pd.DataFrame(corr).to_csv(O/'independent_correlations.csv',index=False,float_format='%.17g')
b2=read('experiments/analysis/block2-cross-model-consistency/dataset_results.csv');joined=d.merge(b2,left_on=['dataset','family'],right_on=['dataset','model_family']);
for x,y in [('mean','mean_macro_f1'),('sd','variability'),('score','difficulty_score'),('rank_x','rank_y')]:np.testing.assert_allclose(joined[x],joined[y],atol=1e-14)
hist=read('results/dataset_statistics/cross_model_validation/family_comparison.csv');hist=hist[hist.dataset.isin(u.index)];comp=d.merge(hist,left_on=['dataset','family'],right_on=['dataset','model_family']);summary=[]
for fam,a in comp.groupby('family'):
 for x,y in [('mean','f1_macro_mean'),('sd','f1_macro_std'),('score','family_difficulty_score'),('rank','family_difficulty_rank')]:
  delta=(a[x]-a[y]).abs();summary.append(dict(family=fam,metric=x,max_abs=delta.max(),mean_abs=delta.mean(),ranks_identical=bool((a['rank']==a.family_difficulty_rank).all())))
comp.to_csv(O/'historical_unified_family_comparison.csv',index=False,float_format='%.17g');pd.DataFrame(summary).to_csv(O/'historical_unified_differences.csv',index=False,float_format='%.17g')
profiles={'A':'results/dataset_statistics/dataset_experimental_profile.csv','H':'results/new_characterization_experiments/tables/dataset_experimental_profile.csv','U':'experiments/analysis/block3-five-seed-v1/unified_seed42.csv','F':'experiments/analysis/block3-five-seed-v1/five_seed_primary.csv','B_alias_U':'experiments/analysis/block3-five-seed-v1/unified_seed42.csv','older_A_export':'experiments/analysis/block3-five-seed-v1/historical_seed42.csv'};inventory=[];ranks=[];diagnostic=[]
for name,path in profiles.items():
 a=read(path).set_index('dataset');a=a.loc[u.index];rank=a['rank'] if 'rank' in a else a.predictive_difficulty_rank;label=a.stratum if 'stratum' in a else a.predictive_difficulty_label
 inventory.append(dict(name=name,path=path,sha256=sha(R/path),datasets=len(a),seeds='7,21,42,84,123' if name=='F' else '42',version='B in earlier Block 3 means U; not a distinct profile' if name=='B_alias_U' else 'date not independently recoverable; see git log'))
 for ds in a.index:ranks.append(dict(characterization=name,dataset=ds,rank=int(rank[ds]),stratum=label[ds]))
 for fam,sub in d.groupby('family'):
  q=rank.loc[sub.dataset].to_numpy();ssd=((sub['rank'].to_numpy()-q)**2).sum();diagnostic.append(dict(reference=name,family=fam,definition='seed42 family difficulty ranks vs available reference',ssd=ssd,rho=1-ssd/816))
pd.DataFrame(inventory).to_csv(O/'characterization_inventory.csv',index=False);pd.DataFrame(ranks).to_csv(O/'characterization_ranks.csv',index=False);pd.DataFrame(diagnostic).to_csv(O/'reference_diagnostics.csv',index=False)
d['annotation']=d['mean'].map(lambda x:f'{x:.2f}');d[['dataset','family','mean','annotation']].to_csv(O/'heatmap_all_68_values.csv',index=False,float_format='%.17g');d[d.dataset.isin(['anneal','sonar','semeion'])].to_csv(O/'focus_dataset_trace.csv',index=False,float_format='%.17g')
d.groupby(['family','canonical_stratum'])['mean'].agg(['mean','median','std','count']).to_csv(O/'group_statistics.csv',float_format='%.17g')
# Independently recompute H/U summaries and compare actual historical arrays.
h=read(profiles['H']).set_index('dataset').loc[u.index];hu=[]
for key,col in [('mean_macro_f1','baseline_macro_f1_mean'),('variability','cv_variability'),('difficulty_score','predictive_difficulty_score')]:
 delta=(h[col]-u[key]).abs();hu.append(dict(metric=key,maximum=delta.max(),mean=delta.mean(),max_dataset=delta.idxmax(),six_decimal=f'{delta.max():.6f}',four_decimal=f'{delta.max():.4f}'))
assert (h.predictive_difficulty_rank==u['rank']).all() and (h.predictive_difficulty_label==u.stratum).all()
part=read('results/new_characterization_experiments/tables/cv_partitions.csv')
for ds,a in part.groupby('dataset'):
 if ds not in u.index:continue
 with np.load(R/f'experiments/splits/saved_cv_indices/revision2-five-seed-v1/{ds}/seed_42.npz') as ar:
  for r in a.itertuples():i=(r.repeat-1)*5+r.fold-1;np.testing.assert_array_equal(ar[f'train_{i:02d}'],json.loads(r.train_indices));np.testing.assert_array_equal(ar[f'valid_{i:02d}'],json.loads(r.test_indices))
pd.DataFrame(hu).to_csv(O/'H_U_verified_summary.csv',index=False,float_format='%.17g')
print(pd.DataFrame(corr).to_string(index=False));print(d[d.dataset.isin(['anneal','sonar','semeion'])][['dataset','family','mean','annotation']].to_string(index=False));print(pd.DataFrame(summary).to_string(index=False))
