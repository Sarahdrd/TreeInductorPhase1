"""Read-only artifact audit; no estimator fitting. Run from repository root."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[2]
O=R/'experiments/analysis/block1-canonical-provenance'; O.mkdir(exist_ok=True)
hp=R/'results/new_characterization_experiments/tables/dataset_experimental_profile.csv'
up=R/'experiments/analysis/block3-five-seed-v1/unified_seed42.csv'
h=pd.read_csv(hp); h=h[h.ranking_eligible].set_index('dataset')
u=pd.read_csv(up).set_index('dataset')
assert set(h.index)==set(u.index)
cols={'mean_macro_f1':'baseline_macro_f1_mean','variability':'cv_variability','difficulty_score':'predictive_difficulty_score','rank':'predictive_difficulty_rank','stratum':'predictive_difficulty_label','normalized_error':'predictive_error_score','normalized_variability':'cv_variability_score'}
c=pd.DataFrame(index=u.index); summary=[]
for k,v in cols.items():
 c['H_'+k]=h[v]; c['U_'+k]=u[k]
 if k not in ('stratum',): c['difference_'+k]=c['U_'+k]-c['H_'+k]
 if k in ('mean_macro_f1','variability','difficulty_score'):
  a=c['difference_'+k].abs(); summary.append(dict(metric=k,maximum_absolute_difference=a.max(),mean_absolute_difference=a.mean(),maximum_dataset=a.idxmax()))
assert (c.H_rank==c.U_rank).all() and (c.H_stratum==c.U_stratum).all()
for frame,f,v,d in [(h,'baseline_macro_f1_mean','cv_variability','predictive_difficulty_score'),(u,'mean_macro_f1','variability','difficulty_score')]:
 e=1-frame[f]; z=lambda x:(x-x.min())/(x.max()-x.min())
 np.testing.assert_allclose(.7*z(e)+.3*z(frame[v]),frame[d],atol=1e-14)
s=pd.read_csv(R/'experiments/analysis/block3-five-seed-v1/seed_model_statistics.csv'); s=s[s.seed==42].groupby('dataset')[['mean_f1','sd_f1']].mean()
np.testing.assert_allclose(s.mean_f1,u.loc[s.index].mean_macro_f1)
np.testing.assert_allclose(s.sd_f1,u.loc[s.index].variability)
p=pd.read_csv(R/'results/new_characterization_experiments/tables/cv_partitions.csv'); folds=[]
for name in u.index:
 rows=p[p.dataset==name].sort_values(['repeat','fold'])
 assert len(rows)==15
 with np.load(R/f'experiments/splits/saved_cv_indices/revision2-five-seed-v1/{name}/seed_42.npz') as a:
  for i,row in enumerate(rows.itertuples()):
   np.testing.assert_array_equal(a[f'train_{i:02d}'],json.loads(row.train_indices)); np.testing.assert_array_equal(a[f'valid_{i:02d}'],json.loads(row.test_indices))
   folds.append(dict(dataset=name,repeat=row.repeat,fold=row.fold,train_equal=True,test_equal=True))
c.to_csv(O/'H_vs_U.csv',float_format='%.17g'); pd.DataFrame(summary).to_csv(O/'difference_summary.csv',index=False,float_format='%.17g'); pd.DataFrame(folds).to_csv(O/'fold_comparison.csv',index=False)
nb=[]
for name in ('Dataset_Characterization','New_Characterization_Experiments','Default_Tree_Canonical_Strata'):
 path=R/f'experiments/{name}.ipynb'; data=json.loads(path.read_text(encoding='utf-8')); sources=[''.join(x['source']) for x in data['cells']]; nb.append({'notebook':name,'cells':len(sources),'relevant_cells':[i for i,x in enumerate(sources) if any(t in x for t in ('RepeatedStratifiedKFold','dataset_experimental_profile','build_preprocessor','random_state'))],'metadata':data['metadata']})
(O/'notebook_audit.json').write_text(json.dumps(nb,indent=2))
(O/'validation.json').write_text(json.dumps(dict(datasets=17,folds_compared=len(folds),ranks_equal=True,strata_equal=True,normalization_verified=True,unified_summary_verified=True,models_fitted=0,input_sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (hp,up)}),indent=2))
print(pd.DataFrame(summary).to_string(index=False))
