import json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
R=Path.cwd();O=R/'experiments/analysis/blocks1-2-corrective-audit';base=R/'experiments/results/official/revision2-five-seed-v1/block2b-five-seed/records';rows=[]
for ds in pd.read_csv(O/'independent_dataset_results.csv').dataset.unique():
 for model in ['svm_rbf','ripper']:
  for p in (base/ds/model).rglob('attempt_*.json'):
   a=json.loads(p.read_text())['payload'];assert a['execution_status']=='success';rows.append({k:a[k] for k in ['dataset','model','seed','macro_f1']})
a=pd.DataFrame(rows);assert len(a)==2550
profiles={n:pd.read_csv(R/f'experiments/analysis/block3-five-seed-v1/{file}.csv').set_index('dataset')['rank'] for n,file in [('U','unified_seed42'),('F','five_seed_primary')]};out=[]
for model,b in a.groupby('model'):
 seed=b.groupby(['dataset','seed']).macro_f1.agg(mean='mean',sd='std');agg=seed.groupby('dataset').mean()
 for method,summary in [('five_seed_mean_within_sd',agg),('five_seed_pooled_sd',b.groupby('dataset').macro_f1.agg(mean='mean',sd='std'))]:
  e=1-summary['mean'];v=summary.sd;summary=summary.assign(score=.7*(e-e.min())/(e.max()-e.min())+.3*(v-v.min())/(v.max()-v.min())).reset_index().sort_values(['score','mean','sd','dataset'],ascending=[True,False,True,True]);summary['rank']=np.arange(1,18); summary.to_csv(O/f'{model}_{method}_dataset_ranks.csv',index=False,float_format='%.17g')
  for ref,ranks in profiles.items():
   q=ranks.loc[summary.dataset].to_numpy();ssd=((summary['rank']-q)**2).sum();out.append(dict(model=model,diagnostic=method,reference=ref,ssd=int(ssd),rho=1-ssd/816))
pd.DataFrame(out).to_csv(O/'documented_aggregation_diagnostics.csv',index=False);print(pd.DataFrame(out).to_string(index=False))
