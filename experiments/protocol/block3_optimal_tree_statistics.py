"""Exact dataset-level statistical audit; never runs training or solvers."""
from pathlib import Path
from itertools import combinations
import json,hashlib
import numpy as np
import pandas as pd
from .block8_scientific import load_records,paired
from .infrastructure import environment
R=Path(__file__).resolve().parents[2]; O=R/'experiments/analysis/block3-optimal-tree-statistics'; O.mkdir(exist_ok=True)
def main():
 frame,_,config,audit=load_records()
 u=pd.read_csv(R/'experiments/analysis/block3-five-seed-v1/unified_seed42.csv',float_precision='round_trip').set_index('dataset')
 f=pd.read_csv(R/'experiments/analysis/block3-five-seed-v1/five_seed_primary.csv',float_precision='round_trip').set_index('dataset')
 prior=pd.read_csv(R/'experiments/analysis/block8-scientific-v1/dataset_paired_deltas.csv',float_precision='round_trip')
 rows=[]
 perf=frame.groupby(['dataset','model','seed']).validation_macro_f1.mean().groupby(['dataset','model']).mean()
 for solver in ['murtree','quant_bnb']:
  base='cart_depth2_'+solver
  pairs=paired(frame,frame[frame.model.eq(base)],solver,'representation_matched_depth2_CART',True)
  gains=pairs.groupby('dataset').delta.mean()
  for ds,gain in gains.items():
   sv=perf.loc[(ds,solver)]; bv=perf.loc[(ds,base)]; np.testing.assert_allclose(sv-bv,gain,atol=1e-15)
   previous=prior[(prior.dataset==ds)&(prior.model==solver)&(prior.reference=='representation_matched_depth2_CART')].mean_delta.item(); np.testing.assert_allclose(gain,previous,atol=1e-15)
   rows.append(dict(dataset=ds,solver=solver,matched_cart=base,solver_macro_f1=sv,cart_macro_f1=bv,gain=gain,canonical_score=u.loc[ds,'difficulty_score'],canonical_rank=int(u.loc[ds,'rank']),stratum_U=u.loc[ds,'stratum'],stratum_F=f.loc[ds,'stratum'],source='block8-optimal-trees-v1/official-depth2-v1/results/records'))
 data=pd.DataFrame(rows); assert len(data)==34 and not data.duplicated(['dataset','solver']).any()
 desc=[]; tests=[]; loo=[]; contributions=[]
 for solver,a in data.groupby('solver'):
  a=a.sort_values('dataset').reset_index(drop=True); y=a.gain.to_numpy(); easy=a.stratum_U.eq('easy').to_numpy(); obs=y[~easy].mean()-y[easy].mean()
  assert easy.sum()==6 and len(y)==17
  distribution=[]; observed_index=None
  for idx in combinations(range(17),6):
   mask=np.zeros(17,dtype=bool); mask[list(idx)]=True
   stat=y[~mask].mean()-y[mask].mean()
   if np.array_equal(mask,easy): observed_index=len(distribution); np.testing.assert_allclose(stat,obs,atol=1e-15)
   distribution.append(dict(easy_datasets=';'.join(a.iloc[list(idx)].dataset),statistic=stat))
  dist=pd.DataFrame(distribution); assert len(dist)==12376 and observed_index is not None and abs(dist.statistic.mean())<1e-14
  tol=1e-12; one=int((dist.statistic>=obs-tol).sum()); two=int((dist.statistic.abs()>=abs(obs)-tol).sum())
  tests.append(dict(solver=solver,n_easy=6,n_non_easy=11,easy_mean=y[easy].mean(),non_easy_mean=y[~easy].mean(),statistic=obs,assignments=len(dist),one_sided_count=one,p_one_sided=one/len(dist),two_sided_count=two,p_two_sided=two/len(dist),tolerance=tol,observed_assignment_index=observed_index,distribution_mean=dist.statistic.mean()))
  dist.to_csv(O/f'permutations_{solver}.csv',index=False,float_format='%.17g')
  assert np.array_equal(easy,a.stratum_F.eq('easy'))
  for ref in ['U','F']:
   for label in ['easy','intermediate','hard','non_easy']:
    sub=a[a['stratum_'+ref].ne('easy') if label=='non_easy' else a['stratum_'+ref].eq(label)]; v=sub.gain
    desc.append(dict(solver=solver,labels=ref,stratum=label,n=len(v),solver_mean=sub.solver_macro_f1.mean(),cart_mean=sub.cart_macro_f1.mean(),mean=v.mean(),median=v.median(),sd=v.std(ddof=1),minimum=v.min(),maximum=v.max(),q1=v.quantile(.25),q3=v.quantile(.75),iqr=v.quantile(.75)-v.quantile(.25),positive=int((v>0).sum()),zero=int((v==0).sum()),negative=int((v<0).sum())))
  for i,row in a.iterrows():
   keep=np.arange(17)!=i; value=y[keep&~easy].mean()-y[keep&easy].mean()
   loo.append(dict(solver=solver,removed_dataset=row.dataset,full_statistic=obs,leave_one_out_statistic=value,change=value-obs))
   contributions.append(dict(solver=solver,dataset=row.dataset,stratum=row.stratum_U,gain=row.gain,contribution_to_contrast=(-row.gain/6 if easy[i] else row.gain/11)))
 for name,table in [('dataset_gains',data),('descriptive_statistics',pd.DataFrame(desc)),('permutation_tests',pd.DataFrame(tests)),('leave_one_out',pd.DataFrame(loo)),('contributions',pd.DataFrame(contributions))]: table.to_csv(O/(name+'.csv'),index=False,float_format='%.17g')
 data[['dataset','stratum_U','stratum_F']].drop_duplicates().to_csv(O/'label_comparison.csv',index=False)
 audit['analysis_environment']=environment(); audit['training_runs']=0; audit['permutation_tolerance']=1e-12; audit['all_primary_gains_match_saved']=True
 (O/'validation.json').write_text(json.dumps(audit,indent=2)); print(pd.DataFrame(tests).to_string(index=False)); print(pd.DataFrame(desc).query('stratum != "non_easy"')[['solver','labels','stratum','mean','median','sd']].to_string(index=False))
if __name__=='__main__':main()
