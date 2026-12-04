from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.stats import spearmanr
from experiments.protocol.block5_analysis import score,ALPHAS
from experiments.protocol.block3_analysis import RENAME
from experiments.protocol.infrastructure import environment
R=Path.cwd(); O=R/'experiments/analysis/block4-stability-selection'; O.mkdir(exist_ok=True)
read=lambda p:pd.read_csv(R/p,float_precision='round_trip')
U=read('experiments/analysis/block3-five-seed-v1/unified_seed42.csv'); F=read('experiments/analysis/block3-five-seed-v1/five_seed_primary.csv'); H=read('results/new_characterization_experiments/tables/dataset_experimental_profile.csv').rename(columns=RENAME); H=H[H.dataset.isin(U.dataset)]
seed=read('experiments/analysis/block3-five-seed-v1/per_seed_rankings.csv'); model=read('experiments/analysis/block3-five-seed-v1/seed_model_statistics.csv')
agg=model.groupby(['dataset','model'])[['mean_f1','sd_f1']].mean().groupby('dataset').mean(); ff=F.set_index('dataset').loc[agg.index]; np.testing.assert_allclose(agg.mean_f1,ff.mean_macro_f1,atol=1e-14); np.testing.assert_allclose(agg.sd_f1,ff.variability,atol=1e-14)
rows=[]; metrics=[]
for ref,profile in [('H',H),('U',U),('F',F)]:
 base=profile.set_index('dataset')
 for alpha in ALPHAS:
  a=score(profile,alpha).set_index('dataset').loc[base.index]; a['reference']=ref;a['alpha']=alpha;a['reference_label']=base.stratum;a['matches']=a.stratum==base.stratum
  rows.append(a.reset_index()); delta=(a['rank']-base['rank']).abs(); changed=a.index[~a.matches]
  metrics.append(dict(reference=ref,alpha=alpha,rho=spearmanr(a['rank'],base['rank']).statistic,changes=len(changed),agreement=100*a.matches.mean(),mean_displacement=delta.mean(),max_displacement=delta.max(),crossers=';'.join(sorted(changed))))
grid=pd.concat(rows); summary=U[['dataset','difficulty_score','rank','stratum']].rename(columns={x:'U_'+x for x in ['difficulty_score','rank','stratum']}).merge(F[['dataset','difficulty_score','rank','stratum']].rename(columns={x:'F_'+x for x in ['difficulty_score','rank','stratum']}),on='dataset').set_index('dataset')
for ref in ['H','U','F']:
 a=grid[grid.reference==ref]; summary[ref+'_weight_count']=a.groupby('dataset').matches.sum().astype(int); summary[ref+'_weight_denominator']=5
 for alpha in ALPHAS: summary[f'{ref}_label_{alpha:.2f}']=a[a.alpha==alpha].set_index('dataset').stratum
summary['seed_count_U']=seed.assign(match=seed.stratum==seed.dataset.map(U.set_index('dataset').stratum)).groupby('dataset').match.sum().astype(int); summary['seed_denominator']=5
summary['count_comparison']=np.where(summary.U_weight_count==summary.F_weight_count,'equal','different'); summary['both_vary']= (summary.U_weight_count<5)&(summary.F_weight_count<5)
seedmetrics=[]
for s,a in seed.groupby('seed'):
 a=a.set_index('dataset').loc[U.dataset]; b=U.set_index('dataset').loc[a.index]; delta=(a['rank']-b['rank']).abs(); seedmetrics.append(dict(seed=s,rho=spearmanr(a['rank'],b['rank']).statistic,mean_displacement=delta.mean(),max_displacement=delta.max(),changed_labels=int((a.stratum!=b.stratum).sum())))
hu=grid[grid.reference=='H'].merge(grid[grid.reference=='U'],on=['dataset','alpha'],suffixes=('_H','_U')); hu['rank_equal']=hu.rank_H==hu.rank_U;hu['label_equal']=hu.stratum_H==hu.stratum_U
old=read('experiments/analysis/block5-label-stability-v1/weight_stability.csv').set_index('dataset'); assert (summary.F_weight_count==old.loc[summary.index].weight_matches).all()
for name,df in [('weight_assignments',grid),('weight_metrics',pd.DataFrame(metrics)),('stability_summary',summary.reset_index()),('seed_metrics',pd.DataFrame(seedmetrics)),('H_U_perturbation_comparison',hu),('sonar_details',grid[grid.dataset=='sonar'])]:df.to_csv(O/(name+'.csv'),index=False,float_format='%.17g')
(O/'validation.json').write_text(json.dumps(dict(F_components_verified=True,F_counts_match_archive=True,datasets=17,weight_grid=list(ALPHAS),seeds=sorted(seed.seed.unique().tolist()),environment=environment(),models_fitted=0),indent=2))
print(pd.DataFrame(metrics).to_string(index=False));print(summary[['U_weight_count','F_weight_count','seed_count_U']].to_string());print(pd.DataFrame(seedmetrics).to_string(index=False))
