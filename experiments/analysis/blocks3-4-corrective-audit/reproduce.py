"""Compact numerical reproduction; no raw store, training or predictions required."""
from pathlib import Path
from itertools import combinations
import json,hashlib,sys
import numpy as np,pandas as pd
from scipy.stats import spearmanr
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[3];O=Path(__file__).parent
read=lambda p:pd.read_csv(R/p,float_precision='round_trip')
d=read('experiments/analysis/block3-optimal-tree-statistics/dataset_gains.csv');assert len(d)==34 and not d.duplicated(['dataset','solver']).any()
summary=[];tests=[];loo=[]
for solver,a in d.groupby('solver'):
 assert len(a)==17 and a.matched_cart.eq('cart_depth2_'+solver).all();np.testing.assert_allclose(a.solver_macro_f1-a.cart_macro_f1,a.gain,atol=1e-15)
 a=a.sort_values('dataset');y=a.gain.to_numpy();easy=a.stratum_U.eq('easy').to_numpy();obs=y[~easy].mean()-y[easy].mean();dist=[];found=False
 for ids in combinations(range(17),6):
  mask=np.zeros(17,dtype=bool);mask[list(ids)]=True;value=y[~mask].mean()-y[mask].mean();dist.append(value)
  if np.array_equal(mask,easy):found=True;np.testing.assert_allclose(obs,value,atol=1e-15)
 v=np.array(dist);assert len(v)==12376 and found and abs(v.mean())<1e-14
 one=int((v>=obs-1e-12).sum());two=int((abs(v)>=abs(obs)-1e-12).sum());tests.append(dict(solver=solver,statistic=obs,assignments=len(v),one_count=one,p_one=one/len(v),two_count=two,p_two=two/len(v),distribution_mean=v.mean()))
 for ref in ['U','F']:
  for label in ['easy','intermediate','hard','non_easy']:
   z=a[a['stratum_'+ref].ne('easy') if label=='non_easy' else a['stratum_'+ref].eq(label)];g=z.gain
   summary.append(dict(solver=solver,labels=ref,stratum=label,n=len(z),solver_mean=z.solver_macro_f1.mean(),cart_mean=z.cart_macro_f1.mean(),mean=g.mean(),median=g.median(),sd=g.std(ddof=1),minimum=g.min(),maximum=g.max()))
 for i,ds in enumerate(a.dataset):
  mask=np.arange(17)!=i;value=y[mask&~easy].mean()-y[mask&easy].mean();loo.append(dict(solver=solver,dataset=ds,contrast=value,change=value-obs))
for name,x in [('optimal_descriptive',pd.DataFrame(summary)),('permutation_validation',pd.DataFrame(tests)),('leave_one_out',pd.DataFrame(loo))]:x.to_csv(O/(name+'.csv'),index=False,float_format='%.17g')
if '--optimal-only' in sys.argv:
 print('Reconstructed optimal-tree summaries, exhaustive tests and leave-one-out contrasts.');sys.exit(0)
prior=read('experiments/analysis/block3-optimal-tree-statistics/permutation_tests.csv').set_index('solver')
for row in tests:np.testing.assert_allclose([row['statistic'],row['p_one'],row['p_two']],[prior.loc[row['solver'],k] for k in ['statistic','p_one_sided','p_two_sided']],rtol=1e-13);assert row['one_count']==prior.loc[row['solver'],'one_sided_count']
u=read('experiments/analysis/block3-five-seed-v1/unified_seed42.csv');f=read('experiments/analysis/block3-five-seed-v1/five_seed_primary.csv');seed=read('experiments/analysis/block3-five-seed-v1/per_seed_rankings.csv');h=read('results/new_characterization_experiments/tables/dataset_experimental_profile.csv');h=h[h.dataset.isin(u.dataset)].rename(columns={'baseline_macro_f1_mean':'mean_macro_f1','cv_variability':'variability','predictive_difficulty_rank':'rank','predictive_difficulty_label':'stratum'})
def score(frame,alpha):
 a=frame[['dataset','mean_macro_f1','variability']].copy();e=1-a.mean_macro_f1;v=a.variability;a['score']=alpha*(e-e.min())/(e.max()-e.min())+(1-alpha)*(v-v.min())/(v.max()-v.min());a=a.sort_values(['score','mean_macro_f1','variability','dataset'],ascending=[True,False,True,True],kind='stable');a['rank']=range(1,18);a['stratum']=['easy']*6+['intermediate']*6+['hard']*5;return a
rows=[];metrics=[]
for ref,base in [('H',h),('U',u)]:
 for alpha in [0,1]:
  a=score(base,alpha).set_index('dataset');b=base.set_index('dataset').loc[a.index];delta=(a['rank']-b['rank']).abs();a['reference']=ref;a['alpha']=alpha;rows.append(a.reset_index());metrics.append(dict(reference=ref,alpha=alpha,rho=spearmanr(a['rank'],b['rank']).statistic,changes=int((a.stratum!=b.stratum).sum()),mean_displacement=delta.mean(),max_displacement=delta.max(),crossers=';'.join(a.index[a.stratum!=b.stratum])))
pd.concat(rows).to_csv(O/'endpoint_rankings.csv',index=False,float_format='%.17g');pd.DataFrame(metrics).to_csv(O/'endpoint_comparison.csv',index=False,float_format='%.17g')
weights=read('experiments/analysis/block4-stability-selection/weight_assignments.csv');counts=[];mixed=[]
for ref,base in [('U',u),('F',f)]:
 for alpha in [.51,.60,.70,.80,.90]:
  a=score(base,alpha).set_index('dataset');old=weights[(weights.reference==ref)&(weights.alpha==alpha)].set_index('dataset').loc[a.index];assert (a['rank']==old['rank']).all() and (a.stratum==old.stratum).all()
  b=base.set_index('dataset').loc[a.index];counts.extend(dict(dataset=ds,reference=ref,alpha=alpha,match=a.loc[ds,'stratum']==b.loc[ds,'stratum']) for ds in a.index)
  mixed.append(dict(reference=ref,alpha=alpha,rho=spearmanr(a['rank'],b['rank']).statistic,changes=int((a.stratum!=b.stratum).sum()),mean_displacement=(a['rank']-b['rank']).abs().mean()))
pd.DataFrame(counts).groupby(['dataset','reference']).match.sum().to_csv(O/'weight_counts.csv');pd.DataFrame(mixed).to_csv(O/'mixed_weight_validation.csv',index=False)
seedstats=[]
for s,a in seed.groupby('seed'):
 a=a.set_index('dataset').loc[u.dataset];b=u.set_index('dataset').loc[a.index];assert len(a)==17;seedstats.append(dict(seed=int(s),rho=spearmanr(a['rank'],b['rank']).statistic,max_displacement=(a['rank']-b['rank']).abs().max()))
assert seed[seed.seed==42].set_index('dataset')['rank'].sort_index().equals(u.set_index('dataset')['rank'].sort_index())
seed.assign(match=seed.stratum==seed.dataset.map(u.set_index('dataset').stratum)).groupby('dataset').match.sum().to_csv(O/'seed_counts.csv');pd.DataFrame(seedstats).to_csv(O/'seed_statistics.csv',index=False)
# Discrete seed trajectories, direct labels in U order; no interpolated seed values.
colors={'easy':'#009E73','intermediate':'#E69F00','hard':'#0072B2'};seeds=[7,21,42,84,123];order=u.sort_values('rank');fig,ax=plt.subplots(figsize=(10,8));names={'banknote':'Banknote Authentication','tic_tac_toe':'Tic-Tac-Toe','breast_cancer':'Breast Cancer','car':'Car Evaluation','wine_red':'Wine Quality Red'}
for row in order.itertuples():
 a=seed[seed.dataset==row.dataset].set_index('seed').loc[seeds];ax.plot(range(5),a['rank'],color=colors[row.stratum],alpha=.65,lw=1,marker='o',ms=3)
 # Label at canonical setting with endpoint leaders to avoid overlap at last seed.
 ax.annotate(names.get(row.dataset,row.dataset.replace('_',' ').title()),xy=(4,int(a.loc[123,'rank'])),xytext=(5.2,row.rank),va='center',fontsize=9,color=colors[row.stratum],arrowprops=dict(arrowstyle='-',color=colors[row.stratum],lw=.45,alpha=.4))
ax.axvline(2,color='black',lw=.8,ls=':');ax.axhline(6.5,color='gray',ls='--',lw=.8);ax.axhline(12.5,color='gray',ls='--',lw=.8);ax.set_xticks(range(5),['7','21','42 (U)','84','123']);ax.set_yticks(range(1,18));ax.set_ylim(17.6,.4);ax.set_xlim(-.2,7.8);ax.set_xlabel('Partition seed (discrete settings)');ax.set_ylabel('Difficulty rank (1 = easiest)');ax.grid(axis='y',alpha=.15);fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(O/f'unified_seed_rank_trajectories.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
(O/'figure_manifest.json').write_text(json.dumps({ext:dict(path=str((O/f'unified_seed_rank_trajectories.{ext}').relative_to(R)),sha256=hashlib.sha256((O/f'unified_seed_rank_trajectories.{ext}').read_bytes()).hexdigest()) for ext in ['pdf','png']},indent=2))
print(pd.DataFrame(metrics).to_string(index=False));print(pd.DataFrame(tests).to_string(index=False))
