"""Numerical reconstruction from stored scientific summaries. Never trains models."""
from pathlib import Path
from itertools import combinations
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]
A=ROOT/'experiments/analysis'
CANONICAL=['decision_tree_default','decision_tree_balanced','logistic_regression','logistic_regression_balanced']
FAMILIES={'Decision Tree':CANONICAL[:2],'Logistic Regression':CANONICAL[2:],'SVM-RBF':['svm_rbf'],'RIPPER':['ripper']}

def read(path):
    path=ROOT/path
    if not path.is_file():raise FileNotFoundError(f'Missing publication input: {path.relative_to(ROOT)}. Consult publication_files.csv.')
    return pd.read_csv(path,float_precision='round_trip')
def norm(x):return (x-x.min())/(x.max()-x.min()) if x.max()!=x.min() else x*0

def score(df,alpha=.7,error=None):
    d=df[['dataset','mean_macro_f1','variability']].copy()
    d['normalized_error']=norm(1-d.mean_macro_f1 if error is None else error)
    d['normalized_variability']=norm(d.variability)
    d['difficulty_score']=alpha*d.normalized_error+(.3 if alpha==.7 else 1-alpha)*d.normalized_variability
    d=d.sort_values(['difficulty_score','mean_macro_f1','variability','dataset'],ascending=[True,False,True,True],kind='stable')
    assert len(d)==17 and d.dataset.is_unique
    d['rank']=np.arange(1,18);d['stratum']=['easy']*6+['intermediate']*6+['hard']*5
    return d.reset_index(drop=True)
def aggregate(m):
    return m.groupby('dataset')[['mean_f1','sd_f1']].mean().reset_index().rename(columns={'mean_f1':'mean_macro_f1','sd_f1':'variability'})
def compare(x,b):
    x=x.set_index('dataset');b=b.set_index('dataset').loc[x.index];delta=abs(x['rank']-b['rank']);rho,p=spearmanr(x['rank'],b['rank'])
    return dict(rho=rho,p_asymptotic=p,changed_labels=int((x.stratum!=b.stratum).sum()),mean_displacement=delta.mean(),max_displacement=int(delta.max()))
def run(out,figures=False):
    # Refuse overwrites and paths inside authoritative inputs.
    out=out.resolve()
    if out==ROOT or A.resolve()==out or A.resolve() in out.parents:raise ValueError('Choose a separate output directory outside experiments/analysis.')
    out.mkdir(parents=True,exist_ok=False)
    def save(name,d):d.to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    m=read('experiments/analysis/block3-five-seed-v1/seed_model_statistics.csv')
    assert set(m.model)==set(CANONICAL) and m['count'].eq(15).all() and len(m)==340
    U=score(aggregate(m[m.seed==42]));F=score(aggregate(m.groupby(['dataset','model'])[['mean_f1','sd_f1']].mean().reset_index()))
    Hraw=read('experiments/reproduction/inputs/historical_profile.csv');Hraw=Hraw[Hraw.dataset.isin(U.dataset)]
    H=score(Hraw.rename(columns={'baseline_macro_f1_mean':'mean_macro_f1','cv_variability':'variability'}))
    for name,d in [('U',U),('F',F),('H',H)]:save(name,d)
    hu=H.merge(U,on='dataset',suffixes=('_H','_U'));save('H_U_comparison',hu)
    save('H_U_differences',pd.DataFrame([dict(metric=k,max_abs=float(abs(hu[k+'_U']-hu[k+'_H']).max()),mean_abs=float(abs(hu[k+'_U']-hu[k+'_H']).mean())) for k in ['mean_macro_f1','variability','difficulty_score']]))
    seed=pd.concat([score(aggregate(z)).assign(seed=s) for s,z in m.groupby('seed')],ignore_index=True);save('seed_rankings',seed)
    save('seed_metrics',pd.DataFrame([dict(seed=int(s),**compare(z,U)) for s,z in seed.groupby('seed')]))
    weights=pd.concat([score(base,w).assign(reference=ref,alpha=w) for ref,base in [('U',U),('F',F)] for w in [.51,.6,.7,.8,.9]],ignore_index=True);save('weight_rankings',weights)
    save('weight_metrics',pd.DataFrame([dict(reference=ref,alpha=w,**compare(z,U if ref=='U' else F)) for (ref,w),z in weights.groupby(['reference','alpha'])]))
    counts=U[['dataset']].copy()
    for ref,base in [('U',U),('F',F)]:
        z=weights[weights.reference==ref];counts[ref+'_weight_count']=counts.dataset.map(z.assign(matches=z.stratum==z.dataset.map(base.set_index('dataset').stratum)).groupby('dataset').matches.sum())
    counts['seed_count_U']=counts.dataset.map(seed.assign(matches=seed.stratum==seed.dataset.map(U.set_index('dataset').stratum)).groupby('dataset').matches.sum());save('stability_counts',counts)
    endpoints=pd.concat([score(U,w).assign(alpha=w) for w in [0,1]],ignore_index=True);save('endpoint_rankings',endpoints);save('endpoint_metrics',pd.DataFrame([dict(alpha=w,**compare(z,U)) for w,z in endpoints.groupby('alpha')]))
    # Canonical fold data and family summary calculations remain separate from expected ranks.
    fold=read('experiments/analysis/blocks1-2-corrective-audit/verified_fold_scores.csv');assert len(fold)==1530 and set(fold.seed)=={42}
    cfg=fold.groupby(['dataset','model']).macro_f1.agg(mean_f1='mean',sd_f1='std',count='size').reset_index();assert cfg['count'].eq(15).all()
    cross=pd.concat([score(aggregate(cfg[cfg.model.isin(models)])).assign(family=fam) for fam,models in FAMILIES.items()],ignore_index=True);save('cross_model_datasets',cross)
    save('cross_model_correlations',pd.DataFrame([dict(family=fam,**compare(z,U)) for fam,z in cross.groupby('family')]))
    group=cross.assign(stratum_U=cross.dataset.map(U.set_index('dataset').stratum)).groupby(['family','stratum_U']).agg(n=('dataset','size'),mean_macro_f1=('mean_macro_f1','mean'),sd_across_datasets=('mean_macro_f1','std'),mean_within_cv_sd=('variability','mean')).reset_index();save('cross_model_groups',group)
    five=[]
    for family in ['svm_rbf','ripper']:
        z=read(f'experiments/analysis/blocks1-2-corrective-audit/{family}_five_seed_mean_within_sd_dataset_ranks.csv').rename(columns={'mean':'mean_macro_f1','sd':'variability'})
        five.append(dict(family=family,**compare(score(z),F)))
    save('five_seed_cross_model',pd.DataFrame(five))
    # Chance correction is applied after aggregation, not to individual fold ratios.
    dummy=read('experiments/analysis/block4-chance-correction-v1/dummy_seed_statistics.csv');dummy=dummy.groupby(['dataset','model']).mean_f1.mean().unstack();save('dummy_means',dummy.reset_index())
    err=(1-F.mean_macro_f1)/(1-F.dataset.map(dummy.dummy_stratified));assert err.between(0,1).all()
    corrected=score(F,error=err);save('chance_corrected',corrected);save('chance_comparison',pd.DataFrame([compare(corrected,F)]))
    # Equal-dataset solver statistics and exhaustive tests from paired means/gains.
    gains=read('experiments/analysis/block3-optimal-tree-statistics/dataset_gains.csv');assert len(gains)==34
    np.testing.assert_allclose(gains.solver_macro_f1-gains.cart_macro_f1,gains.gain,atol=1e-14)
    for ref,base in [('U',U),('F',F)]:assert (gains['stratum_'+ref]==gains.dataset.map(base.set_index('dataset').stratum)).all()
    desc=[];tests=[];loo=[]
    for solver,z in gains.groupby('solver'):
        z=z.sort_values('dataset');assert len(z)==17 and z.matched_cart.eq('cart_depth2_'+solver).all()
        y=z.gain.to_numpy();easy=z.stratum_U.eq('easy').to_numpy();obs=y[~easy].mean()-y[easy].mean();dist=[]
        for ids in combinations(range(17),6):
            mask=np.zeros(17,dtype=bool);mask[list(ids)]=True;dist.append(y[~mask].mean()-y[mask].mean())
        dist=np.asarray(dist);one=int((dist>=obs-1e-12).sum());two=int((abs(dist)>=abs(obs)-1e-12).sum())
        tests.append(dict(solver=solver,contrast=obs,assignments=len(dist),directional_count=one,absolute_count=two,p_one=one/len(dist),p_two=two/len(dist)))
        for ref in ['U','F']:
            for st in ['easy','intermediate','hard','non_easy']:
                a=z[z['stratum_'+ref].ne('easy') if st=='non_easy' else z['stratum_'+ref].eq(st)]
                desc.append(dict(solver=solver,reference=ref,stratum=st,n=len(a),solver_mean=a.solver_macro_f1.mean(),cart_mean=a.cart_macro_f1.mean(),mean=a.gain.mean(),median=a.gain.median(),sd=a.gain.std(ddof=1),minimum=a.gain.min(),maximum=a.gain.max()))
        for i,ds in enumerate(z.dataset):
            keep=np.arange(17)!=i;loo.append(dict(solver=solver,dataset=ds,contrast=y[keep&~easy].mean()-y[keep&easy].mean()))
    save('solver_gains',gains);save('solver_descriptive',pd.DataFrame(desc));save('solver_permutations',pd.DataFrame(tests));save('solver_leave_one_out',pd.DataFrame(loo))
    # Reconstruct regularization means from per-seed paired summaries (not final strata).
    reg=read('experiments/analysis/block6-tree-regularization-v1/seed_regularization_effects.csv');reg=reg[reg.class_weight=='both'].groupby(['dataset','panel']).mean_delta.mean().reset_index();reg['stratum_U']=reg.dataset.map(U.set_index('dataset').stratum);save('regularization_dataset',reg)
    save('regularization_strata',reg.groupby(['panel','stratum_U']).mean_delta.agg(n='size',mean='mean',median='median',sd='std').reset_index())
    # Historical descriptor associations are derived from archived descriptor inputs.
    descriptors=read('experiments/reproduction/inputs/historical_sample_class_analysis.csv')
    common=[c for c in ['n_samples','n_classes','min_class_count','imbalance_ratio'] if c in descriptors.columns]
    if common:
        merged=H.merge(descriptors[['dataset']+common],on='dataset');merged['predictive_error']=1-merged.mean_macro_f1;save('historical_descriptor_correlations',pd.DataFrame([dict(descriptor=c,metric=v,rho=spearmanr(merged[c],merged[v]).statistic) for c in common for v in ['predictive_error','variability','difficulty_score']]))
    # Additional numerical reconstruction from archived fold/seed summaries.
    tree=read('experiments/reproduction/inputs/historical_tree_fold_metrics.csv')
    treecols=['f1_train','f1_validation','generalization_gap','depth','nodes','leaves','leaf_occupancy_mean','leaf_occupancy_median','leaf_fraction_one','leaf_fraction_le_five']
    tree_mean=tree.groupby(['dataset','stratum'])[treecols].mean().reset_index();save('historical_tree_means',tree_mean)
    magic=read('experiments/analysis/block7-magic-subsampling-v1/model_seed_statistics.csv')
    z=magic.groupby(['sample_id','sample_size','model'])[['mean_macro_f1','within_seed_sd']].mean().groupby(['sample_id','sample_size']).mean().reset_index().rename(columns={'within_seed_sd':'variability'})
    ref=read('experiments/analysis/block7-magic-subsampling-v1/normalization_reference.csv').iloc[0]
    z['error']=1-z.mean_macro_f1;z['difficulty_score']=.7*(z.error-ref.E_min_ref)/(ref.E_max_ref-ref.E_min_ref)+.3*(z.variability-ref.V_min_ref)/(ref.V_max_ref-ref.V_min_ref)
    save('magic_components',z);save('magic_size_means',z.groupby('sample_size')[['mean_macro_f1','variability','error','difficulty_score']].mean().reset_index())
    if figures:
        from figures import generate
        generate(out,U,seed,cross,group,pd.DataFrame([dict(family=fam,**compare(z,U)) for fam,z in cross.groupby('family')]),reg,z,tree_mean)
    (out/'run.json').write_text(json.dumps(dict(training_runs=0,predictions_generated=0,solver_runs=0,eligible_datasets=17,outputs=sorted(p.name for p in out.iterdir())),indent=2))
    print(f'Reconstructed numerical analyses in {out}')
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--figures',action='store_true');args=p.parse_args()
    try:run(args.output,args.figures)
    except (FileNotFoundError,FileExistsError,ValueError) as exc:p.exit(2,str(exc)+'\n')
