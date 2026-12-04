"""Compare reconstructed outputs with independent authoritative stored exports."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
def main(output):
    output=Path(output);checks=[]
    def read(p):return pd.read_csv(p,float_precision='round_trip')
    def equal(name,actual,expected):
        np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-14);checks.append(name)
    def frame(name,a,b,keys,cols):
        a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index();assert a.index.equals(b.index),name
        for c in cols:
            if a[c].dtype.kind in 'ifub':equal(name+' '+c,a[c],b[c])
            else:assert a[c].equals(b[c]),name+' '+c;checks.append(name+' '+c)
    for ref,file in [('U','unified_seed42'),('F','five_seed_primary')]:frame(ref,read(output/(ref+'.csv')),read(ROOT/f'experiments/analysis/block3-five-seed-v1/{file}.csv'),['dataset'],['mean_macro_f1','variability','difficulty_score','rank','stratum'])
    frame('per seed',read(output/'seed_rankings.csv'),read(ROOT/'experiments/analysis/block3-five-seed-v1/per_seed_rankings.csv'),['dataset','seed'],['rank','stratum','difficulty_score'])
    h=read(output/'H.csv');u=read(output/'U.csv');assert h.set_index('dataset')['rank'].sort_index().equals(u.set_index('dataset')['rank'].sort_index());assert h.set_index('dataset').stratum.sort_index().equals(u.set_index('dataset').stratum.sort_index());checks.append('H/U ranks and strata')
    frame('H/U differences',read(output/'H_U_differences.csv'),read(ROOT/'experiments/analysis/block1-canonical-provenance/difference_summary.csv').rename(columns={'maximum_absolute_difference':'max_abs','mean_absolute_difference':'mean_abs'}),['metric'],['max_abs','mean_abs'])
    frame('stability counts',read(output/'stability_counts.csv'),read(ROOT/'experiments/analysis/block4-stability-selection/stability_summary.csv'),['dataset'],['U_weight_count','F_weight_count','seed_count_U'])
    old=read(ROOT/'experiments/analysis/block4-stability-selection/weight_metrics.csv');old=old[old.reference.isin(['U','F'])].rename(columns={'changes':'changed_labels'})
    frame('mixed weights',read(output/'weight_metrics.csv'),old,['reference','alpha'],['rho','changed_labels','mean_displacement','max_displacement'])
    old=read(ROOT/'experiments/analysis/blocks3-4-corrective-audit/endpoint_comparison.csv');old=old[old.reference=='U'].rename(columns={'changes':'changed_labels'})
    frame('endpoints',read(output/'endpoint_metrics.csv'),old,['alpha'],['rho','changed_labels','mean_displacement','max_displacement'])
    frame('cross model',read(output/'cross_model_correlations.csv'),read(ROOT/'experiments/analysis/block2-cross-model-consistency/correlations.csv').rename(columns={'model_family':'family','spearman_rho':'rho','p_value':'p_asymptotic'}),['family'],['rho','p_asymptotic'])
    frame('all 68 cross-model figure cells',read(output/'cross_model_datasets.csv'),read(ROOT/'experiments/analysis/block2-cross-model-consistency/dataset_results.csv').rename(columns={'model_family':'family'}),['dataset','family'],['mean_macro_f1','variability','difficulty_score','rank'])
    frame('cross groups',read(output/'cross_model_groups.csv'),read(ROOT/'experiments/analysis/block2-cross-model-consistency/group_summary.csv').rename(columns={'model_family':'family','canonical_stratum':'stratum_U','n_datasets':'n','sd':'sd_across_datasets'}),['family','stratum_U'],['n','mean_macro_f1','sd_across_datasets'])
    z=read(output/'five_seed_cross_model.csv').set_index('family');equal('F svm rho',z.loc['svm_rbf','rho'],.9387254901960784);equal('F ripper rho',z.loc['ripper','rho'],.9779411764705882)
    frame('chance corrected',read(output/'chance_corrected.csv'),read(ROOT/'experiments/analysis/block4-chance-correction-v1/chance_corrected_ranking.csv').rename(columns={'corrected_rank':'rank','corrected_stratum':'stratum','chance_corrected_difficulty':'difficulty_score'}),['dataset'],['rank','stratum','difficulty_score'])
    frame('solver descriptive',read(output/'solver_descriptive.csv'),read(ROOT/'experiments/analysis/block3-optimal-tree-statistics/descriptive_statistics.csv').rename(columns={'labels':'reference'}),['solver','reference','stratum'],['n','solver_mean','cart_mean','mean','median','sd','minimum','maximum'])
    frame('exact permutations',read(output/'solver_permutations.csv'),read(ROOT/'experiments/analysis/block3-optimal-tree-statistics/permutation_tests.csv').rename(columns={'statistic':'contrast','one_sided_count':'directional_count','two_sided_count':'absolute_count','p_one_sided':'p_one','p_two_sided':'p_two'}),['solver'],['contrast','assignments','directional_count','absolute_count','p_one','p_two'])
    frame('leave one out',read(output/'solver_leave_one_out.csv'),read(ROOT/'experiments/analysis/block3-optimal-tree-statistics/leave_one_out.csv').rename(columns={'removed_dataset':'dataset','leave_one_out_statistic':'contrast'}),['solver','dataset'],['contrast'])
    frame('regularization dataset means',read(output/'regularization_dataset.csv'),read(ROOT/'experiments/analysis/block6-tree-regularization-v1/dataset_regularization_effects.csv'),['dataset','panel'],['mean_delta'])
    old=read(ROOT/'experiments/analysis/block6-tree-regularization-v1/stratum_regularization_effects.csv');old=old[old.class_weight=='both'].rename(columns={'canonical_stratum':'stratum_U','datasets':'n','mean_dataset_delta':'mean','median_dataset_delta':'median','sd_across_datasets':'sd'})
    dataset=read(ROOT/'experiments/analysis/block6-tree-regularization-v1/dataset_regularization_effects.csv')
    dataset['stratum_U']=dataset.dataset.map(u.set_index('dataset').stratum)
    expected=dataset.groupby(['panel','stratum_U']).mean_delta.agg(n='size',mean='mean',median='median',sd='std').reset_index()
    frame('regularization U strata',read(output/'regularization_strata.csv'),expected,['panel','stratum_U'],['n','mean','median','sd'])
    f=read(output/'F.csv');reg=read(output/'regularization_dataset.csv');reg['stratum_U']=reg.dataset.map(f.set_index('dataset').stratum)
    fsummary=reg.groupby(['panel','stratum_U']).mean_delta.agg(n='size',mean='mean',median='median',sd='std').reset_index()
    frame('older regularization summary uses F',fsummary,old,['panel','stratum_U'],['n','mean','median','sd'])
    tree=read(ROOT/'experiments/reproduction/inputs/historical_tree_dataset_metrics.csv')
    tree=tree.rename(columns={c:c[:-5] for c in tree.columns if c.endswith('_mean')})
    frame('historical tree means',read(output/'historical_tree_means.csv'),tree,['dataset'],['f1_train','f1_validation','generalization_gap','depth','nodes','leaves','leaf_occupancy_mean','leaf_occupancy_median','leaf_fraction_one','leaf_fraction_le_five'])
    frame('MAGIC components',read(output/'magic_components.csv'),read(ROOT/'experiments/analysis/block7-magic-subsampling-v1/subsample_difficulty_components.csv'),['sample_id'],['sample_size','mean_macro_f1','variability','error','difficulty_score'])
    result=dict(passed=True,comparisons=checks,tolerance='rtol=2e-12, atol=2e-14',training_runs=0)
    (output/'validation.json').write_text(json.dumps(result,indent=2));print(f'Passed {len(checks)} numerical comparisons')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);main(p.parse_args().output)
