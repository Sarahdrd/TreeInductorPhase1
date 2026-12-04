"""Plots of reconstructed inputs; approved assets are never overwritten."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS={'easy':'#009E73','intermediate':'#E69F00','hard':'#0072B2'}
def generate(out,U,seed,cross,group,corr,reg,magic,tree):
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,8));seeds=[7,21,42,84,123]
    for r in U.sort_values('rank').itertuples():
        y=seed[seed.dataset==r.dataset].set_index('seed').loc[seeds,'rank'];ax.plot(range(5),y,color=COLORS[r.stratum],marker='o',ms=3,lw=1)
        ax.annotate(r.dataset.replace('_',' ').title(),xy=(4,int(y.iloc[-1])),xytext=(5.2,r.rank),va='center',fontsize=9,color=COLORS[r.stratum],arrowprops=dict(arrowstyle='-',lw=.5,color=COLORS[r.stratum]))
    ax.set(ylim=(17.6,.4),xlim=(-.2,7.8),ylabel='Difficulty rank (1 = easiest)',xlabel='Partition seed (discrete settings)');ax.set_xticks(range(5),['7','21','42 (U)','84','123']);ax.set_yticks(range(1,18));ax.axvline(2,color='black',ls=':',lw=.8)
    for y in [6.5,12.5]:ax.axhline(y,color='gray',ls='--',lw=.8)
    save(fig,'seed_trajectories')
    families=['Decision Tree','Logistic Regression','SVM-RBF','RIPPER'];rank=U.set_index('dataset')['rank']
    fig,ax=plt.subplots(figsize=(8,6))
    for fam in families:
        z=cross[cross.family==fam];r=corr.set_index('family').loc[fam];ax.scatter(z.dataset.map(rank),z['rank'],label=f'{fam}: rho={r.rho:.3f}, p={r.p_asymptotic:.3g}')
    ax.plot([1,17],[1,17],'k--');ax.set(xlabel='Canonical U rank',ylabel='Family difficulty rank');ax.legend();save(fig,'cross_model_ranks')
    heat=cross.pivot(index='dataset',columns='family',values='mean_macro_f1').loc[U.sort_values('rank').dataset,families];fig,ax=plt.subplots(figsize=(9,8));im=ax.imshow(heat,vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(4),families,rotation=15);ax.set_yticks(range(17),heat.index)
    for i in range(17):
        for j in range(4):ax.text(j,i,f'{heat.iloc[i,j]:.2f}',ha='center',va='center',color='white' if heat.iloc[i,j]<.5 else 'black')
    fig.colorbar(im,ax=ax,label='Mean macro-F1');save(fig,'cross_model_heatmap')
    fig,ax=plt.subplots(figsize=(9,5));strata=['easy','intermediate','hard']
    for i,fam in enumerate(families):
        z=group[group.family==fam].set_index('stratum_U').loc[strata];ax.bar(np.arange(3)+(i-1.5)*.2,z.mean_macro_f1,.2,label=fam,yerr=z.sd_across_datasets,capsize=3)
    ax.set_xticks(range(3),strata);ax.set_ylabel('Mean macro-F1 (SD across datasets)');ax.legend();save(fig,'cross_model_groups')
    fig,axes=plt.subplots(2,2,figsize=(10,8),sharey=True)
    for ax,(panel,z) in zip(axes.flat,reg.groupby('panel')):
        for i,st in enumerate(strata):
            vals=z[z.stratum_U==st].mean_delta;ax.scatter(np.full(len(vals),i),vals,color=COLORS[st]);ax.hlines(vals.median(),i-.25,i+.25,color='black')
        ax.axhline(0,color='gray',ls='--',lw=.8);ax.set_title(panel);ax.set_xticks(range(3),strata);ax.set_ylabel('Dataset mean paired macro-F1 change')
    save(fig,'regularization_strata')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,metric in zip(axes,['error','variability','difficulty_score']):
        for sample in sorted(magic.sample_id.str.extract(r'(s[0-9]+)')[0].unique()):
            z=magic[magic.sample_id.str.startswith(sample+'_')].sort_values('sample_size');ax.plot(z.sample_size,z[metric],alpha=.35,lw=.8)
        means=magic.groupby('sample_size')[metric].mean();ax.plot(means.index,means.values,color='black',marker='o');ax.set(xlabel='Sample size',ylabel=metric.replace('_',' '))
    save(fig,'magic_sensitivity')
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for ax,metric in zip(axes.flat,['f1_validation','generalization_gap','nodes','depth','leaf_occupancy_mean','leaf_fraction_one']):
        for i,st in enumerate(['easy','intermediate','hard']):
            vals=tree[tree.stratum==st][metric];ax.scatter(np.full(len(vals),i),vals,color=COLORS[st]);ax.hlines(vals.median(),i-.2,i+.2,color='black')
        ax.set_xticks(range(3),['easy','intermediate','hard']);ax.set_ylabel(metric.replace('_',' '))
    save(fig,'historical_tree_profiles')
