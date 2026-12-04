from pathlib import Path
import re,json,hashlib,platform,difflib
import pandas as pd,numpy as np
R=Path.cwd();O=R/'experiments/analysis/blocks3-4-corrective-audit';B=R/'experiments/analysis/block3-optimal-tree-statistics';S=R/'experiments/analysis/block4-stability-selection';P=R/'experiments/analysis/block3-five-seed-v1'
read=lambda p:pd.read_csv(p,float_precision='round_trip')
t=(R/'experiments/manuscript-v4.tex').read_text(encoding='utf-8');before=(O/'manuscript-before.tex').read_text(encoding='utf-8');audit=[]
def table(txt,label):
 pos=txt.index('\\label{'+label+'}');return txt[pos:txt.index('\\end{table}',pos)]
def clean(s):return re.sub(r'\\revised\{([^{}]*)\}',r'\1',s).replace('$','').strip()
def record(loc,old,value,digits=4,new=None):
 expected=f'{value:.{digits}f}';new=old if new is None else new
 assert abs(float(new)-float(expected))<1e-12,(loc,new,expected)
 audit.append(dict(location=loc,previous_display=old,full_precision=format(value,'.17g'),expected_display=expected,current_display=new,status='corrected' if old!=new else 'verified',correction=f'{old} -> {new}' if old!=new else 'none'))
d=read(B/'dataset_gains.csv');desc=read(O/'optimal_descriptive.csv');prior=read(B/'descriptive_statistics.csv')
cols=['n','solver_mean','cart_mean','mean','median','sd','minimum','maximum'];keys=['solver','labels','stratum']
np.testing.assert_allclose(desc.set_index(keys).sort_index()[cols],prior.set_index(keys).sort_index()[cols],rtol=1e-13,atol=1e-15)
lo=read(O/'leave_one_out.csv');old=read(B/'leave_one_out.csv').rename(columns={'removed_dataset':'dataset','leave_one_out_statistic':'contrast'});np.testing.assert_allclose(lo.set_index(['solver','dataset']).sort_index().contrast,old.set_index(['solver','dataset']).sort_index().contrast,atol=1e-15)
for line in table(t,'tab:additional_tree_strata').splitlines():
 if not line.startswith('\\revised{MurTree}') and not line.startswith('\\revised{Quant-BnB}'):continue
 cells=[clean(c.replace('\\\\','')) for c in line.split('&')];solver={'MurTree':'murtree','Quant-BnB':'quant_bnb'}[cells[0]];row=desc.query('solver==@solver and labels=="U" and stratum==@cells[1].lower()') if False else desc[(desc.solver==solver)&(desc.labels=='U')&(desc.stratum==cells[1].lower())].iloc[0]
 for col,shown in zip(['n','solver_mean','cart_mean','mean','median','sd'],cells[2:]):record('Table 11 '+solver+' '+cells[1]+' '+col,shown,row[col],0 if col=='n' else 4)
u=read(P/'unified_seed42.csv').set_index('dataset');f=read(P/'five_seed_primary.csv').set_index('dataset')
names={ds:ds.replace('_',' ').title() for ds in u.index};names.update(banknote='Banknote Authentication',tic_tac_toe='Tic-Tac-Toe',car='Car Evaluation',wine_red='Wine Quality Red');inverse={v:k for k,v in names.items()}
for line in table(t,'tab:optimal_dataset_deltas').splitlines():
 cells=[clean(c.replace('\\\\','')) for c in line.split('&')]
 if cells[0] not in inverse:continue
 ds=inverse[cells[0]];assert cells[1].lower()==u.loc[ds,'stratum']
 for solver,shown in zip(['murtree','quant_bnb'],cells[2:]):record('Table A5 '+ds+' '+solver,shown,d[(d.dataset==ds)&(d.solver==solver)].gain.item())
assert len(audit)==70
record('5.3.2 minimum gain','-0.0283',d.gain.min(),new='-0.0282');record('5.3.2 maximum gain','0.0729',d.gain.max())
tests=read(O/'permutation_validation.csv')
for row in tests.itertuples():
 for col,shown in zip(['statistic','p_one','p_two'],(['0.0146','0.1311','0.2646'] if row.solver=='murtree' else ['0.0121','0.1416','0.2826'])):record('5.3.2 '+row.solver+' '+col,shown,getattr(row,col))
 vals=lo[lo.solver==row.solver].contrast
 for col,val,shown in [('minimum',vals.min(),'0.0096' if row.solver=='murtree' else '0.0083'),('maximum',vals.max(),'0.0192' if row.solver=='murtree' else '0.0167')]:record('5.3.2 leave-one-out '+row.solver+' '+col,shown,val)
for solver,vals in [('murtree',['0.0270','0.0168']),('quant_bnb',['0.0201','0.0151'])]:
 for st,shown in zip(['intermediate','hard'],vals):record('5.3.2 F '+solver+' '+st,shown,desc[(desc.solver==solver)&(desc.labels=='F')&(desc.stratum==st)]['mean'].item())
# All 17 dataset counts in both manuscript tables and independently reconstructed outputs.
wc=read(O/'weight_counts.csv').pivot(index='dataset',columns='reference',values='match');sc=read(O/'seed_counts.csv').set_index('dataset')['match'];ss=read(S/'stability_summary.csv').set_index('dataset')
for ref in ['U','F']:assert (wc[ref]==ss.loc[wc.index,ref+'_weight_count']).all()
assert (sc==ss.loc[sc.index,'seed_count_U']).all()
for label,ref in [('table:difficulty_ranking','U'),('tab:seed_weight_label_stability','F')]:
 count=0
 for line in table(t,label).splitlines():
  cells=[clean(c.replace('\\\\','')) for c in line.split('&')]
  if cells[0] not in inverse:continue
  ds=inverse[cells[0]];assert cells[-2]==f'{sc[ds]}/5' and cells[-1]==f'{wc.loc[ds,ref]}/5';count+=1
 assert count==17
wc.join(sc.rename('seed_U')).join(ss[['H_weight_count']]).to_csv(O/'dataset_stability_validation.csv')
# Reconstruct F from the within-seed statistics, never pooled fold SDs.
m=read(P/'seed_model_statistics.csv');assert set(m['count'])=={15};assert m.groupby(['dataset','model']).size().eq(5).all()
a=m.groupby(['dataset','model'])[['mean_f1','sd_f1']].mean().groupby('dataset').mean();np.testing.assert_allclose(a.mean_f1,f.loc[a.index,'mean_macro_f1'],atol=1e-14);np.testing.assert_allclose(a.sd_f1,f.loc[a.index,'variability'],atol=1e-14)
changed=u[u.stratum!=f.loc[u.index,'stratum']].index.tolist();assert set(changed)=={'sonar','parkinsons'}
# Old numerical export integrity, without repeating the raw prediction/fit audit.
checks=[]
for directory in [P,R/'experiments/analysis/block8-scientific-v1']:
 manifest=json.loads((directory/'published_checksums.json').read_text())['files']
 for name,sha in manifest.items():
  file=directory/name;ok=hashlib.sha256(file.read_bytes()).hexdigest()==sha;assert ok,str(file);checks.append(dict(path=str(file.relative_to(R)),sha256=sha,verified=ok))
# Source records are checked against the earlier audit, without reopening the 38,250 fit artifacts.
v=json.loads((B/'validation.json').read_text());n=0
for name,sha in v['source_record_sha256'].items():
 assert hashlib.sha256((R/name).read_bytes()).hexdigest()==sha,name;n+=1
# Runtime summaries use saved dataset means and full precision process maxima.
perf=read(R/'experiments/analysis/block8-scientific-v1/dataset_performance.csv');rt=read(R/'experiments/analysis/block8-scientific-v1/runtime_summary.csv').set_index('model')
for st,shown in zip(['easy','intermediate','hard'],['13.865','13.521','9.364']):record('5.3.2 Quant-BnB wall '+st,shown,perf[(perf.model=='quant_bnb')&(perf.stratum_H==st)].mean_wall_seconds.mean(),3)
record('5.3.2 Semeion wall','32.969',perf[(perf.model=='quant_bnb')&(perf.dataset=='semeion')].mean_wall_seconds.item(),3)
for solver,wall,mem in [('murtree','0.629','9.64'),('quant_bnb','43.427','487.16')]:
 record('5.3.2 max wall '+solver,wall,rt.loc[solver,'wall_max'],3);record('5.3.2 max memory '+solver,mem,rt.loc[solver,'peak_job_memory_bytes']/2**20,2)
# Preserve the complete cross-model section and canonical numerical table.
start=r'\label{sec:cross_model_validation}';end=r'\label{sec:CrossDatasetImplications}'
assert t[t.index(start):t.index(end)]==before[before.index(start):before.index(end)]
assert table(t,'table:difficulty_ranking')==table(before,'table:difficulty_ranking')
assert re.findall(r'\\label\{([^}]+)\}',t)==re.findall(r'\\label\{([^}]+)\}',before)
for text in [before,t]:
 stripped=re.sub(r'(?<!\\)%[^\n]*','',text);stack=[]
 for match in re.finditer(r'(?<!\\)[{}]',stripped):
  if match.group()=='{':stack.append(match.start())
  else:assert stack;stack.pop()
 assert not stack
 assert sorted(re.findall(r'\\begin\{([^}]+)\}',stripped))==sorted(re.findall(r'\\end\{([^}]+)\}',stripped))
assert 'Block 3 analysis artifacts' not in t and 'Individual effects span -0.0283' not in t
pd.DataFrame(audit).to_csv(O/'numerical_consistency_audit.csv',index=False)
(O/'manuscript_changes.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),t.splitlines(True),fromfile='before',tofile='after')),encoding='utf-8')
(O/'integrity_checks.json').write_text(json.dumps(dict(saved_export_checks=checks,unchanged_source_records=n),indent=2))
(O/'final_validation.json').write_text(json.dumps(dict(numerical_display_checks=len(audit),dataset_gains=34,table11_cells=36,tableA5_cells=34,stability_table_datasets_each=17,F_components_verified=True,U_F_stratum_changes=changed,cross_model_section_unchanged=True,canonical_table_unchanged=True,labels_preserved=True,braces_balanced=True,environments_balanced=True,latex_compiled=False,training_runs=0,analysis_python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),indent=2))
print('All checks passed;',len(audit),'displayed values;',n,'source record hashes.')
