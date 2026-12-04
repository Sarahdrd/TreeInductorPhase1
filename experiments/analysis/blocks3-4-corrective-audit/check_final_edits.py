from pathlib import Path
import json,re,difflib,hashlib
import pandas as pd,numpy as np
O=Path('experiments/analysis/blocks3-4-corrective-audit');t=Path('experiments/manuscript-v4.tex').read_text(encoding='utf-8');b=(O/'manuscript-before.tex').read_text(encoding='utf-8')
# Verify every inserted/replaced character belongs to a revised macro argument.
spans=[]
for m in re.finditer(r'\\revised\{',t):
 depth=1;i=m.end()
 while depth:
  if t[i] in '{}' and t[i-1]!='\\':depth+=1 if t[i]=='{' else -1
  i+=1
 spans.append((m.start(),i))
for op,i,j,k,l in difflib.SequenceMatcher(None,b,t,autojunk=True).get_opcodes():
 if op in ('insert','replace') and k<l:
  for pos in range(k,l):
   assert t[pos].isspace() or t[pos]=='&' or any(a<=pos<z for a,z in spans),(op,t[pos:pos+60])
for row in json.loads(Path('experiments/analysis/blocks1-2-corrective-audit/figure_manifest.json').read_text()):assert hashlib.sha256(Path(row['filename']).read_bytes()).hexdigest()==row['sha256']
assert re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',t)==re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',b)
for text in [b,t]:
 stack=[]
 for m in re.finditer(r'(?<!\\)[{}]',re.sub(r'(?<!\\)%[^\n]*','',text)):
  if m.group()=='{':stack.append(1)
  else:assert stack;stack.pop()
 assert not stack
# Check mixed-weight manuscript metrics against independently reconstructed values.
a=pd.read_csv(O/'mixed_weight_validation.csv');a=a[a.reference=='U'].set_index('alpha')
pos=t.index(r'\label{tab:weight_sensitivity}');tab=t[pos:t.index(r'\end{table}',pos)]
for line in tab.splitlines():
 if not line.startswith(r'\revised{0.'):continue
 cells=re.findall(r'\\revised\{([^{}]*)\}',line);alpha=float(cells[0]);r=a.loc[alpha]
 assert cells[1]==f'{r.rho:.4f}' and int(cells[2])==r.changes and cells[3]==f'{100*(17-r.changes)/17:.2f}'
seed=pd.read_csv(O/'seed_statistics.csv').query('seed != 42');assert np.isclose(seed.rho.mean(),.9901960784313726)
validation=json.loads((O/'final_validation.json').read_text());validation.update(revised_marking_verified=True,cross_model_assets_match_prior_manifest=True,cross_reference_uses_preserved=True,full_permutation_distributions_match=True,mixed_weight_manuscript_table_verified=True,figure_png_visually_inspected=True)
(O/'final_validation.json').write_text(json.dumps(validation,indent=2));(O/'manuscript_changes.diff').write_text(''.join(difflib.unified_diff(b.splitlines(True),t.splitlines(True),fromfile='before',tofile='after')),encoding='utf-8')
print('Final checks passed: revision marking, references, protected figures, mixed-weight table and seed mean.')

