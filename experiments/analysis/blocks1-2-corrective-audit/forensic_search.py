from pathlib import Path
import os,re,json,subprocess,csv
R=Path.cwd();O=R/'experiments/analysis/blocks1-2-corrective-audit';pat=re.compile(r'0\.(?:939\d*|978\d*|938\d*|977\d*|950980\d*|955882\d*)');rows=[];files=[]
# Search ignored research artifacts as well as tracked sources; avoid dependencies and audit outputs.
for base,dirs,names in os.walk(R):
 dirs[:]=[x for x in dirs if x not in {'.git','.venv','node_modules','__pycache__','sources','build','HWs','blocks1-2-corrective-audit','artifacts','records','cache','cache_cross','fit_artifacts','official-depth2-v1','block7-magic-subsampling-v1','block7b-magic'}]
 for name in names:
  p=Path(base)/name
  if p.suffix.lower() not in {'.py','.ipynb','.csv','.json','.md','.tex','.txt','.log'}:continue
  if p.stat().st_size>25000000: continue
  files.append(str(p.relative_to(R)))
  try:txt=p.read_text(encoding='utf-8',errors='replace')
  except OSError:continue
  for i,line in enumerate(txt.splitlines(),1):
   matches=pat.findall(line)
   if not matches:continue
   context=line[:1200];kind='numeric data; relevance requires context'
   if any(x in line.lower() for x in ['rho','spearman','correlation','svm','ripper']):kind='correlation-related candidate'
   if p.suffix in {'.tex','.md'}:kind='narrative statement or report'
   rows.append([str(p.relative_to(R)),i,';'.join(matches[:15]),kind,context])
with (O/'forensic_occurrences.csv').open('w',encoding='utf-8',newline='') as out:
 w=csv.writer(out);w.writerow(['path','line','values','classification','context']);w.writerows(rows)
(O/'searched_files.json').write_text(json.dumps(files,indent=2))
# Search external original notebook including source and outputs.
p=Path('C:/Users/sarah/Downloads/Methodology_Only_Tree.ipynb');nb=json.loads(p.read_text(encoding='utf-8'));hits=[]
for i,c in enumerate(nb['cells']):
 for typ,txt in [('source',''.join(c['source'])),('outputs',json.dumps(c.get('outputs',[])))]:
  for m in pat.finditer(txt):hits.append(dict(cell=i,type=typ,value=m.group(),context=txt[max(0,m.start()-130):m.end()+180]))
(O/'original_notebook_hits.json').write_text(json.dumps(hits,indent=2));(O/'original_cross_model_cell18.py.txt').write_text(''.join(nb['cells'][18]['source']),encoding='utf-8')
def git(*args):return subprocess.run(['git',*args],capture_output=True,text=True,encoding='utf-8',errors='replace').stdout
(O/'git_branches.txt').write_text(git('branch','-a'));(O/'git_history_search.txt').write_text(git('log','--all','--format=%H %ad %s','--date=iso','-G','0\\.(939|978|938|977|950980|955882)','--','*.py','*.ipynb','*.csv','*.json','*.md','*.tex','*.txt','*.log'))
# Save historical diffs containing target literals (not just narrative current files).
(O/'git_target_diffs.txt').write_text(git('log','--all','-p','--format=%H %ad %s','--date=iso','-G','0\\.(939|978)','--','*.py','*.ipynb','*.csv','*.md','*.tex','*.txt','*.log'))
print('Searched',len(files),'files;',len(rows),'hit lines; original notebook hits',len(hits))
print('Correlation-related candidates outside manuscript/revision reports:')
for row in rows:
 if row[3]=='correlation-related candidate' and not any(x in row[0] for x in ['block2-cross','block1-canonical','block3-optimal','block4-stability','BLOCK_']):print(str(row[:4])[:350])
