from pathlib import Path
import re,json,hashlib
from pypdf import PdfReader
R=Path.cwd();O=R/'experiments/analysis/blocks1-2-corrective-audit';base=R/'experiments/analysis/block2-cross-model-consistency';names=['cross_model_difficulty_ranking_consistency','predictive_performance_difficulty_groups','cross_model_macro_f1_heatmap'];out=[]
for name in names:
 p=base/(name+'.pdf');reader=PdfReader(p);txt='\n'.join(page.extract_text() for page in reader.pages);(O/(name+'_pdf_text.txt')).write_text(txt,encoding='utf-8');out.append(dict(filename=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),action='preserved',source='Block 2 dataset_results.csv independently verified',pages=len(reader.pages)))
(O/'figure_manifest.json').write_text(json.dumps(out,indent=2));print((O/'cross_model_macro_f1_heatmap_pdf_text.txt').read_text())
