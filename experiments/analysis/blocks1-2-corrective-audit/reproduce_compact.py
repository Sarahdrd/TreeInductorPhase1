from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
root=Path(__file__).parent
x=pd.read_csv(root/'compact_cross_model_inputs.csv',float_precision='round_trip')
for family,a in x.groupby('family'):
 e=1-a['mean'];v=a.sd
 a=a.assign(recomputed=.7*(e-e.min())/(e.max()-e.min())+.3*(v-v.min())/(v.max()-v.min())).sort_values(['recomputed','mean','sd','dataset'],ascending=[True,False,True,True])
 ranks=np.arange(1,len(a)+1);n=len(a);rho=1-6*np.sum((ranks-a.canonical_rank.to_numpy())**2)/(n*(n*n-1))
 p=2*t.sf(abs(rho*np.sqrt((n-2)/(1-rho*rho))),n-2)
 print(family,repr(rho),repr(p))
