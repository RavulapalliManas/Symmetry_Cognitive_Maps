"""Reconstruct network-level readouts of recurrent feedback interventions."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys

base=Path(sys.argv[1])
rows=[]
for file in sorted((base/'feedback').glob('*.npz')):
    _,_,_,seed,epoch=file.stem.split('_')
    with np.load(file) as d:
        for key in d.files:
            if not key.endswith('_labels'):continue
            tag,t=key[:-7].rsplit('_',1)
            def arr(k):return d[f'{tag}_{t}_{k}'].astype(float)
            labels=arr('labels');gap=arr('refgap')
            rows.append(dict(seed=int(seed[1:]),epoch=int(epoch),drive=tag,time=int(t),
                             both=((labels[0]==0)&(labels[1]==1)).mean(),
                             gap_ratio=np.sqrt((arr('distance')**2).mean()/(gap**2).mean()),
                             error_ratio=np.sqrt((arr('error')**2).mean()/(gap**2).mean()),
                             spread=np.sqrt(arr('spread').mean()), motion=np.sqrt((arr('motion')**2).mean()),
                             mse=arr('mse').mean()))
assert len(set(r['seed'] for r in rows))==5 and len(rows)==240
pd.DataFrame(rows).to_csv(base/'feedback_summary.csv',index=False)
extra=[]
for file in sorted((base/'feedback_readout').glob('*.npz')):
    with np.load(file) as d:
        for tag in ('native','remove_room','remove_report','room_sham','report_sham'):
            for t in (0,1,4,16,32):
                a,b=d[f'{tag}_{t}']
                extra.append(dict(seed=int(file.stem[-2:]),tag=tag,time=t,both=((a<0)&(b>0)).mean(),
                                  logit_gap=(b-a).mean(),edit_norm=d[tag+'_edit'].mean(),
                                  cosine=d['cosine'].mean()))
assert len(extra)==125
pd.DataFrame(extra).to_csv(base/'feedback_readout.csv',index=False)
feasible=[]
for file in sorted((base/'feedback_feasible').glob('*.npz')):
    with np.load(file) as d:
        for tag in ('native','remove_room','remove_report','room_sham','report_sham'):
            assert d[tag+'_negative'].max()==0
            for t in (0,1,4,16,32):
                a,b=d[f'{tag}_{t}']
                feasible.append(dict(width=int(file.stem.split('_')[1][1:]),seed=int(file.stem[-2:]),
                                     tag=tag,time=t,both=((a<0)&(b>0)).mean(),
                                     accuracy=((a<0).mean()+(b>0).mean())/2,logit_gap=(b-a).mean(),
                                     edit_norm=d[tag+'_edit'].mean()))
        assert np.abs(d['native_0']-d['remove_room_0']).max()<1e-4
assert len(feasible)==250
pd.DataFrame(feasible).to_csv(base/'feedback_feasible.csv',index=False)
