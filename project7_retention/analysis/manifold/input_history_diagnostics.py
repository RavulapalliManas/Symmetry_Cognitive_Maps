"""Summarize dose, common-suffix and forecast outcomes within each network."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

base=Path(sys.argv[1])
rows=[]
for file in sorted((base/'input_dose_suffix').glob('*.npz')):
    with np.load(file) as d, np.load(base/'input_dose'/file.name) as first:
        for dose in (0,25,50,75,100):
            src=np.stack([d[f'source{r}_{dose}'] for r in (0,1)])
            tgt=np.stack([d[f'target{r}_{dose}'] for r in (0,1)])
            err=np.stack([d[f'error{r}_{dose}'] for r in (0,1)])
            den=np.stack([d[f'den{r}'] for r in (0,1)])
            np.testing.assert_allclose(tgt[:,:,:4],np.stack([first[f'target{r}_{dose}'] for r in (0,1)]),atol=2e-5)
            for k,t in enumerate((0,4,8,16,32,64)):
                switch=((tgt[:,0,k]<.1)&(src[:,1,k]<.1))|((tgt[:,1,k]<.1)&(src[:,0,k]<.1))
                rows.append(dict(seed=int(file.stem[-2:]),dose=dose,time=t,target_near=(tgt[:,:,k]<.1).mean(),
                                 source_near=(src[:,:,k]<.1).mean(),rel_dist=np.median(tgt[:,:,k]),
                                 switch_count=switch.sum(),switch_n=switch.size,
                                 order_rec=1-err[:,k].sum()/den[:,k].sum() if den[:,k].sum() else np.nan))
assert len(rows)==150
pd.DataFrame(rows).to_csv(base/'input_dose.csv',index=False)
rows=[]
for file in sorted((base/'input_place_forecast').glob('*.npz')):
    with np.load(file) as d:
        mse,bad=d['mse'],d['bad']
        for room in (0,1):
            for flag in (True,False):
                ids=bad[room]==flag
                for twin in (False,True):
                    err=mse[1-room if twin else room,ids]
                    early,late=err.mean((0,1)) if ids.any() else (np.nan,np.nan)
                    rows.append(dict(seed=int(file.stem[-2:]),source_room=room,flag=flag,score_twin=twin,
                                     nposes=ids.sum(),early=early,late=late,change=late-early))
assert len(rows)==40
pd.DataFrame(rows).to_csv(base/'input_place_forecast.csv',index=False)
