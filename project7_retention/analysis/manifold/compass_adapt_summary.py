"""Reconstruct per-seed test errors and geometry from saved outputs of matched fine-tuning."""
from pathlib import Path
import csv
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

rows=[]
for file in sorted(Path('compass_adapt').glob('*.npz')):
    with np.load(file) as d:
        y=d['truth'].astype(float);keep=d['xyz'][:,:2].sum(1)%2==1
        xyz=d['xyz'][keep];r=d['rooms'][keep]
        for core in ['base','ctrl','aug']:
            for off in (0,1,2,3):
                h=d[f'{core}_0_h'];z=d[f'{core}_{off}_h']
                shape=np.mean([spearmanr(pdist(h[(r==k)&(xyz[:,2]==j)]),pdist(z[(r==k)&(xyz[:,2]==j)])).statistic
                               for k in (0,1) for j in range(4)])
                for tag in (['pred'] if core=='base' else ['pred','swap']):
                    pred=d[f'{core}_{off}_{tag}'].astype(float)
                    read=core if tag=='pred' else ('ctrl' if core=='aug' else 'aug')
                    rows.append(dict(seed=file.stem,core=core,read=read,offset=off,
                                     mse=((pred-y)**2).mean(),state_rms=np.sqrt(((z-h)**2).mean()),shape=shape))
assert len(rows)==100
with open('compass_adapt.csv','w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
