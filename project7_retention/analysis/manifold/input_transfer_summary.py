"""Pool squared errors across directions, cells and walks within each trained network."""
import csv
import sys
from pathlib import Path

import numpy as np

base=Path(sys.argv[1])
rows=[]
for f in sorted((base/'input_transfer').glob('*.npz')):
    _,width,_,seed,epoch=f.stem.split('_')
    with np.load(f) as d:
        for target in ('state','view'):
            den=np.stack([d[f'{r}_{target}_den'] for r in range(2)])
            row=dict(width=int(width[1:]),seed=int(seed[1:]),step=int(epoch),readout=target,
                     target_rms=np.sqrt(den.mean()), negative_fraction=np.mean([d[f'{r}_transfer_negative'] for r in range(2)]))
            assert den.mean()>1e-10
            for edit in ('transfer','permuted','clipped'):
                err=np.stack([d[f'{r}_{edit}_{target}_err'] for r in range(2)])
                row[edit]=1-err.sum()/den.sum()
            rows.append(row)
assert len(rows)==40
with (base/'input_transfer.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]); wr.writeheader(); wr.writerows(rows)
