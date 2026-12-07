"""Score absolute errors per room; preserve disagreements that cancel in a signed group mean."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

base=Path('compass_transfer_'+sys.argv[1]);rows=[]
for file in sorted(base.glob('*.npz')):
    g,s,t,m=file.stem.split('_')
    with np.load(file) as d:
        for r in range(2):
            ix=d['room']==r
            y=d['truth'][:,ix].astype(float)
            native=d['pred'][0][:,ix].astype(float)
            shifted=d['pred'][1][::-1][:,ix].astype(float)
            change=(shifted-native)**2
            a=d['states'][0,ix].astype(float);b=d['states'][1,ix].astype(float)
            # Translation within each heading, estimated using separate maze cells.
            xyz=d['xyz'][ix];parity=xyz[:,:2].sum(1)%2;delta=b-a
            err=0.;den=(delta[:,0]*delta[:,1]).sum()
            for h in range(4):
                for k in (0,1):
                    mask=(xyz[:,2]==h)&(parity==k)
                    train=(xyz[:,2]==h)&(parity!=k)
                    e=delta[mask]-delta[train].mean(0)
                    err+=(e[:,0]*e[:,1]).sum()
            rows.append(dict(group=g,seed=s,epoch=t,world=m,room=r,n=ix.sum()*4,
                             native_mse=np.square(native-y).mean(),shift_mse=np.square(shifted-y).mean(),
                             shift_rms=np.sqrt(change.mean()),head_translation=1-err/den))
with open(base.name+'_errors.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
