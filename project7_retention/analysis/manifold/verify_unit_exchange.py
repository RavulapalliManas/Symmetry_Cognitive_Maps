"""Independent trajectory-API check of ranked exchanges at two held-out poses per network."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
import rh
from cue_trace import load
index,folder,results=map(Path,sys.argv[1:])
w=rh.W()
torch.set_num_threads(2)
with results.open() as f:
    lookup={(r['run'],int(r['direction']),int(r['pose'])):float(r['relative_distance'])
            for r in csv.DictReader(f) if r['method']=='ranked' and r['count']=='25'}
errors=[]
with torch.inference_mode(),index.open() as f:
    for row in csv.DictReader(f):
        if row['door_lag']!='door_gt50' or int(row['hidden'])!=500 or float(row['room_weight'])!=1:continue
        core,_=load(row)
        d=np.load(folder/(row['run']+'.npz'))
        h=d['charts'][-1]; poses=d['pose']; parity=w.world.pose[poses,:2].sum(1)%2
        for i in (3,76):
            score=np.mean(h[0,parity!=parity[i],0]-h[1,parity!=parity[i],0],axis=0)
            units=np.argsort(score**2)[-25:]
            a,b=h[:2,i,1]
            ab=a.copy();ab[units]=b[units]
            ba=b.copy();ba[units]=a[units]
            initial=torch.tensor(np.stack([a,b,ab,ba]))
            p=poses[i]; seq=[]
            for t in range(32):
                p=w.nxt[1,p];seq.append(p)
            st=np.tile(seq,(4,1))
            z=core._forward_main_trajectory(torch.from_numpy(w.view[st]),torch.from_numpy(w.act(st,np.zeros_like(st))),state=initial)[:,-1].numpy()
            for j in (0,1):
                ratio=np.linalg.norm(z[2+j]-z[1-j])/np.linalg.norm(z[0]-z[1])
                errors.append(abs(ratio-lookup[row['run'],j,p]))
assert max(errors)<1e-4
print(len(errors),'native reconstructions, maximum error',max(errors))
