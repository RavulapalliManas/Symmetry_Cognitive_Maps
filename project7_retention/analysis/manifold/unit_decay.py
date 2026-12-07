"""Track the direction and distribution of the activity difference during forgetting."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
import rh
from pose_atlas import bank,inputs,REPEATS
from project7_retention.analysis.symmetry_part1 import load_network

index,ref,out=map(Path,sys.argv[1:])
torch.set_num_threads(3)
w=rh.W()
poses,ss,aa=bank(w)
n=ss.shape[1]
sequence=[(np.full(n,p),a) for p,a in [(79,0),(78,2),(74,2)]]+list(zip(ss,aa))+[(np.repeat(poses,REPEATS),3)]
with torch.inference_mode(),index.open() as f,out.open('x') as dest:
    writer=csv.writer(dest);writer.writerow('run step rms_fraction cue_projection cue_top25'.split())
    for r in csv.DictReader(f):
        if int(r['hidden'])!=500 or r['door_lag']!='door_gt50':continue
        core,_=load_network(Path(r['checkpoint']).parent,80000)
        step,_=rh.fns(core)
        h=torch.zeros(2,500)
        for _ in range(8):
            h=step(inputs(w,np.array([76,w.perm[76]]),3),h)
        cue=h[0]-h[1];axis=cue/cue.norm()
        ix=cue.abs().topk(25).indices
        h=h[:,None].expand(2,n,500).contiguous()
        raw=np.load(ref/(r['run']+'.npz'))['squared_delta']
        for t in range(len(sequence)+1):
            delta=h[0]-h[1]
            power=delta.square().sum(1)
            assert np.allclose(power.numpy(),raw[t],rtol=5e-4,atol=1e-7)
            writer.writerow((r['run'],t,float(power.mean().sqrt()/cue.norm()),
                             float((delta@axis).square().mean()/power.mean()),
                             float(delta[:,ix].square().sum(1).mean()/power.mean())))
            if t<len(sequence):
                s,a=sequence[t]
                x=inputs(w,s,a);assert torch.equal(x,inputs(w,w.perm[s],a))
                h=step(x.repeat(2,1),h.flatten(0,1)).reshape(2,n,500)
