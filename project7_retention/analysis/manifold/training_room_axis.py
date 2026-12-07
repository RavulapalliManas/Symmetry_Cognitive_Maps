"""Track the same population and held-out room contrast at every saved update."""
import csv,sys,re,hashlib
from pathlib import Path
import numpy as np
import torch
import rh
from pose_atlas import bank,inputs,REPEATS
from project7_retention.analysis.symmetry_part1 import load_network

def run(row,w,poses,st,ac,out):
    parent=Path(row['checkpoint']).parent
    files=sorted((int(f.stem[5:]),f) for f in parent.glob('ckpt_*.pt') if f.stem[5:].isdigit())
    use=(np.arange(len(poses))[:,None]*REPEATS+np.array([0,7])).ravel()
    target=np.repeat(poses,2)
    silent=[(np.full(len(use),s),a) for s,a in [(79,0),(78,2),(74,2)]]
    silent+=list(zip(st[:,use],ac[:,use]))+[(target,3)]
    p=target.copy()
    for _ in range(16):
        p=w.nxt[1,p];silent.append((p,1))
    xs=[]
    for s,a in silent:
        x=inputs(w,s,a)
        assert torch.equal(x,inputs(w,w.perm[s],a))
        xs.append(x.repeat(2,1))
    gaps=[];reports=[]; hashes=[]
    for t,f in files:
        hashes.append(hashlib.sha256(f.read_bytes()).hexdigest())
        core,_=load_network(parent,t)
        step,_=rh.fns(core)
        head=torch.load(f,map_location='cpu',weights_only=False).get('room_readout') if float(row['room_weight']) else None
        cue=inputs(w,np.array([76,w.perm[76]]),3)
        h=torch.zeros(2,500)
        for _ in range(8):h=step(cue,h)
        h=h.repeat_interleave(len(use),0)
        cg=[]; rp=[]
        for k,x in enumerate(xs,1):
            h=step(x,h)
            if k in (20,36):
                z=h.reshape(2,len(poses),2,500)
                cg.append((z[1]-z[0]).numpy())
                if head:
                    y=torch.nn.functional.linear(z,head['weight'],head['bias'])
                    rp.append((y[...,1]-y[...,0]).numpy())
                if t in (0,2000,80000):
                    # Native recurrent sequence, from zero, for one paired trial.
                    tr=torch.cat([cue[:,None].expand(2,8,-1),torch.stack([v[[0,len(use)]] for v in xs[:k]],1)],1)
                    native=core._forward_main_trajectory(tr[:,:,:147],tr[:,:,147:],state=torch.zeros(2,500))
                    assert (native[:,-1]-z[:,0,0]).abs().max()<6e-5
        gaps.append(cg);reports.append(rp)
    assert len(files)==24 and hashes[-1]==row['checkpoint_sha256']
    np.savez_compressed(out/(row['run']+'.npz'),step=[x[0] for x in files],sha=hashes,contrast=gaps,logits=reports,xyz=w.world.pose[poses])

if __name__=='__main__':
    index,out,weight=sys.argv[1:]
    out=Path(out);out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    w=rh.W();poses,s,a=bank(w)
    with torch.inference_mode(),open(index) as f:
        for row in csv.DictReader(f):
            if row['door_lag']=='door_gt50' and int(row['hidden'])==500 and float(row['room_weight'])==float(weight):
                run(row,w,poses,s,a,out)
