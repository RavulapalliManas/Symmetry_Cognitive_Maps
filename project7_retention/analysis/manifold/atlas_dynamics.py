"""Time-resolved paired trajectories, initialization control, and chord trajectories."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import bank, inputs, REPEATS, run
from project7_retention.analysis.symmetry_part1 import load_network


def timecourse(w, core, poses, states, actions):
    step,_ = rh.fns(core)
    init = torch.zeros(2,core.rnn.cell.hidden_size)
    poles = np.array([76,w.perm[76]])
    for _ in range(8):
        init = step(inputs(w,poles,3),init)
    n=states.shape[1]
    h=init[:,None].expand(2,n,-1).contiguous()
    target=np.repeat(poses,REPEATS)
    sq=[]
    sequence=[(np.full(n,s),np.full(n,a)) for s,a in ((79,0),(78,2),(74,2))]
    sequence+=list(zip(states,actions))+[(target,3)]*33
    for t in range(len(sequence)+1):
        sq.append((h[0]-h[1]).square().sum(-1).numpy())
        if t==len(sequence):
            break
        s,a=sequence[t]
        x=inputs(w,s,a)
        assert torch.equal(x,inputs(w,w.perm[s],a))
        h=step(x.repeat(2,1),h.flatten(0,1)).reshape(2,n,-1)
    return np.stack(sq)


def chords(w, core, model_path, atlas, poses):
    step,_ = rh.fns(core)
    readout=torch.load(model_path,map_location="cpu",weights_only=False)["room_readout"]
    means=torch.from_numpy(np.load(atlas)["centers"][0]).mean(0)
    frac=torch.linspace(0,1,9)[:,None,None]
    start=(1-frac)*means[0]+frac*means[1]
    coords,gaps,heights,logits=[],[],[],[]
    times=(0,1,4,8,16,32,64,128,256)
    for turn in (False,True):
        h=start.clone()
        s=poses.copy()
        for t in range(257):
            if t in times:
                vec=h[-1]-h[0]
                d2=vec.square().sum(-1)
                z=h-h[0]
                coord=(z*vec).sum(-1)/d2.clamp_min(1e-16)
                off=z-coord[...,None]*vec
                coords.append(coord.numpy())
                gaps.append(d2.sqrt().numpy())
                heights.append(off.norm(dim=-1).numpy())
                logits.append((torch.nn.functional.linear(h,readout["weight"],readout["bias"]) @ torch.tensor([-1.,1.])).numpy())
            if t<256:
                if turn:
                    s=w.nxt[1,s]
                x=inputs(w,s,1 if turn else 3)
                h=step(x.repeat(9,1),h.flatten(0,1)).reshape_as(h)
    return dict(times=times,frac=frac[:,0,0].numpy(),coord=coords,gap=gaps,height=heights,logit=logits)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=Path)
    p.add_argument("atlas",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("width",type=int)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    w=rh.W()
    poses,states,actions=bank(w)
    with torch.inference_mode(),args.index.open() as f:
        for row in csv.DictReader(f):
            if row["door_lag"]!="door_gt50" or int(row["hidden"])!=args.width:
                continue
            path=Path(row["checkpoint"])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row["checkpoint_sha256"]
            model,_=load_network(path.parent,80000)
            data=dict(squared_delta=timecourse(w,model,poses,states,actions),sha=row["checkpoint_sha256"])
            if args.width==500 and float(row["room_weight"])==1:
                data.update(chords(w,model,path,args.atlas/(row["run"]+".npz"),poses))
            with (args.out/(row["run"]+".npz")).open("xb") as g:
                np.savez_compressed(g,**data)
            print(row["run"],flush=True)
