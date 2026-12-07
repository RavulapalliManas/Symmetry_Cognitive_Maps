"""Replay equal-content sensory cycles, crossed channels, and a common suffix."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import bank, inputs, REPEATS
from project7_retention.analysis.symmetry_part1 import load_network

EPOCHS = (0, 2000, 19356, 31063, 49850, 80000)
KEY = 20261125271


def stimulus(w, target):
    def cycle(action):
        state = target
        stream = []
        for _ in range(4):
            state = w.nxt[action, state]
            x = inputs(w, state, action)
            assert torch.equal(x, inputs(w, w.perm[state], action))
            stream.append(x)
        assert np.array_equal(target, state)
        return stream
    right, left = cycle(1), cycle(0)
    fixed = inputs(w, target, 3)
    assert all(torch.equal(right[j], left[i]) for i,j in enumerate((2,1,0,3)))
    assert torch.equal(right[-1], fixed)
    vision = [torch.cat((x[:, :147], fixed[:, 147:]), 1) for x in right]
    heading = [torch.cat((fixed[:, :147], x[:, 147:]), 1) for x in right]
    return dict(stay=[fixed]*4, right=right, left=left, vision=vision, heading=heading)


def replay(w, poses, states, actions, row, out, epochs):
    width = int(row['hidden'])
    parent = Path(row['checkpoint']).parent
    assert hashlib.sha256(Path(row['checkpoint']).read_bytes()).hexdigest() == row['checkpoint_sha256']
    picks = (np.arange(len(poses))[:, None]*REPEATS + [0,1,7,8]).ravel()
    target = np.repeat(poses, 4)
    cycles = stimulus(w, target)
    sequence = [(np.full(len(target), s), a) for s,a in ((79,0),(78,2),(74,2))]
    sequence += list(zip(states[:,picks], actions[:,picks])) + [(target,3)]
    xs = [inputs(w,s,a) for s,a in sequence]
    assert all(torch.equal(x, inputs(w,w.perm[s],a)) for x,(s,a) in zip(xs,sequence))
    cue = inputs(w,np.array([76,w.perm[76]]),3)
    dest = w.nxt[1,target]
    goals = torch.from_numpy(w.view[dest]).repeat(2,1)
    anchor_act = cycles['stay'][0][:,147:].repeat(2,1)
    query_act = inputs(w,dest,1)[:,147:].repeat(2,1)
    blind = torch.cat((torch.zeros_like(goals),query_act),1)
    for epoch in epochs:
        core,_ = load_network(parent, epoch)
        step,view = rh.fns(core)
        h = torch.zeros(2,width)
        for _ in range(8):
            h = step(cue,h)
        h = h.repeat_interleave(len(target),0)
        for x in xs:
            h = step(x.repeat(2,1),h)
        records = dict(xyz=w.world.pose[poses], poses=poses, goals=w.view[w.nxt[1,poses]],
                       views=w.view[poses], key=KEY, picks=picks,
                       sha=hashlib.sha256((parent/f'ckpt_{epoch}.pt').read_bytes()).hexdigest())
        def save(label, z):
            pred = view(step(blind,z))
            if label=='right16':
                subset = [0,len(target)]
                acts = torch.cat((anchor_act[subset,None],query_act[subset,None].repeat(1,5,1)),1)
                native = core._rollout_from_anchors(z[subset,None],acts,torch.tensor([0]))
                assert torch.allclose(pred[subset],native[:,1,0],atol=1e-5)
            for tag, vec in (('h',z),('forecast',pred)):
                records[label+'_'+tag] = vec.reshape(2,len(poses),2,2,-1).mean(3).numpy()
            records[label+'_mse'] = (pred-goals).square().mean(1).reshape(2,len(poses),4).numpy()
        save('arrival',h)
        for name,cycle in cycles.items():
            z = h
            stream = cycle*4 + (cycles['right']*4 if name in ('right','left') else [])
            for k,x in enumerate(stream,1):
                z = step(x.repeat(2,1),z)
                if k in (4,16,20,32):
                    save(name+str(k),z)
                if k==16 and name in ('right','left'):
                    sub = [0,len(target)]
                    seq = torch.stack([cue]*8+[v[:1].expand(2,-1) for v in xs+stream[:k]],1)
                    native = core._forward_main_trajectory(seq[:,:,:147],seq[:,:,147:],state=torch.zeros(2,width))
                    assert (native[:,-1]-z[sub]).abs().max()<8e-5
        np.savez(out/f"{row['run']}_{epoch}.npz", **records)
    print(row['run'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('weight',type=int)
    parser.add_argument('--width',type=int,default=500)
    parser.add_argument('--epochs',type=int,nargs='+',default=EPOCHS)
    parser.add_argument('--key',type=int,default=KEY)
    args=parser.parse_args()
    KEY=args.key
    torch.set_num_threads(2)
    w=rh.W()
    poses,states,actions=bank(w,key=KEY)
    out=Path(f'input_history_{args.width}_{KEY}')
    out.mkdir(exist_ok=True)
    with open('m7_door_width.csv') as f, torch.inference_mode():
        for row in csv.DictReader(f):
            if (row['door_lag']=='door_gt50' and int(row['hidden'])==args.width
                    and float(row['room_weight'])==args.weight):
                replay(w,poses,states,actions,row,out,args.epochs)
