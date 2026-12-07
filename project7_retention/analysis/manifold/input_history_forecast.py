"""Forecast a matched real view at previously identified instability locations on fresh paths."""
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from scipy.spatial.distance import cdist
from pose_atlas import bank, inputs, REPEATS
from project7_retention.analysis.symmetry_part1 import load_network

KEY=20261125301


def flags(row):
    with np.load(Path('development_native')/(row['run']+'.npz')) as ref:
        xyz,z=ref['xyz'],ref['centers']
        bad=np.zeros((2,len(xyz)),bool)
        for r in (0,1):
            for heading in range(4):
                ids=np.flatnonzero(xyz[:,2]==heading)
                for fold in (0,1):
                    dm=cdist(z[r,ids,fold,1],z[r,ids,1-fold,0])
                    bad[r,ids]|=dm.argmin(1)!=np.arange(len(ids))
        return xyz,bad


def run(w,row,poses,states,actions):
    xyz,bad=flags(row)
    assert np.array_equal(xyz,w.world.pose[poses])
    core,_=load_network(Path(row['checkpoint']).parent,49850)
    step,read=rh.fns(core)
    poses_rep=np.repeat(poses,REPEATS)
    goal=torch.from_numpy(w.view[w.nxt[1,poses_rep]])
    mse=np.empty((2,len(poses_rep),2))
    for r in (0,1):
        twin=lambda pos: w.perm[pos] if r else pos
        for start in range(0,len(poses_rep),96):
            sl=slice(start,start+96);end=poses_rep[sl]
            seq=[(np.full(len(end),s),a) for s,a in [(76,3)]*8+[(79,0),(78,2),(74,2)]]
            seq+=list(zip(states[:,sl],actions[:,sl]))+[(end,3)]
            turn=end
            for _ in range(32):
                turn=w.nxt[1,turn];seq.append((turn,1))
            x=torch.stack([inputs(w,twin(s),a) for s,a in seq],1)
            h=core._forward_main_trajectory(x[:,:,:147],x[:,:,147:],state=torch.zeros(len(end),1000))
            nextx=inputs(w,twin(w.nxt[1,end]),1);nextx[:,:147]=0
            assert np.array_equal(w.view[twin(w.nxt[1,end])],goal[sl].numpy())
            for j,time in enumerate((31,59)):
                pred=read(step(nextx,h[:,time]))
                mse[r,sl,j]=(pred-goal[sl]).square().mean(1).numpy()
                if start==0:
                    acts=torch.stack((x[:,time,147:],*[nextx[:,147:]]*5),1)
                    native=core._rollout_from_anchors(h[:,time:time+1],acts,torch.tensor([0]))
                    assert torch.allclose(native[:,1,0],pred,atol=1e-5)
    out=Path('input_place_forecast');out.mkdir(exist_ok=True)
    np.savez_compressed(out/(row['run']+'.npz'),mse=mse.reshape(2,len(poses),REPEATS,2),
                        bad=bad,xyz=xyz,key=KEY)


if __name__=='__main__':
    w=rh.W();poses,s,a=bank(w,key=KEY);torch.set_num_threads(3)
    with torch.inference_mode(),open('m7_door_width.csv') as f:
        for row in csv.DictReader(f):
            if row['door_lag']=='door_gt50' and int(row['hidden'])==1000 and float(row['room_weight'])==1:
                run(w,row,poses,s,a)
