"""Independently replay held-out cross-room edits through native trajectory batches."""
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from pose_atlas import bank, REPEATS
from project7_retention.analysis.symmetry_part1 import load_network


def packet(w, s, moving):
    return np.concatenate((w.view[s],w.act(s,np.broadcast_to(moving,s.shape))),axis=-1)


def check(row,w):
    width=int(row['hidden'])
    core,_=load_network(Path(row['checkpoint']).parent,80000)
    ps,s,a=bank(w,key=20261125289)
    ix=(np.arange(144)[:,None]*REPEATS+[0,1,7,8]).ravel()
    h=[]
    for room in (0,1):
        pts=np.broadcast_to(np.repeat(ps,4),(1,len(ix)))
        seq=np.vstack((np.broadcast_to(np.array([76]*8+[79,78,74])[:,None],(11,len(ix))),s[:,ix],pts))
        if room: seq=w.perm[seq]
        mov=np.vstack((np.broadcast_to(np.array([False]*9+[True,True])[:,None],(11,len(ix))),
                       a[:,ix]==2,np.zeros_like(pts,dtype=bool)))
        inputs=torch.tensor(packet(w,seq,mov)).transpose(0,1)
        h.append(torch.cat([core._forward_main_trajectory(x[:,:,:147],x[:,:,147:],
                            state=torch.zeros(len(x),width))[:,-1] for x in inputs.split(64)]).reshape(144,4,width))
    ids=np.array([0,55,127,39]);walk=np.arange(4);mask=w.world.pose[ps,:2].sum(1)%2
    def response(z):
        acts=[]
        for turn in [1,0]:
            pos=ps[ids].copy(); seq=[]
            for _ in range(16):
                pos=w.nxt[turn,pos];seq.append(packet(w,pos,False))
            x=torch.tensor(np.stack(seq,1))
            acts.append(core._forward_main_trajectory(x[:,:,:147],x[:,:,147:],state=z)[:,-1])
        return acts[0]-acts[1]
    native=[response(z[ids,walk]) for z in h]
    deltas=[]
    with np.load(Path('input_transfer')/(row['run']+'_80000.npz')) as raw:
        for r in range(2):
            shift=torch.stack([(h[1-r]-h[r])[mask!=mask[p],2*(1-k//2):2*(1-k//2)+2].mean((0,1)) for p,k in zip(ids,walk)])
            pred=response(h[r][ids,walk]+shift)
            actual=native[1-r]
            raw_err=raw[f'{r}_transfer_state_err'][ids,walk]
            den=raw[f'{r}_state_den'][ids,walk]
            rec=(pred-actual).double().square().sum(-1).numpy()
            obs=(actual-native[r]).double().square().sum(-1).numpy()
            np.testing.assert_allclose(rec,raw_err,atol=3e-5,rtol=.01)
            np.testing.assert_allclose(obs,den,atol=.0002,rtol=.001)
            deltas.extend(abs(rec-raw_err))
    return max(deltas)


if __name__=='__main__':
    w=rh.W();torch.set_num_threads(2)
    with torch.inference_mode(),open('m7_door_width.csv') as f:
        for row in csv.DictReader(f):
            if (row['door_lag']=='door_gt50' and int(row['hidden']) in (500,1000)
                    and float(row['room_weight'])==1 and int(row['seed'])==22):
                print(row['run'],check(row,w))
