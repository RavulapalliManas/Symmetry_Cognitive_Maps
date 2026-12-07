"""Validate exact sensory moments by path enumeration and scores by dense forward sums."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from goal_transfer_checkpoint import DIRECTIONS, N, XY, cell_id, exact_inputs
from score_replay import cues
from sequence_evidence import training_prior


def brute(views,start,hd,steps,wall):
    probability=(.15,.15,.60,.10)
    mu=np.zeros((len(start),147))
    sq=mu.copy()
    for cmds in product(range(4),repeat=steps):
        pos=start.copy()
        direction=hd.copy()
        weight=1.
        for cmd in cmds:
            weight*=probability[cmd]
            if cmd==2:
                nxt=np.clip(pos+DIRECTIONS[direction],1,18)
                crosses=(pos[:,0]<10)!=(nxt[:,0]<10)
                reject=crosses & ~np.isin(pos[:,1],(8,9,10,11)) if wall else np.zeros(len(hd),bool)
                pos=np.where(reject[:,None],pos,nxt)
            direction=(direction+int(cmd==1)-int(cmd==0))%4
        pix=views[cell_id(pos),direction].astype(float)
        mu+=weight*pix
        sq+=weight*pix**2
    return mu,sq


def adjacency(wall):
    T=np.zeros((N,N))
    for i,(x,y) in enumerate(XY):
        for a,b in ((x,y),(x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if not(1<=a<=18 and 1<=b<=18) or (
                wall and (x<10)!=(a<10) and y not in range(8,12)
            ):
                a,b=x,y
            T[i,(a-1)*18+b-1]+=.2
    np.testing.assert_allclose(T.sum(1),1)
    return T


@torch.inference_mode()
def run(root):
    torch.set_num_threads(2)
    views,_=exact_inputs("s1")
    _,start,heading=cues(views)
    err=0
    with np.load(root/"expectation/exact_means.npz") as ref:
        for name in ("wall","open"):
            for step in range(5):
                u,v=brute(views,start,heading,step,name=="wall")
                err=max(err,float(np.abs(u-ref[f"{name}_mean"][step]).max()),
                            float(np.abs(v-ref[f"{name}_second"][step]).max()))
    assert err<2e-13
    fmt="doorway_h5_1101"
    d=nn.Sequential(nn.Linear(128,256),nn.ReLU(),nn.Linear(256,324))
    d.load_state_dict(torch.load(root/"repair"/f"{fmt}_classifier.pt",weights_only=True,map_location="cpu"))
    prior=training_prior(views,start,heading)
    with np.load(root/"scores"/f"{fmt}.npz") as f:
        p=(torch.softmax(d(torch.from_numpy(f["zero_native"][1:])),dim=-1).numpy()/prior)
    p=np.maximum(p,1e-10)
    p/=p.sum(-1,keepdims=True)
    evidence=[]
    for wall in (True,False):
        joint=np.eye(N)[cell_id(start)]
        T=adjacency(wall)
        for w in p:
            joint=(joint@T)*w
        evidence.append(np.log(joint.sum(1)))
    q=pd.read_csv(root/"repair/sequence_evidence.csv").query(
        "seed==1101 and topology=='doorway' and horizon==5 and mode=='zero'").sort_values("trial")
    r=evidence[0]-evidence[1]
    val=float(np.max(np.abs(r-q.wall_evidence)))
    np.testing.assert_allclose(r,q.wall_evidence,atol=1e-9)
    (root/"repair/independent.json").write_text(json.dumps(dict(
        exact_moments_max_error=err,unscaled_dense_recursion_max_gap=val,
        independently_reconstructed_sequence_scores=len(q)),indent=2))
    print("Enumerated moments and 36 unscaled dense likelihoods verified",err,val)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path)
    run(a.parse_args().root)
