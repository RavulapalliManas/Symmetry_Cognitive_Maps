"""Posterior sequence evidence with independent known-path and shuffled controls."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn

from decoder_repair import CUE_FIT_KEYS,TAPE_KEYS
from goal_transfer_checkpoint import DIRECTIONS,N,XY,cell_id,exact_inputs
from score_replay import STEPS,cues,reference,score_paths
from train_replay import ARMS,HORIZONS,SEEDS,TOPOLOGIES
from wall_train import SensoryPredictor,blocked,experience

VALIDATION_KEY=160948701
PERMUTE_KEY=160948799


def transitions(kind):
    nodes=[]
    for d in DIRECTIONS:
        p=np.clip(XY+d,1,18)
        if kind=="doorway":
            p=np.where(blocked(XY,p,"doorway")[:,None],XY,p)
        nodes.append(cell_id(p))
    out=np.column_stack([np.arange(N),*nodes])
    for j,near in enumerate(out):
        assert all(j in out[k] for k in near)
    return out


def forward(emission,start,adj):
    p=np.eye(N)[start]
    score=np.zeros(len(start))
    for q in emission:
        predicted=p if adj is None else p[:,adj].mean(-1)
        post=predicted*q
        salience=post.sum(1)
        assert (salience>0).all()
        p=post/salience[:,None]
        score+=np.log(salience)
    return score


def evaluate(emission,starts,g,o,perms):
    place=cell_id(starts)
    wall=forward(emission,place,g)
    op=forward(emission,place,o)
    still=forward(emission,place,None)
    shuffled=np.median(np.stack([forward(emission[p],place,g) for p in perms]),axis=0)
    return dict(wall_evidence=wall-op,moving=wall-still,order=wall-shuffled)


def auc(a,b):
    if len(a)==0 or len(b)==0:
        return np.nan
    r=rankdata(np.r_[a,b])[:len(a)]
    return float((r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))


def training_prior(views,start,heading):
    hist=np.ones(N)
    for j,(t,k) in enumerate(zip(TOPOLOGIES,TAPE_KEYS,strict=True)):
        _,i,_,_=experience(views,"doorway",ARMS[t],np.random.default_rng(k),length=96,batch=768)
        s=np.random.default_rng(k+83).choice((96-20)*768,18432,replace=False)
        hist+=np.bincount(i[20:].ravel()[s],minlength=N)
        a=np.tile(np.arange(len(start)),8)
        _,p=reference(views,start[a],heading[a],t,CUE_FIT_KEYS[j])
        hist+=np.bincount(cell_id(p).ravel(),minlength=N)
    return hist/hist.sum()


def emission(d,hidden,prior):
    x=torch.softmax(d(hidden),dim=-1).numpy()/prior
    x=np.maximum(x,1e-10)
    return x/x.sum(-1,keepdims=True)


@torch.inference_mode()
def run(root):
    torch.set_num_threads(2)
    views,_=exact_inputs("s1")
    cue,start,heading=cues(views)
    prior=training_prior(views,start,heading)
    g,o=(transitions(t) for t in ("doorway","open"))
    rng=np.random.default_rng(PERMUTE_KEY)
    permutations=[rng.permutation(STEPS) for _ in range(8)]
    u=evaluate(np.ones((STEPS,36,N))/N,start,g,o,permutations)
    assert all(np.abs(v).max()<1e-12 for v in u.values())
    use=np.tile(np.arange(len(start)),8)
    starts=start[use]
    h=heading[use]
    wake={}
    for topo in TOPOLOGIES:
        drives,gt=reference(views,starts,h,topo,VALIDATION_KEY)
        t=np.concatenate([starts[None],gt])
        path=score_paths(t,starts)
        wake[topo]=(torch.cat([cue[:,use],drives]),path)
    assert sum(wake["doorway"][1]["good_cross"])>=20
    assert sum(wake["open"][1]["illegal"]>0)>=40
    checked,episodes=[],[]
    for seed,topo,k in product(SEEDS,TOPOLOGIES,HORIZONS):
        name=f"{topo}_h{k}_{seed}"
        m=SensoryPredictor().eval()
        m.load_state_dict(torch.load(root/"checkpoints"/f"{name}_600.pt",weights_only=True,map_location="cpu")["model"])
        net=nn.Sequential(nn.Linear(128,256),nn.ReLU(),nn.Linear(256,324))
        net.load_state_dict(torch.load(root/"repair"/f"{name}_classifier.pt",weights_only=True,map_location="cpu"))
        net.eval()
        known={}
        for role,(inputs,truth) in wake.items():
            h0=m.states(inputs)[6:]
            q=emission(net,h0[1:],prior)
            known[role]=evaluate(q,starts,g,o,permutations)
        stationary=emission(net,m.states(cue)[-1:][0].unsqueeze(0).expand(STEPS,-1,-1),prior)
        hold0=evaluate(stationary,start,g,o,permutations)
        mw=wake["doorway"][1]["safe"]
        correct=wake["doorway"][1]["good_cross"]
        wrong=wake["open"][1]["illegal"]>0
        card=known["doorway"]
        au_g=auc(card["wall_evidence"][correct],known["open"]["wall_evidence"][wrong])
        au_m=auc(card["moving"][mw],hold0["moving"])
        agreement=(card["order"][mw]>0).mean()
        checked.append(dict(seed=seed,topology=topo,horizon=k,topology_auc=au_g,
                      movement_auc=au_m,order=float(agreement),
                      n_lawful=int(mw.sum()),n_passage=int(correct.sum()),n_blocked=int(wrong.sum()),
                      median_true_passage=float(np.median(card["wall_evidence"][correct])),
                      median_true_blocked=float(np.median(known["open"]["wall_evidence"][wrong]))))
        with np.load(root/"scores"/f"{name}.npz") as f:
            for mode,key in (("zero","true_start"),("noise","true_repeat"),("reset","true_start")):
                nd=f[f"{mode}_native"][1:]
                score=evaluate(emission(net,torch.from_numpy(nd),prior),f[key],g,o,permutations)
                for j in range(len(f[key])):
                    episodes.append(dict(seed=seed,topology=topo,horizon=k,mode=mode,trial=j,
                                         **{name:float(vals[j]) for name,vals in score.items()}))
    pd.DataFrame(checked).to_csv(root/"repair/sequence_validation.csv",index=False)
    pd.DataFrame(episodes).to_csv(root/"repair/sequence_evidence.csv",index=False)
    (root/"repair/sequence_checks.json").write_text(json.dumps(dict(
        equal_evidence_for_uniform_emissions=True,n_legal=int(correct.sum()),
        n_blocked=int(wrong.sum()),independent_validation_key=VALIDATION_KEY),indent=2))
    print("wrote",len(checked),"calibrations and",len(episodes),"offline score rows")


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path)
    run(a.parse_args().root)
