"""One- versus five-horizon continuation on matched doorway and open tapes."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from goal_transfer_checkpoint import audit_renderer, exact_inputs
from correspondence_train import model_hash
from wall_train import SensoryPredictor, experience

SEEDS=tuple(range(1101,1113))
TOPOLOGIES=("open","doorway")
HORIZONS=(1,5)
CHECKPOINTS=(0,150,600)
ARMS={"open":"open","doorway":"transparent"}


def multi_predict(model, tape):
    """No future actions or frames are inputs to these shared-cell substeps."""
    h=model.states(tape[:19])[4:]
    cube=h.shape
    v=h.reshape(-1,cube[-1])
    zero=torch.zeros_like(v)
    predictions=[]
    for k in range(5):
        predictions.append(model.head(v).reshape(*cube[:2],151)[...,:147])
        if k<4:
            v=model.cell.forward_projected(zero,zero,v)
    target=torch.stack([tape[4+k:19+k,:,:147] for k in range(1,6)])
    return torch.stack(predictions),target


def losses(model,x):
    p,y=multi_predict(model,x)
    return (p-y).square().mean(axis=(1,2,3))


def train(views, parents, out, seed, topo, horizon):
    t0=perf_counter()
    parent=torch.load(parents/f"parent_{seed}.pt",weights_only=True,map_location="cpu")
    model=SensoryPredictor()
    model.load_state_dict(parent["model"])
    initial=model_hash(model)
    assert initial==parent["weights"]
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.002)
    rng=np.random.default_rng(160301000+seed)
    val=torch.from_numpy(experience(views,"doorway",ARMS[topo],
                 np.random.default_rng(160654317),length=24,batch=192)[0])
    name=f"{topo}_h{horizon}_{seed}"
    tape=sha256()
    records=[]
    mask=torch.tensor([1.,0,0,0,0]) if horizon==1 else torch.ones(5)/5
    stopped=0
    for t in range(CHECKPOINTS[-1]+1):
        if t in CHECKPOINTS:
            with torch.no_grad():
                held=losses(model,val).tolist()
            record=dict(step=t,initial=initial,weights=model_hash(model),tape=tape.hexdigest(),
                        observed_blocked=stopped,horizon_mse=held)
            records.append(record)
            torch.save(dict(model=model.state_dict(),**record),out/f"{name}_{t}.pt")
        if t==CHECKPOINTS[-1]:
            break
        obs,_,hits,digest=experience(views,"doorway",ARMS[topo],rng,length=24,batch=24)
        tape.update(digest.encode())
        stopped+=int(hits.sum())
        opt.zero_grad(set_to_none=True)
        (losses(model,torch.from_numpy(obs))*mask).sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    (out/f"{name}.json").write_text(json.dumps(dict(seed=seed,topology=topo,horizon=horizon,
                            metadata=records,elapsed=perf_counter()-t0),indent=2))
    print(name,round(perf_counter()-t0,2),"seconds",records[-1]["horizon_mse"],flush=True)


def run(parents,out,seeds):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    views,env=exact_inputs("s1")
    audit_renderer(views,env,None)
    for seed,topo,horizon in product(seeds,TOPOLOGIES,HORIZONS):
        train(views,parents,out,seed,topo,horizon)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parents",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    a=p.parse_args()
    run(a.parents,a.out,a.seeds)
