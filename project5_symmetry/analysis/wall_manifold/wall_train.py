"""Registered continuation after independently changing wall visibility and mobility."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from correspondence_train import BATCH, BURN, STEPS, model_hash
from goal_transfer_checkpoint import DIRECTIONS, N, SIDE, XY, audit_renderer, cell_id, exact_inputs
from sensory_train import SensoryPredictor

LAYOUTS={"end_detour":tuple(range(3,17)),"doorway":(*range(1,8),*range(12,19))}
ARMS={"open":(False,False),"marker":(False,True),"transparent":(True,False),"solid":(True,True)}
SEEDS=tuple(range(1001,1009))
STAGES=(0,50,150,600)
END=STEPS-3


def render(layout):
    rows=LAYOUTS[layout]
    inside=np.isin(XY[:,1],rows)
    left,right=XY[:,0]<=9,XY[:,0]>=10
    sight=np.zeros((N,4),dtype=np.float32)
    for direction in range(4):
        if DIRECTIONS[direction,0]==0:
            continue
        facing=left if DIRECTIONS[direction,0]==1 else right
        range_to_edge=np.where(left,10-XY[:,0],XY[:,0]-9)
        sight[:,direction]=np.where(inside & facing & (range_to_edge<=4),1.25-.25*range_to_edge,0.)
    assert np.bincount((sight.ravel()*4).astype(int)).tolist()==[N*4-112,28,28,28,28]
    return sight


def blocked(pos,proposed,layout):
    crossing=((pos[:,0]==9)&(proposed[:,0]==10))|((pos[:,0]==10)&(proposed[:,0]==9))
    return crossing & np.isin(pos[:,1],LAYOUTS[layout])


def experience(views,layout,arm,rng,length=STEPS,batch=BATCH):
    hard,visible=ARMS[arm]
    sight=render(layout) if visible else np.zeros((N,4),np.float32)
    state=np.empty((length,batch,156),np.float32)
    ids=np.empty((length,batch),int)
    actuator=np.empty((length,batch),bool)
    pos=rng.integers(1,SIDE+1,size=(batch,2))
    hd=rng.integers(0,4,size=batch)
    act=rng.choice(4,(length,batch),p=[.15,.15,.6,.1])
    h=sha256()
    for bits in (pos,hd,act):
        h.update(bits.tobytes())
    compass=np.eye(4,dtype=np.float32)
    for step,a in enumerate(act):
        ids[step]=cell_id(pos)
        state[step,:,:147]=views[ids[step],hd]
        state[step,:,147]=a==2
        state[step,:,148:152]=compass[hd]
        state[step,:,152]=sight[ids[step],hd]
        state[step,:,153:]=0.
        proposed=np.clip(pos+(a==2)[:,None]*DIRECTIONS[hd],1,SIDE)
        stop=blocked(pos,proposed,layout) if hard else np.zeros(batch,bool)
        actuator[step]=stop
        pos=np.where(stop[:,None],pos,proposed)
        hd=(hd+(a==1)-(a==0))%4
    return state,ids,actuator,h.hexdigest()


def losses(model,obs):
    h=model.states(obs[:END])
    p=model.head(h)[BURN:]
    actual=obs[BURN+1:END+1]
    return (p[:,:,:147]-actual[:,:,:147]).square().mean(), (p[:,:,147]-actual[:,:,152]).square().mean()


def train(root,views,layout,arm,seed,parent=False):
    end=1000 if parent else STAGES[-1]
    torch.manual_seed(seed)
    model=SensoryPredictor()
    if not parent:
        m=torch.load(root/f"parent_{seed}.pt",weights_only=True,map_location="cpu")
        model.load_state_dict(m["model"])
        assert model_hash(model)==m["weights"]
    initial=model_hash(model)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.002)
    key=(157_111_000 if parent else 157_301_000)+seed
    rng=np.random.default_rng(key)
    st=perf_counter()
    tape=sha256()
    wall_hits=0
    snapshots=[]
    eval_obs,_,_,_=experience(views,layout,arm,np.random.default_rng(157_268_841),batch=128)
    eval_obs=torch.from_numpy(eval_obs)
    for update in range(end+1):
        if (not parent and update in STAGES) or update==end:
            with torch.inference_mode():
                lv,lo=(x.item() for x in losses(model,eval_obs))
            record=dict(step=update,view_error=lv,wall_error=lo,walls_hit=wall_hits,
                        initial=initial,action_hash=tape.hexdigest(),weights=model_hash(model))
            snapshots.append(record)
            name=f"parent_{seed}.pt" if parent else f"{layout}_{arm}_{seed}_{update}.pt"
            torch.save(dict(model=model.state_dict(),**record),root/name)
        if update==end:
            break
        obs,_,hit,h=experience(views,layout,arm,rng)
        tape.update(h.encode())
        wall_hits+=hit.sum().item()
        opt.zero_grad(set_to_none=True)
        v,s=losses(model,torch.from_numpy(obs))
        (v+.05*s).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    tag=f"parent_{seed}" if parent else f"{layout}_{arm}_{seed}"
    (root/(tag+".json")).write_text(json.dumps(dict(
        seed=seed,layout=layout,arm=arm,snapshots=snapshots,elapsed=perf_counter()-st),indent=2))
    print(tag,round(perf_counter()-st,2),flush=True)


def main(layout,out):
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    views,env=exact_inputs("s1")
    audit_renderer(views,env,None)
    for piece in LAYOUTS:
        render(piece)
    for seed in SEEDS:
        if layout=="parent":
            train(out,views,"end_detour","open",seed,parent=True)
        else:
            for arm in ARMS:
                train(out,views,layout,arm,seed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("layout",choices=("parent",*LAYOUTS))
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.layout,a.out)
