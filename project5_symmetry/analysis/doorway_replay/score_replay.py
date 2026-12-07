"""Score input-free trajectories with static, independently fit wake decoders."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

from goal_transfer_checkpoint import DIRECTIONS, N, SIDE, XY, cell_id, exact_inputs
from train_replay import ARMS, HORIZONS, SEEDS, TOPOLOGIES
from wall_train import LAYOUTS, SensoryPredictor, blocked, experience

STEPS=16
FIT_KEYS=(160701301,160701407)
WAKE_KEYS=(160722337,160722593)
NOISE_KEY=160738731
OPEN_ROWS=np.setdiff1d(np.arange(1,19),LAYOUTS["doorway"])


def observe(views,xy,heading,forward):
    x=np.zeros((len(heading),156),dtype=np.float32)
    x[:,:147]=views[cell_id(xy),heading]
    x[:,147]=forward
    x[np.arange(len(heading)),heading+148]=1
    return x


def cues(views):
    y=np.tile(np.arange(1,19),2)
    step=np.repeat([1,-1],18)
    h=np.where(step==1,0,2)
    x=np.where(step==1,3,16)
    z=[observe(views,np.c_[x+t*step,y],h,t<6) for t in range(7)]
    return torch.from_numpy(np.stack(z)),np.c_[x+6*step,y],h


def reference(views,start,heading,topology,key):
    rng=np.random.default_rng(key)
    xy=start.copy()
    h=heading.copy()
    ob,coords=[],[]
    for t in range(STEPS):
        action=rng.choice(4,len(h),p=[.15,.15,.6,.1])
        ob.append(observe(views,xy,h,action==2))
        coords.append(xy.copy())
        proposal=np.clip(xy+(action==2)[:,None]*DIRECTIONS[h],1,SIDE)
        stop=blocked(xy,proposal,"doorway") if topology=="doorway" else np.zeros(len(h),bool)
        xy=np.where(stop[:,None],xy,proposal)
        h=(h+(action==1)-(action==0))%4
    return torch.from_numpy(np.stack(ob)),np.stack(coords)


def score_paths(paths, start):
    """Read only decoded cells. Do not smooth or substitute the legal graph."""
    delta=np.diff(paths,axis=0)
    length=np.abs(delta).sum(-1)
    crossing=(paths[:-1,:,0]<=9)!=(paths[1:,:,0]<=9)
    allowed=crossing & (length==1) & (delta[...,0]!=0) & np.isin(paths[:-1,:,1],OPEN_ROWS)
    nbad=(crossing&~allowed).sum(0)
    stay=(length==0).sum(0)
    jumps=(length>1).sum(0)
    local=(length==1).sum(0)
    net=np.abs(paths[-1]-paths[0]).sum(-1)
    anchor=np.abs(paths[0]-start).sum(-1)<=1
    inside=np.all((paths>=1)&(paths<=18),axis=(0,2))
    stalled=(local<4)|(net<3)
    safe=anchor&inside&(jumps==0)&(nbad==0)&~stalled
    return dict(safe=safe, stasis=stalled, exactly_stationary=stay==STEPS, anchors=anchor,
                across=(crossing.sum(0)>0), good_cross=(allowed.sum(0)>0)&safe,
                n_cross=crossing.sum(0), illegal=nbad, jumps=jumps, unit_steps=local,
                waits=stay, displace=net, inside=inside, crossing_valid=(crossing.sum(0)>0)&(nbad==0))


def path_plants():
    # Turn north along the left side of the wall, then use row 8.
    legal=np.array([(5,5),(6,5),(7,5),(8,5),(9,5),(9,6),(9,7),(9,8),(10,8),(11,8),
                   (12,8),(12,9),(12,10),(13,10),(14,10),(14,11),(14,12)])
    bad=legal.copy()
    bad[5:]=np.c_[np.minimum(np.arange(10,22),18),np.full(12,5)]
    far=legal.copy()
    far[4]=(12,5)
    hold=np.repeat(legal[:1],17,axis=0)
    code=score_paths(np.stack([legal,bad,far,hold],axis=1),np.repeat(legal[:1],4,axis=0))
    assert code["safe"].tolist()==[True,False,False,False]
    assert code["good_cross"].tolist()==[True,False,False,False]
    assert code["illegal"][1]>0 and code["jumps"][2]>0 and code["exactly_stationary"][3]
    return dict(legal_detour_passed=True,through_wall_rejected=True,jump_rejected=True,stationary_rejected=True)


@torch.inference_mode()
def fit_decoders(model, tapes):
    count=np.zeros(4*N)
    sums=torch.zeros((4*N,128),dtype=torch.float64)
    a=torch.zeros((129,129),dtype=torch.float64)
    b=torch.zeros((129,2),dtype=torch.float64)
    for x,id_ in tapes:
        h=model.states(x)[20:].reshape(-1,128).double()
        i=id_[20:].ravel()
        heading=x[20:,:,148:152].argmax(-1).numpy().ravel()
        ix=i*4+heading
        count+=np.bincount(ix,minlength=4*N)
        sums.index_add_(0,torch.as_tensor(ix),h)
        w=torch.column_stack([h,torch.ones(len(h),dtype=torch.float64)])
        a+=w.T@w
        b+=w.T@torch.from_numpy(XY[i].astype(float))
    assert np.min(count)>0
    means=sums.numpy()/count[:,None]
    g=a.numpy()
    reg=np.trace(g[:128,:128]-np.outer(g[:128,128],g[:128,128])/g[128,128])
    g[:128,:128]+=.001*reg/128*np.eye(128)
    x=solve(g,b.numpy(),assume_a="pos")
    return means,x,count


def decode(h,protos,readout):
    shapes=h.shape[:-1]
    points=h.reshape(-1,128)
    winners=[]
    distances=[]
    for j in range(0,len(points),512):
        dd=cdist(points[j:j+512],protos,"sqeuclidean")
        idx=dd.argmin(1)
        winners.append(idx)
        distances.append(dd[np.arange(len(dd)),idx])
    pos=XY[np.concatenate(winners)//4].reshape((*shapes,2))
    raw=np.column_stack([points,np.ones(len(points))])@readout
    approx=np.rint(raw).astype(int).reshape((*shapes,2))
    return pos,approx,np.concatenate(distances).reshape(shapes)


@torch.inference_mode()
def evolve(model,start,noise=None,reset=False):
    h=torch.zeros_like(start) if reset else start
    zero=torch.zeros_like(h)
    seq=[h]
    for i in range(STEPS):
        u=torch.zeros_like(h) if noise is None else noise[i]
        h=model.cell.forward_projected(zero,u,h)
        seq.append(h)
    return torch.stack(seq)


def summarize_awake(protos,readout,model,cv,teacher,xreal,idsreal,genuine):
    """No rollout-conditioned training. Both decoder baselines share the same tapes."""
    with torch.inference_mode():
        hidden=model.states(torch.cat([cv,teacher]))[6:]
        actual=model.states(xreal)[24:24+STEPS+1]
    both={}
    for part,states,truth in (("near",hidden,genuine),("global",actual,idsreal)):
        decoded=decode(states.numpy(),protos,readout)
        for name,path in zip(("prototype","ridge"),decoded[:2],strict=True):
            d=np.abs(path-truth).sum(-1)
            both[part,name]=dict(exact=float((d==0).mean()), within_one=float((d<=1).mean()),
                                 maze_valid=float(score_paths(path,truth[0])["safe"].mean()))
    return both,hidden


def row_metrics(paths, start, tag):
    score=score_paths(paths,start)
    return [dict(**tag,trial=i, start_x=int(start[i,0]),start_y=int(start[i,1]),
                 **{k:v[i].item() for k,v in score.items()}) for i in range(paths.shape[1])]


def run(checkpoints,out):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    views,_=exact_inputs("s1")
    controls=path_plants()
    stimulus,start,heading=cues(views)
    fit=[]
    for arm,key in zip(("open","transparent"),FIT_KEYS,strict=True):
        x,ids,_,_=experience(views,"doorway",arm,np.random.default_rng(key),length=96,batch=768)
        fit.append((torch.from_numpy(x),ids))
    n_repeats=4
    repeat=np.tile(np.arange(len(start)),n_repeats)
    prefix=stimulus[:,repeat]
    starts=start[repeat]
    heads=heading[repeat]
    actual={}
    for topo,key in zip(TOPOLOGIES,WAKE_KEYS,strict=True):
        obs,true=reference(views,starts,heads,topo,WAKE_KEYS[0])
        genuine=np.concatenate([starts[None],true])
        # First wake frame follows the wait at cue end, hence has the same pose.
        np.testing.assert_array_equal(genuine[0],genuine[1])
        x,ids,_,_=experience(views,"doorway",ARMS[topo],np.random.default_rng(key+713),
                             length=96,batch=192)
        actual[topo]=(obs,genuine,torch.from_numpy(x),XY[ids[24:24+STEPS+1]])
    noise=torch.from_numpy(np.random.default_rng(NOISE_KEY).normal(
                           0,.08,size=(STEPS,len(repeat),128)).astype("float32"))
    perm=np.r_[0,np.random.default_rng(160739003).permutation(np.arange(1,17))]
    wake_rows,replay_rows=[],[]
    for seed,topo,horizon in product(SEEDS,TOPOLOGIES,HORIZONS):
        title=f"{topo}_h{horizon}_{seed}"
        c=torch.load(checkpoints/f"{title}_600.pt",weights_only=True,map_location="cpu")
        model=SensoryPredictor().eval()
        model.load_state_dict(c["model"])
        with torch.inference_mode():
            h=model.states(stimulus)[-1]
        proto,ridge,count=fit_decoders(model,fit)
        tag=dict(seed=seed,topology=topo,horizon=horizon)
        for world,(sample,genuine,xreal,global_pose) in actual.items():
            stat,_=summarize_awake(proto,ridge,model,prefix,sample,xreal,global_pose,genuine)
            wake_rows.extend(dict(**tag,world=world,bank=p,decoder=d,**v) for (p,d),v in stat.items())
        states={"zero":evolve(model,h), "noise":evolve(model,h[repeat],noise),
                "reset":evolve(model,h,reset=True),
                "frozen":h[None].expand(STEPS+1,-1,-1)}
        with torch.inference_mode():
            states["teacher"]=model.states(torch.cat([prefix,actual[topo][0]]))[6:]
        arrays=dict(prototypes=proto,ridge=ridge,visits=count,true_start=start,true_repeat=starts,
                    cue_states=h.numpy(),perm=perm)
        for mode,seq in states.items():
            st=starts if mode in ("noise","teacher") else start
            tp,xy,dist=decode(seq.numpy(),proto,ridge)
            arrays[f"{mode}_pred"]=tp
            arrays[f"{mode}_ridge"]=xy
            arrays[f"{mode}_distance"]=dist
            arrays[f"{mode}_native"]=seq.numpy()
            for name,val in (("prototype",tp),("ridge",xy)):
                replay_rows.extend(row_metrics(val,st,dict(**tag,decoder=name,mode=mode)))
                if mode=="zero":
                    replay_rows.extend(row_metrics(val[perm],st,dict(**tag,decoder=name,mode="time_shuffle")))
        np.savez_compressed(out/f"{title}.npz",**arrays)
        print(title,"decoded",flush=True)
    for world,(_,genuine,_,_) in actual.items():
        replay_rows.extend(row_metrics(genuine,starts,
                           dict(seed=0,topology=world,horizon=0,decoder="ground_truth",mode="geometry_reference")))
    pd.DataFrame(wake_rows).to_csv(out/"wake.csv",index=False)
    pd.DataFrame(replay_rows).to_csv(out/"episodes.csv",index=False)
    controls.update(offline_input_channels=0, noise_tape_sha256=sha256(noise.numpy().tobytes()).hexdigest(),
                    n_cue=len(start),n_noisy=len(starts),fit_keys=list(FIT_KEYS),wake_keys=list(WAKE_KEYS))
    (out/"checks.json").write_text(json.dumps(controls,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoints",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.checkpoints,a.out)
