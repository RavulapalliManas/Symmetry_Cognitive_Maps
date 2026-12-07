"""Section 155: learn from observed sensory channels without positional targets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from correspondence_train import (
    BATCH, BURN, Predictor, STAGES, STEPS, WIDTH, correspondence, model_hash, paths,
)
from goal_transfer_checkpoint import DIRECTIONS, N, audit_renderer, exact_inputs, images
from utils.thetaRNN import LayerNormRNNCellEager

SEEDS = tuple(range(981, 989))
WORLDS = ("s4", "s2")
MODALITIES = ("visual", "aligned", "conflict")
ARMS = {
    "visual_next": ("visual", 1, False),
    "visual_now": ("visual", 0, False),
    "aligned_view": ("aligned", 1, False),
    "conflict_view": ("conflict", 1, False),
    "aligned_joint": ("aligned", 1, True),
    "conflict_joint": ("conflict", 1, True),
    "aligned_now": ("aligned", 0, True),
}
END = STEPS - 3
PERM = (1, 0, 3, 2)


def sensors(world):
    ids, xy, mirror, height = correspondence(world)
    locs = np.array([(3,3),(7,3),(3,7),(7,7)] if world=="s4"
                    else [(3,4),(7,4),(3,15),(7,15)])
    near = np.max(np.abs(xy[:,None]-locs),axis=2)<=1
    assert np.all(near.sum(1)<=1)
    np.testing.assert_array_equal(near.sum(0),np.full(4,9))
    np.testing.assert_array_equal(near[np.ix_(mirror,PERM)],near)
    blank = np.zeros((N,4),dtype=np.float32)
    aligned, conflict=blank.copy(),blank.copy()
    aligned[ids]=near[:,None,:]
    conflict[ids[:,::2]]=near[:,None,:]
    conflict[ids[:,1::2]]=near[:,None,PERM]
    for phase in range(ids.shape[1]):
        a,b=aligned[ids[:,phase]],conflict[ids[:,phase]]
        np.testing.assert_array_equal(a.sum(1),b.sum(1))
        np.testing.assert_array_equal(a.sum(0),b.sum(0))
        np.testing.assert_array_equal(np.square(a[:,None]-a).sum(2),np.square(b[:,None]-b).sum(2))
    return dict(zip(MODALITIES,(blank,aligned,conflict),strict=True))


def input_audit(world,views,table):
    ids, xy, _, _ = correspondence(world)
    order=ids.shape[1]
    origin=np.array([[8,8]])
    offsets=images(origin+DIRECTIONS,f"c{order}")-images(origin,f"c{order}")
    phase_map=np.argmax((offsets[:,:,None,:]==DIRECTIONS[None,None,:,:]).all(-1),axis=2)
    u=views[ids[:,0]]
    summary=[]
    for phase in range(order):
        rotated=views[ids[:,phase]][:,phase_map[:,phase]]
        delta=np.square(u-rotated).mean(-1)
        pa=np.column_stack([table["aligned"][ids[:,phase]].sum(1)==0,
                            table["aligned"][ids[:,phase]]]).mean(0)
        shannon=float(-np.sum(pa*np.log2(pa)))
        summary.append(dict(phase=phase,mean_pixel_difference=float(delta.mean()),
            identical_visual_fraction=float((delta==0).mean()),
            absolute_heading_equal=float(np.mean(phase_map[:,phase]==np.arange(4))),
            odor_entropy_bits=shannon,
            different_conflict_categories=int(np.any(
                table["aligned"][ids[:,phase]]!=table["conflict"][ids[:,phase]],axis=1
            ).sum())))
    assert all(r["absolute_heading_equal"]==0 for r in summary[1:])
    return summary


class SensoryPredictor(Predictor):
    def __init__(self):
        nn.Module.__init__(self)
        self.cell = LayerNormRNNCellEager(156,WIDTH)
        self.head = nn.Linear(WIDTH,151)


def observations(base,labels,table):
    return np.concatenate([base,table[labels]],axis=-1)


def losses(model, sensed, lag, *, cue_lag=None):
    cue_lag = lag if cue_lag is None else cue_lag
    if lag not in (0, 1) or cue_lag not in (0, 1):
        raise ValueError("Sensory lags must be zero or one step")
    h=model.states(sensed[:END])[BURN:]
    targets=sensed[BURN+lag:END+lag]
    p=model.head(h)
    view=(p[:,:,:147]-targets[:,:,:147]).square().mean()
    cue_target = sensed[BURN+cue_lag:END+cue_lag, :, 152:]
    cue=(p[:,:,147:]-cue_target).square().mean()
    return view,cue


def train(world, seed, arm, views, table, validation, out, *, treatment=None,
          device="cpu", stop=None, tape_base=155_133_000):
    mode, lag, joint, cue_lag = (*ARMS[arm], None) if treatment is None else treatment
    stop = STAGES[-1] if stop is None else stop
    if not 0 < stop <= STAGES[-1]:
        raise ValueError("Invalid training stop")
    device = torch.device(device)
    sensor=table[mode]
    vscale=float(sensor.var(0).mean()) if joint else 1.0
    torch.manual_seed(seed)
    rng=np.random.default_rng(tape_base+10000*int(world[1])+seed)
    model=SensoryPredictor().to(device)
    init=model_hash(model)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.002)
    base_digest=sha256()
    sensory_digest=sha256()
    started=perf_counter()
    log=[]
    val=torch.from_numpy(observations(*validation,sensor)).to(device)
    for step in range(stop+1):
        if step in STAGES or step == stop:
            with torch.inference_mode():
                visual_now,cue_now=losses(model,val,0)
                visual_next,cue_next=losses(model,val,1)
            result=dict(step=step, visual_now=visual_now.item(),visual_next=visual_next.item(),
                        cue_now=cue_now.item(),cue_next=cue_next.item(),
                        base_path=base_digest.hexdigest(),observed_path=sensory_digest.hexdigest(),
                        model_hash=model_hash(model))
            log.append(result)
            path=out/f"{world}_{seed}_{arm}_{step}.pt"
            temporary=path.with_suffix(".pt.partial")
            torch.save(dict(world=world,seed=seed,arm=arm,step=step,model=model.state_dict(),
                            init=init,lag=lag,cue_lag=lag if cue_lag is None else cue_lag,sense=mode,weight=.05*joint/vscale,**{
                                k:v for k,v in result.items() if k!="step"}),temporary)
            temporary.replace(path)
        if step==stop:
            break
        base,labels=paths(views,rng)
        sensed=observations(base,labels,sensor)
        base_digest.update(base.tobytes())
        sensory_digest.update(sensed.tobytes())
        opt.zero_grad(set_to_none=True)
        view,cue=losses(model,torch.from_numpy(sensed).to(device),lag,cue_lag=cue_lag)
        (view+(.05/vscale if joint else 0)*cue).backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    meta=dict(world=world,seed=seed,arm=arm,mode=mode,lag=lag,cue_lag=lag if cue_lag is None else cue_lag,
              joint=joint,init=init,tape_base=tape_base,device=str(device),log=log,
              elapsed=perf_counter()-started,torch=torch.__version__)
    record = out / f"{world}_{seed}_{arm}.json"
    pending = record.with_suffix(".json.partial")
    pending.write_text(json.dumps(meta, indent=2, allow_nan=False))
    pending.replace(record)
    print(world,seed,arm,round(meta["elapsed"],2),round(log[-1]["visual_next"],5),
          round(log[-1]["cue_next"],5),flush=True)


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True)
    views,enc=exact_inputs(args.world)
    audit_renderer(views,enc,None)
    table=sensors(args.world)
    checks=input_audit(args.world,views,table)
    (args.out/f"{args.world}_input_audit.json").write_text(json.dumps(checks,indent=2))
    np.savez_compressed(args.out/f"{args.world}_sensor_maps.npz",**table)
    val=paths(views,np.random.default_rng(155_244_890+int(args.world[1])),batch=128)
    # Targets are taken only from columns of the received observation sequence.
    assert observations(*val,table["aligned"]).shape[-1]==156
    for seed in args.seeds:
        for arm in ARMS:
            if not (args.out/f"{args.world}_{seed}_{arm}.json").exists():
                train(args.world,seed,arm,views,table,val,args.out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("world",choices=WORLDS)
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    run(p.parse_args())
