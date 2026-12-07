"""Prepared causal state swap for the locked held-out probes."""
import numpy as np
import torch

from .matching import GOALS_PER_SPLIT, forecast_contrast, prediction
from .model import FAST
from .task import ANCHOR


def edits(h, direction, split, rng):
    delta = h[:,::-1]-h
    if split:
        delta[:,:,:FAST] = 0.
    else:
        delta = np.einsum("nrd,d->nr",delta,direction)[...,None]*direction
    unit = np.divide(delta,np.linalg.norm(delta,axis=-1,keepdims=True),
                     out=np.zeros_like(delta),where=np.linalg.norm(delta,axis=-1,keepdims=True)>0)
    sham = rng.standard_normal(delta.shape)
    if split:
        sham[:,:,:FAST] = 0.
    sham -= np.sum(sham*unit,axis=-1,keepdims=True)*unit
    sham *= np.linalg.norm(delta,axis=-1,keepdims=True)/np.maximum(
        np.linalg.norm(sham,axis=-1,keepdims=True),1e-12)
    return dict(original=h, donor=h+delta, norm_matched=h+sham)


def source_axis(model, batches, device):
    """Fit the comparison direction using independent probe-fit trajectories."""
    diffs = []
    for item in batches:
        x = torch.from_numpy(item.x.reshape(-1,*item.x.shape[2:])).to(device)
        h = model.states(x[:,:ANCHOR+1])[:,-1].reshape(len(item.cell),2,-1).cpu().numpy()
        diffs.append(h[:,1]-h[:,0])
    mean=np.concatenate(diffs).mean(0)
    return mean/max(np.linalg.norm(mean),1e-12)


def evaluate(model, assessment, reference, direction, fit, gain, design, device, seed):
    """Compare the frozen native forecast and frozen shared-goal readout after edits.

    Support is assessed by nearest state at the same cell and heading, in a
    separate path bank. Within-context donors are drawn from that bank. Missing
    bank support is recorded rather than supplying an uncontrolled donor.
    """
    atlas = {}
    rng = np.random.default_rng([163896,seed])
    for item in reference:
        x = torch.from_numpy(item.x.reshape(-1,*item.x.shape[2:])).to(device)
        h = model.states(x[:,:ANCHOR+1])[:,-1].reshape(len(item.cell),2,-1).cpu().numpy()
        hd = item.x[:,0,ANCHOR,148:].argmax(1)
        for i,key in enumerate(zip(item.cell,hd,strict=True)):
            atlas.setdefault(key,[]).append(h[i])
    atlas = {key:np.stack(rows) for key,rows in atlas.items()}
    rows = []
    for item in assessment:
        x = torch.from_numpy(item.x.reshape(-1,*item.x.shape[2:])).to(device)
        h = model.states(x[:,:ANCHOR+1])[:,-1].reshape(len(item.cell),2,-1).cpu().numpy()
        z = edits(h,direction,model.arm.kind=="split",rng)
        # A real independent donor from the same room, matched by cell and heading.
        hd = item.x[:,0,ANCHOR,148:].argmax(1)
        bank = [atlas.get(key) for key in zip(item.cell,hd,strict=True)]
        supported = np.array([v is not None for v in bank])
        donors = np.stack([v[rng.integers(len(v))] if v is not None else h[i]
                           for i,v in enumerate(bank)])
        if model.arm.kind=="split":
            donors[:,:,:FAST] = h[:,:,:FAST]
        else:
            donors = h + np.einsum("nrd,d->nr",donors-h,direction)[...,None]*direction
        z["within_context"] = donors
        query = item.query-ANCHOR
        if np.any(query<0):
            raise ValueError("the reveal forecast must follow the state intervention")
        truth = item.target[np.arange(len(item.cell)),:,item.query]
        frozen = {}
        baseline_fast = None
        for key,states in z.items():
            seed_state = torch.from_numpy(states.reshape(-1,h.shape[-1])).to(x)
            suffix = model.states(x[:,ANCHOR+1:],initial=seed_state)
            after = torch.cat((seed_state[:,None],suffix),dim=1)
            r = after.reshape(len(item.cell),2,after.shape[1],after.shape[2])
            last = r[torch.arange(len(item.cell),device=device),:,torch.as_tensor(query,device=device)]
            changes = forecast_contrast(model.head(last).cpu().numpy(),truth)
            if key=="original":
                baseline_fast = last[:,:,:FAST].cpu().numpy()
            drift = np.sqrt(np.square(last[:,:,:FAST].cpu().numpy()-baseline_fast).mean(axis=(1,2)))
            # Each cell is scored only with the source head that held that cell out.
            goal = np.empty((len(item.cell),2,GOALS_PER_SPLIT))
            for (_,_,test),head in zip(design.folds,fit["heads"],strict=True):
                selection = np.isin(item.cell,test)
                goal[selection] = prediction(states[selection],head,gain)[...,GOALS_PER_SPLIT:]
            if key=="original":
                frozen["goal"] = goal
            shift = np.sqrt(np.mean((goal-frozen["goal"])**2,axis=(1,2)))
            distance = [float(np.min(np.linalg.norm(v-state,axis=-1),axis=0).mean())
                        if v is not None else None for v,state in zip(bank,states,strict=True)]
            for i in range(len(item.cell)):
                rows.append(dict(edit=key,cell=int(item.cell[i]),supported=bool(supported[i]),
                                 reveal_contrast=float(changes[i]), shared_goal_shift=float(shift[i]),
                                 fast_state_shift=float(drift[i]), support_distance=distance[i]))
    return rows
