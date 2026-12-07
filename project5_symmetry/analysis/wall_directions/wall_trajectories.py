"""Matched-history and self-fed prediction probes in time-resolved state space."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr
import torch

from direction_score import BANDS
from fresh_wall import SEEDS
from goal_transfer_checkpoint import XY, cell_id, exact_inputs
from wall_goal_score import SOURCE, cols_center
from wall_train import LAYOUTS, SensoryPredictor, experience

EVENT = 6
HORIZON = 8
DELAY = 12
MODES = ("teacher","feedback","held","shuffle")
K_ATLAS=159913701
K_EVAL=159913729


def route(views, follow=True, wait_event=False, horizon=HORIZON):
    rows = np.tile(np.arange(1,19),2)
    delta = np.repeat([1,-1],18)
    heading = np.where(delta==1,0,2)
    closed = np.isin(rows,LAYOUTS["doorway"])
    start = np.where(delta==1,3,16)
    obs, poses, cmd = [],[],[]
    x = start.copy()
    for t in range(EVENT + horizon + 1):
        forward = (t<EVENT) or (t==EVENT and not wait_event) or (t>EVENT and follow)
        img = views[cell_id(np.column_stack([x,rows])),heading]
        this = np.zeros((len(x),156),dtype="float32")
        this[:,:147] = img
        this[:,147] = int(forward)
        this[np.arange(len(x)),148+heading] = 1.
        obs.append(this)
        poses.append(x.copy())
        cmd.append(forward)
        crosses = (x==np.where(delta==1,9,10))
        x = np.clip(x + delta * (forward & ~(closed&crosses)),1,18)
    return (torch.from_numpy(np.stack(obs)),np.stack(poses),
            rows, delta, heading, closed, np.array(cmd))


@torch.inference_mode()
def roll(model, x, mode):
    # First event uses the real input for every condition.
    h=x.new_zeros(x.shape[1],128)
    blank=torch.zeros_like(h)
    zs,preds=[],[]
    permutations=np.r_[np.roll(np.arange(18),5),18+np.roll(np.arange(18),5)]
    for t, chunk in enumerate(x):
        u=chunk.clone()
        if t>EVENT:
            if mode=="feedback":
                u[:,:147]=preds[-1].clamp(0.,1.)
            if mode=="held":
                u[:,:147]=x[EVENT,:,:147]
            if mode=="shuffle":
                u[:,:147]=chunk[permutations,:147]
        h=model.cell.forward_projected(model.cell.project_input(u),blank,h)
        pred=model.head(h)[:,:147]
        zs.append(h)
        preds.append(pred)
    return torch.stack(zs).numpy(), torch.stack(preds).numpy()


def stop_preference(pred, stay, advance):
    dd=np.square(stay-advance).mean(-1)
    good=dd>1e-10
    result=np.full(pred.shape[:-1],np.nan)
    dist=(np.square(pred-advance).mean(-1)-np.square(pred-stay).mean(-1))
    result[...,good]=dist[...,good]/dd[good]
    return result,good


def template_margin(pred, views, rows, heading, truex):
    nearest, correct, identifiable = [],[],[]
    for i,(r,h) in enumerate(zip(rows,heading,strict=True)):
        exact=views[(np.arange(18)*18)+(r-1),h,:]
        distances=cdist(pred[:,i],exact,"sqeuclidean")
        idx=distances.argmin(1)
        ground=truex[:,i]-1
        unique=np.sum(cdist(exact[ground],exact,"sqeuclidean") < 1e-12,axis=1) == 1
        uniq_prediction=(np.sort(distances,axis=1)[:,1]-distances.min(1))>1e-10
        nearest.append(np.where(uniq_prediction,idx+1,np.nan))
        correct.append(np.where(unique,(uniq_prediction & (idx==ground)).astype(float),np.nan))
        identifiable.append(unique)
    return np.array(nearest).T,np.array(correct).T,np.array(identifiable).T


def kproj(atlas, query):
    scale=np.median(pdist(atlas))
    k=np.exp(-cdist(atlas,atlas,"sqeuclidean")/(2*scale**2))
    cross=np.exp(-cdist(query,atlas,"sqeuclidean")/(2*scale**2))
    means=k.mean(0)
    ctr=k-means-means[:,None]+means.mean()
    x=cross-cross.mean(1,keepdims=True)-means+means.mean()
    e,v=eigh(ctr,subset_by_index=[len(ctr)-12,len(ctr)-1])
    assert e.min()>1e-12
    return x @ (v[:,::-1]/np.sqrt(e[::-1]))


def out_of_sample(atlas, eval_h, episodes):
    z=np.concatenate([eval_h,episodes.reshape(-1,128)])
    _,_,basis=np.linalg.svd(cols_center(atlas),full_matrices=False)
    p=(z-atlas.mean(0))@basis[:12].T
    k=kproj(atlas,z)
    d=squareform(pdist(eval_h))
    nh=sum(len(t) for t in eval_h)
    assert nh>0
    np.fill_diagonal(d,np.inf)
    reference=np.argsort(d,axis=1)[:,:12]
    rows=[]
    for method,a in (("PCA",p),("Kernel PCA",k)):
        for dim in (2,12):
            dv=squareform(pdist(a[:len(eval_h),:dim]))
            np.fill_diagonal(dv,np.inf)
            near=np.argsort(dv,axis=1)[:,:12]
            recall=np.mean([len(set(n)&set(q))/12 for n,q in zip(reference,near,strict=True)])
            rows.append(dict(method=method,dimension=dim,
                        rho=float(spearmanr(pdist(eval_h),pdist(a[:len(eval_h),:dim])).statistic),
                        neighbor_recall=float(recall)))
    shape=(*episodes.shape[:-1],12)
    return rows,p[len(eval_h):].reshape(shape),k[len(eval_h):].reshape(shape)


@torch.inference_mode()
def run(checkpoints,banks,out):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    views,_=exact_inputs("s1")
    assert views.min()>=0. and views.max()<=1.
    forward,pose,rows,dirs,heading,closed,cmd=route(views)
    hit,pose_hit,*_=route(views,follow=False,horizon=DELAY)
    wait,pose_wait,*_=route(views,follow=False,wait_event=True,horizon=DELAY)
    np.testing.assert_array_equal(hit[EVENT+1:,closed],wait[EVENT+1:,closed])
    np.testing.assert_array_equal(pose_hit[:,closed],pose_wait[:,closed])
    ac = np.arange(len(rows))
    x0=pose[EVENT]
    stay=views[cell_id(np.c_[x0,rows]),heading]
    go=views[cell_id(np.c_[x0+dirs,rows]),heading]
    pos_score,good=stop_preference(stay,stay,go)
    neg_score,_=stop_preference(go,stay,go)
    np.testing.assert_allclose(pos_score[good],1.)
    np.testing.assert_allclose(neg_score[good],-1.)
    poses=pose[EVENT+1:EVENT+HORIZON+1]
    t_true=forward[EVENT+1:EVENT+HORIZON+1,:,:147].numpy()
    _,correct,id_mask=template_margin(t_true,views,rows,heading,poses)
    assert np.nanmin(correct)==1.
    streams=[]
    for key,size in ((K_ATLAS,384),(K_EVAL,256)):
        x,*_=experience(views,"doorway","transparent",np.random.default_rng(key),length=96,batch=384)
        subset=np.random.default_rng(key+19).choice((96-20)*384,size,replace=False)
        streams.append((torch.from_numpy(x),subset))
    loc,forecasts,fidelity=[],[],[]
    mx=0.
    for seed in SEEDS:
        for arm in ("transparent","open"):
            model=SensoryPredictor().eval()
            pack=torch.load(checkpoints/f"doorway_{arm}_{seed}_600.pt",weights_only=True,map_location="cpu")
            model.load_state_dict(pack["model"])
            batch=np.load(banks/f"{arm}_{seed}.npy")
            _,_,source_basis=np.linalg.svd(cols_center(batch[0,SOURCE]),full_matrices=False)
            h_a,p_a=roll(model,hit,"teacher")
            h_b,p_b=roll(model,wait,"teacher")
            native=h_a[EVENT:,closed]-h_b[EVENT:,closed]
            by_mode=native@source_basis.T
            total=np.square(by_mode).sum(-1)
            for t,dist in enumerate(total):
                for j,key in enumerate(np.flatnonzero(closed)):
                    loc.append(dict(seed=seed,arm=arm,t=t,row=int(rows[key]),direction=int(dirs[key]),
                                    full=float(dist[j]),
                                    leading=float(np.square(by_mode[t,j,:12]).sum()),
                                    tail=float(np.square(by_mode[t,j,12:]).sum()),
                                    mid_tail=float(np.square(by_mode[t,j,16:40]).sum())))
            clips, projections=[],[]
            if arm=="transparent":
                atlas,ev=[model.states(x)[20:].numpy().reshape(-1,128)[keep] for x,keep in streams]
            for mode in MODES:
                h,pred=roll(model,forward,mode)
                if mode=="teacher":
                    verify=model.states(forward).numpy()
                    mx=max(mx,float(np.max(np.abs(h-verify))))
                    np.testing.assert_allclose(h,verify,atol=2e-5)
                    start_pred=pred[EVENT].copy()
                np.testing.assert_array_equal(start_pred,pred[EVENT])
                eval_=pred[EVENT:EVENT+HORIZON]
                nearest,goodf,eligible=template_margin(eval_,views,rows,heading,poses)
                evidence,allow=stop_preference(eval_,stay,go)
                assert np.array_equal(eligible,id_mask)
                for t in range(HORIZON):
                    for j in ac:
                        forecasts.append(dict(seed=seed,arm=arm,mode=mode,t=t+1,row=int(rows[j]),
                              direction=int(dirs[j]),blocked=bool(closed[j]),true_x=int(poses[t,j]),
                              decoded_x=nearest[t,j],template_correct=goodf[t,j],template_eligible=bool(eligible[t,j]),
                              stop_preference=evidence[t,j] if closed[j] else np.nan))
                clips.append(h)
            if arm=="transparent":
                episodes=np.stack(clips)
                f,p,k=out_of_sample(atlas,ev,episodes)
                fidelity.extend(dict(seed=seed,**row) for row in f)
                np.savez_compressed(out/f"trajectories_{seed}.npz",
                    pca=p,kernel_pca=k,native=episodes,atlas=atlas,evaluation_atlas=ev,positions=pose,
                    rows=rows,directions=dirs,blocked=closed,modes=np.array(MODES),event=EVENT)
    for name,table in (("same_pose",loc),("forecasts",forecasts),("fidelity",fidelity)):
        pd.DataFrame(table).to_csv(out/f"{name}.csv",index=False)
    (out/"checks.json").write_text(json.dumps(dict(tied_forecast_template_rows=int((~id_mask).sum()),
      template_steps=id_mask.size,stop_templates_positive_negative=bool(np.all(good)),
      same_pose_suffix_exact=True,max_teacher_reconstruction=mx,
      atlas_keys=[K_ATLAS,K_EVAL]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoints",type=Path)
    p.add_argument("banks",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.checkpoints,a.banks,a.out)
