"""Coupled rotated paths and exact Fourier accounting for sensory forecast loss."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from correspondence_train import paths
from goal_transfer_checkpoint import DIRECTIONS, XY, cell_id, exact_inputs, images
from sensory_train import ARMS, SEEDS, STAGES, WORLDS, SensoryPredictor, sensors

KEYS=(156753201,156753249,156753287)
START=20
END=95


def modes(x):
    return np.fft.fft(x,axis=0)/len(x)


def energy(x):
    return np.square(np.abs(x)).sum(axis=-1, dtype=np.float64).mean(axis=(1,2))


def known_answers():
    rng=np.random.default_rng(156823)
    h=rng.normal(size=(4,10,3,9))
    w=rng.normal(size=(4,9))
    y=rng.normal(size=(4,10,3,4))
    z=modes(h)
    ref=(h[0]-h[1]+h[2]-h[3])/4
    np.testing.assert_allclose(z[2],ref,atol=2e-15)
    p=h@w.T
    np.testing.assert_allclose(modes(p),z@w.T,atol=1e-14)
    err=p-y
    np.testing.assert_allclose(energy(modes(err)).sum(),np.square(err).sum(-1).mean(),atol=1e-13)
    basis=np.linalg.svd(w,full_matrices=False)[2]
    np.testing.assert_allclose((ref@basis.T)@basis@w.T,ref@w.T,atol=1e-13)
    cases=np.array([1,-1,1,-1])[:,None,None,None]*np.ones((4,7,2,3))
    ev=energy(modes(cases))
    np.testing.assert_allclose(ev,[0.,0.,3.,0.],atol=1e-14)
    return True


def coupled(world,views,key):
    order=int(world[1])
    group=f"c{order}"
    x,loc=paths(views,np.random.default_rng(key+10000*order),length=96,batch=128)
    n,b=loc.shape
    rotations=cell_id(images(XY[loc.ravel()],group)).reshape(n,b,order)
    anchor=np.array([[8,8]])
    vectors=images(anchor+DIRECTIONS, group)-images(anchor, group)
    turns=np.argmax((vectors[:,:,None,:]==DIRECTIONS[None,None,:,:]).all(-1),axis=-1)
    hd=x[:,:,148:].argmax(-1)
    tape=[]
    for phase in range(order):
        here=rotations[:,:,phase]
        heading=turns[hd,phase]
        vision=views[here,heading]
        np.testing.assert_array_equal(vision,x[:,:,:147])
        if phase:
            assert np.all(heading!=hd)
        v=np.concatenate([vision,x[:,:,147:148],np.eye(4,dtype=np.float32)[heading]],axis=-1)
        tape.append(v)
    return np.stack(tape),rotations.transpose(2,0,1)


@torch.inference_mode()
def evaluate(model,base,loc,cues,lag,tag):
    order,n_paths=loc.shape[0],loc.shape[2]
    parity=order//2
    obs=np.concatenate([base,cues[loc]],axis=-1)
    by_step=obs.transpose(1,0,2,3).reshape(len(obs[0]),order*n_paths,-1)
    h0=model.states(torch.from_numpy(by_step.copy()))
    head=model.head(h0)[START:END].numpy().reshape(END-START,order,n_paths,-1).transpose(1,0,2,3)
    h=h0[START:END].numpy().reshape(END-START,order,n_paths,-1).transpose(1,0,2,3)
    target=np.concatenate([obs[:,:,:,0:147],obs[:,:,:,152:156]],axis=-1)[:,START+lag:END+lag]
    z=modes(h)
    wmode=modes(head)
    ymode=modes(target)
    residual=modes(head-target)
    # Check the identity in double precision so rounding is not a gate.
    check = h[:, :7, :11].astype(np.float64)
    direct = check[::2].mean(0) - check[1::2].mean(0)
    np.testing.assert_allclose(modes(check)[parity],.5*direct,atol=2e-15)
    bound = 4 * np.finfo(np.float32).eps * np.max(np.abs(check))
    np.testing.assert_allclose(z[parity,:7,:11],.5*direct,atol=bound,rtol=0.)
    # Independent Parseval check on the same native errors, accumulated in float64.
    error_check=(head[:, :7, :11]-target[:, :7, :11]).astype(np.float64)
    np.testing.assert_allclose(energy(modes(error_check)).sum(),
                               np.square(error_check).sum(-1).mean(),rtol=2e-14)
    assert not any_noninvariant_visual(ymode)
    assert np.max(np.abs(np.delete(ymode[:,:,:,147:], [0,parity],axis=0)),initial=0.)<1e-14
    if tag["sense"]!="conflict":
        assert np.max(np.abs(ymode[parity,:,:,147:]))==0.
    native_odor=model.head.weight[147:].detach().numpy()
    _,_,basis=np.linalg.svd(native_odor,full_matrices=False)
    projected=energy(z@basis.T)
    h_energy=energy(z)
    variance=float(np.square(h-h.mean((0,1,2),keepdims=True)).sum(-1).mean())
    act=cues[loc[0,START+lag:END+lag]].sum(-1)>0
    rows=[]
    plant=energy(ymode[:, :, :,147:])
    err=energy(residual[:,:, :,147:])
    for k in range(order):
        rows.append(dict(**tag,k=k,parity=(k==parity),path_count=n_paths,
                         latent_mode_variance=h_energy[k]/(variance if k else 1.),
                         latent_share_among_differences=h_energy[k]/max(h_energy[1:].sum(),1e-13),
                         odor_rowspace_fraction=projected[k]/max(h_energy[k],1e-13),
                         visual_target=energy(ymode[:,:,:,:147])[k]/147,
                         odor_target=plant[k]/4,
                         visual_prediction=energy(wmode[:,:,:,:147])[k]/147,
                         odor_prediction=energy(wmode[:,:,:,147:])[k]/4,
                         visual_residual=energy(residual[:,:,:,:147])[k]/147,
                         odor_residual=err[k]/4,
                         odor_delta_r2=1-err[k]/plant[k] if plant[k]>1e-12 else np.nan,
                         plume_fraction=act.mean()))
    return rows


def any_noninvariant_visual(target):
    return bool(np.max(np.abs(target[1:,:,:,:147]))>1e-13)


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert known_answers()
    rows=[]
    for world in WORLDS:
        views,_=exact_inputs(world)
        cues=sensors(world)
        tapes=[coupled(world,views,key) for key in KEYS]
        for seed in SEEDS:
            for arm,(sense,lag,joint) in ARMS.items():
                for step in STAGES:
                    f=args.checkpoints/f"{world}_{seed}_{arm}_{step}.pt"
                    checkpoint=torch.load(f,weights_only=True,map_location="cpu")
                    model=SensoryPredictor().eval()
                    model.load_state_dict(checkpoint["model"])
                    for key,(x,pos) in zip(KEYS,tapes,strict=True):
                        rows.extend(evaluate(model,x,pos,cues[sense],lag,dict(
                            world=world,seed=seed,arm=arm,sense=sense,step=step,key=key,
                            joint=joint)))
            print(world,seed,"rotation probes complete",flush=True)
    pd.DataFrame(rows).to_csv(args.out/"rotation_modes.csv",index=False)
    (args.out/"rotation_verification.json").write_text(json.dumps(dict(
        known_answers=True,rows=len(rows),path_keys=list(KEYS)),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoints",type=Path)
    p.add_argument("out",type=Path)
    run(p.parse_args())
