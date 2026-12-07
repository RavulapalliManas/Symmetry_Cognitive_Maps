"""Exact conditional pixel means under the exploratory pose dynamics."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from goal_transfer_checkpoint import DIRECTIONS, N, XY, cell_id, exact_inputs
from score_replay import cues, evolve
from train_replay import HORIZONS, SEEDS, TOPOLOGIES
from wall_train import LAYOUTS, SensoryPredictor, blocked


def expected(views, wall):
    xy=np.repeat(XY,4,axis=0)
    head=np.tile(np.arange(4),N)
    future=[]
    probability=np.array([.15,.15,.60,.10])
    for action in range(4):
        if action==2:
            prop=np.clip(xy+DIRECTIONS[head],1,18)
            bad=blocked(xy,prop,"doorway") if wall else np.zeros(len(xy),bool)
            i=cell_id(np.where(bad[:,None],xy,prop))
        else:
            i=cell_id(xy)
        direction=(head+int(action==1)-int(action==0))%4
        future.append(4*i+direction)
    future=np.stack(future)
    image=views.reshape(-1,147).astype(float)
    means=[image]
    moments=[image**2]
    for _ in range(4):
        means.append(np.einsum("a,aij->ij", probability,means[-1][future]))
        moments.append(np.einsum("a,aij->ij", probability,moments[-1][future]))
    one=sum(p*image[j] for j,p in zip(future,probability,strict=True))
    np.testing.assert_allclose(one,means[1],atol=1e-15)
    return np.stack(means),np.stack(moments)


@torch.inference_mode()
def run(checkpoints,out):
    torch.set_num_threads(2)
    views,_=exact_inputs("s1")
    inp,pose,h=cues(views)
    ids=cell_id(pose)*4+h
    wall,varw=expected(views,True)
    op,varo=expected(views,False)
    keep=np.isin(pose[:,1],LAYOUTS["doorway"])
    labels=(wall[:,ids],op[:,ids])
    moments=(varw[:,ids],varo[:,ids])
    stable=labels[0][:1]
    select=(slice(1,None),keep,slice(None))
    delta=(labels[0]-labels[1])[select]
    energy=(delta**2).sum()
    assert energy>.1
    np.testing.assert_array_equal(labels[0][0],labels[1][0])
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"exact_means.npz",cue_poses=pose,wall_mean=labels[0],open_mean=labels[1],
                        wall_second=moments[0],open_second=moments[1])
    rows=[]
    for s,t,horizon in product(SEEDS,TOPOLOGIES,HORIZONS):
        checkpoint=checkpoints/f"{t}_h{horizon}_{s}_600.pt"
        model=SensoryPredictor().eval()
        model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu")["model"])
        native=evolve(model,model.states(inp)[-1])
        pred=model.head(native[:5])[...,:147].numpy()
        n=0 if t=="doorway" else 1
        truth=labels[n]
        grad=np.sum((pred[select]-labels[1][select])*delta)/energy
        for t0,(p,y,m,other) in enumerate(zip(pred,truth,moments[n],labels[1-n],strict=True),1):
            irreducible=(m-y**2).mean(-1)
            assert np.min(irreducible)>=-1e-12
            rows.append(dict(seed=s,topology=t,horizon=horizon,step=t0,projection_wall=float(grad),
                  mean_error=float(((p-y)[keep]**2).mean()),
                  persistence_error=float(((stable[0]-y)[keep]**2).mean()),
                  oracle_other_mse=float(((other-y)[keep]**2).mean()),
                  irreducible=float(irreducible[keep].mean())))
    pd.DataFrame(rows).to_csv(out/"expectations.csv",index=False)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("checkpoints",type=Path);a.add_argument("out",type=Path)
    b=a.parse_args()
    run(b.checkpoints,b.out)
