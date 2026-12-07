"""Fresh awake calibration with a static learned classifier and independent image check."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch
from torch import nn

from goal_transfer_checkpoint import XY, cell_id, exact_inputs
from score_replay import cues, reference, score_paths
from train_replay import ARMS, HORIZONS, SEEDS, TOPOLOGIES
from wall_train import SensoryPredictor, experience

TAPE_KEYS=(160910031,160910047)
CUE_FIT_KEYS=(160918037,160918071)
CUE_TEST_KEYS=(160929011,160929029)


def frames(p,views):
    s=p.shape[:-1]
    x=p.reshape(-1,147)
    table=views.reshape(-1,147)
    vs=[]
    errs=[]
    for j in range(0,len(x),256):
        z=cdist(x[j:j+256],table,"sqeuclidean")/147
        idx=z.argmin(1)
        clos=z[np.arange(len(z)),idx]
        same=idx[:,None]//4 == (np.arange(len(table))//4)[None,:]
        unique=(same | (z>clos[:,None]+1e-11)).all(1)
        xy=XY[idx//4].copy()
        xy[~unique]=-1
        vs.append(xy)
        errs.extend(clos.tolist())
    return np.concatenate(vs).reshape((*s,2)),np.array(errs).reshape(s)


def fit_classifier(h,len_range,y):
    torch.manual_seed(160900113)
    net=nn.Sequential(nn.Linear(128,256),nn.ReLU(),nn.Linear(256,324))
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    g=torch.Generator().manual_seed(160900137)
    for epoch in range(7):
        for j in torch.randperm(len(h),generator=g).split(len_range):
            p=net(h[j])
            loss=nn.functional.cross_entropy(p,y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def measures(path,truth):
    d=np.abs(path-truth).sum(-1)
    s=score_paths(path,truth[0])
    return dict(exact=float((d==0).mean()),within_one=float((d<=1).mean()),safe=float(s["safe"].mean()))


def run(root,seeds):
    out=root/"repair"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    views,_=exact_inputs("s1")
    z,start,hd=cues(views)
    tapes=[]
    cue_data={}
    for j,(t,key) in enumerate(zip(TOPOLOGIES,TAPE_KEYS,strict=True)):
        x,i,_,_=experience(views,"doorway",ARMS[t],np.random.default_rng(key),length=96,batch=768)
        sample=np.random.default_rng(key+83).choice((96-20)*768,18432,replace=False)
        tapes.append((torch.from_numpy(x),i[20:].ravel()[sample],sample))
        for name,keys,reps in (("fit",CUE_FIT_KEYS,8),("val",CUE_TEST_KEYS,4)):
            a=np.tile(np.arange(len(start)),reps)
            drives,xyz=reference(views,start[a],hd[a],t,keys[j])
            cue_data[t,name]=(torch.cat([z[:,a],drives]),np.concatenate([start[a][None],xyz]),drives)
    status,offline,spatial=[],[],[]
    for s,t,horizon in product(seeds,TOPOLOGIES,HORIZONS):
        name=f"{t}_h{horizon}_{s}"
        m=SensoryPredictor().eval()
        ck=torch.load(root/"checkpoints"/f"{name}_600.pt",weights_only=True,map_location="cpu")
        m.load_state_dict(ck["model"])
        tensors,labels=[],[]
        with torch.no_grad():
            for x,pos,q in tapes:
                tensors.append(m.states(x)[20:].reshape(-1,128)[q])
                labels.append(torch.from_numpy(pos))
            for topo in TOPOLOGIES:
                awake,truth,_=cue_data[topo,"fit"]
                tensors.append(m.states(awake)[7:].reshape(-1,128))
                labels.append(torch.as_tensor(cell_id(truth[1:]).ravel()))
        d=fit_classifier(torch.cat(tensors),384,torch.cat(labels))
        tag=dict(seed=s,topology=t,horizon=horizon)
        arrays={}
        with torch.no_grad():
            for world in TOPOLOGIES:
                x,truth,frames_actual=cue_data[world,"val"]
                y=m.states(x)[6:]
                candidate=XY[d(y).argmax(-1).numpy()]
                status.append(dict(**tag,world=world,method="MLP",**measures(candidate,truth)))
                labels_actual,dist=frames(frames_actual[...,:147].numpy(),views)
                real=np.concatenate([truth[:1],labels_actual])
                status.append(dict(**tag,world=world,method="exact_frames",**measures(real,truth),
                                   median_template_mse=float(np.median(dist))))
                # The first prediction uses the cue's final wait. The scorer knows the true start.
                p=m.head(y[:-1])[...,:147].numpy()
                winner,error=frames(p,views)
                image=np.concatenate([truth[:1],winner])
                status.append(dict(**tag,world=world,method="wake_forecasts",**measures(image,truth),
                                  median_template_mse=float(np.median(error))))
            with np.load(root/"scores"/f"{name}.npz") as raw:
                for mode,key in (("zero","true_start"),("noise","true_repeat")):
                    z0=torch.as_tensor(raw[f"{mode}_native"])
                    start0=raw[key]
                    path=XY[d(z0).argmax(-1).numpy()]
                    printpath=score_paths(path,start0)
                    for i in range(len(start0)):
                        offline.append(dict(**tag,mode=mode,method="MLP",trial=i,
                                            **{name:v[i].item() for name,v in printpath.items()}))
                    pred=m.head(z0[:-1])[...,:147].numpy()
                    cell,metric=frames(pred,views)
                    proj=np.concatenate([start0[None],cell])
                    code=score_paths(proj,start0)
                    for i in range(len(start0)):
                        offline.append(dict(**tag,mode=mode,method="generated_frames",trial=i,
                                      **{name:v[i].item() for name,v in code.items()}))
                    for step in range(1,len(proj)):
                        spatial.append(dict(**tag,mode=mode,step=step,
                          median_template_mse=float(np.median(metric[step-1])),
                          ambiguous_fraction=float((cell[step-1,:,0]<0).mean())))
                    arrays.update({f"{mode}_mlp":path,f"{mode}_images":proj,f"{mode}_mse":metric})
        np.savez_compressed(out/f"{name}.npz",**arrays)
        torch.save(d.state_dict(),out/f"{name}_classifier.pt")
        print(name,"fresh decoder calibrated",flush=True)
    suf=f"{seeds[0]}"
    for k,v in (("wake",status),("offline",offline),("template_errors",spatial)):
        pd.DataFrame(v).to_csv(out/f"{k}_{suf}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    a=p.parse_args()
    run(a.root,a.seeds)
