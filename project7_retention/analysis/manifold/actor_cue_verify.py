"""Independent NumPy replay and full-population cue survival in the curriculum forks."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from map_dynamics.diagnostics import C2World
from map_dynamics.legacy import LegacyModules
from map_dynamics.series_tasks import FixedHorizonCueTask


def replay(root, legacy_path, output):
    task=FixedHorizonCueTask(C2World(LegacyModules(legacy_path)),horizon=24,cue_reliability=1.)
    original=pd.read_csv(root/"trials.csv")
    log=pd.read_csv(root/"training.csv")
    assert len(log)==1200 and len(original)==14400
    with output.open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["seed","arm","frame","family","norm","initial_norm","context_correct","query_correct",
                         "action_ones","target_margin"])
        for seed in (11,12,13):
            a=log[log.seed==seed]
            np.testing.assert_array_equal(a[a.arm=="broad"].route_key,a[a.arm=="sparse"].route_key)
            for arm in ("broad","sparse"):
                ages=a[a.arm==arm].age.to_numpy()
                assert (len(ages),ages.mean(),ages.var())==(200,16.,16.)
                saved=torch.load(root/f"{arm}_{seed}.pt",weights_only=False,map_location="cpu")
                rng=torch.Generator().manual_seed(20261125576)
                initial=(torch.rand(24,32,generator=rng)*saved["contract"]["hidden_init_sigma"]).numpy().repeat(4,axis=0)
                noise=(torch.randn(24,25,32,generator=rng)*saved["contract"]["noise_std"]).numpy().repeat(4,axis=0)
                win,rec,bias,act,ab=(saved["model"][k].numpy() for k in (
                    "backbone.rnn.cell.weight_ih","backbone.rnn.cell.weight_hh","backbone.rnn.cell.bias","actor.weight","actor.bias"))
                def step(inp,h,eps):
                    v=inp + h@rec.T
                    return np.maximum((v-v.mean(1,keepdims=True))/(v.std(1,keepdims=True)+1e-4)+bias+eps,0)
                for age in range(25):
                    batch=task.batch(24,age,20261125575)
                    x=np.concatenate((batch.agent.obs,batch.agent.motion),axis=2)@win.T
                    h=initial
                    hist=[]
                    for t in range(25):
                        h=step(x[:,t],h,noise[:,t])
                        hist.append(h)
                    meta=batch.analyst
                    rows=original[(original.seed==seed)&(original.arm==arm)&(original.age==age)]
                    logits=h@act.T+ab
                    np.testing.assert_array_equal(logits.argmax(1),rows.prediction)
                    np.testing.assert_array_equal(np.c_[meta.family,meta.context,meta.query,meta.target],
                                                  rows[["family","context","query","target"]])
                    margin=logits[np.arange(96),meta.target]-logits[np.arange(96),1-meta.target]
                    np.testing.assert_allclose(margin,rows.margin,atol=8e-5,rtol=1e-5)
                    if age!=24: continue
                    for t,h in enumerate(hist[:-1]):
                        clean=h.reshape(24,2,2,32)[:,:,0]
                        diff=np.linalg.norm(clean[:,0]-clean[:,1],axis=1)
                        if t==0: start=diff.copy()
                        decoded=np.empty((24,2),dtype=int)
                        for k in (0,1):
                            test=np.arange(24)%2==k
                            prototypes=clean[~test].mean(axis=0)
                            decoded[test]=np.square(clean[test,:,None]-prototypes).sum(-1).argmin(-1)
                        after=step(x[:,-1],h,noise[:,-1])@act.T+ab
                        choice=after.argmax(1)
                        signed=after[np.arange(96),meta.target]-after[np.arange(96),1-meta.target]
                        for fam in range(24):
                            mask=meta.family==fam
                            writer.writerow([seed,arm,t,fam,diff[fam],start[fam],
                                sum(decoded[fam]==[0,1]),sum(choice[mask]==meta.target[mask]),
                                sum(choice[mask]),signed[mask].mean()])


if __name__=="__main__":
    replay(*(Path(s) for s in sys.argv[1:]))
