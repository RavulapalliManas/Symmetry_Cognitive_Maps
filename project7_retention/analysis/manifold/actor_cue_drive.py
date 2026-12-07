"""Remove the temporal structure of the drive after a native cue write."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from actor_cue_transfer import family_rows


def drive(run):
    _, objective, schedule, seed = run.name.split("__")
    params = torch.load(run/"checkpoint_final.pt",map_location="cpu",weights_only=False)["model"]
    win,wrec,bias,actor,bout = (params[k].numpy() for k in (
        "backbone.W_in","backbone.W","backbone.bias","actor.weight","actor.bias"))
    with np.load(run/"bank_age_24.npz") as f:
        bank=dict(f)
    with np.load(run/"final_age_24_population.npz") as f:
        pop=dict(f)
    def step(projected, h, noise):
        z=projected+h@wrec.T
        return np.maximum((z-z.mean(-1,keepdims=True))/(z.std(-1,keepdims=True)+1e-4)+bias+noise,0)
    training=np.concatenate([pop["activity"][rows[2],:24]-pop["activity"][rows[0],:24]
                             for _,rows in family_rows(bank,"fitting")])
    _,_,v=np.linalg.svd(training,full_matrices=False)
    basis=v[:2].T
    for i in range(2):
        basis[:,i]*=np.sign(basis[np.abs(basis[:,i]).argmax(),i])
    order=np.random.default_rng(20261125541).permutation(np.arange(1,24))
    for family,rows in family_rows(bank,"testing"):
        inputs=np.concatenate((pop["visual_features"][rows],bank["signals"][rows]),axis=-1)
        projected=inputs@win.T
        noise=pop["noise"][rows]
        for condition,frames in (("native",range(1,24)),("permuted",order),("constant",[1]*87)):
            h=pop["activity"][rows,0].copy()
            for t,frame in enumerate([None,*frames]):
                if t:
                    h=step(projected[:,frame],h,noise[:,frame])
                if condition=="native":
                    np.testing.assert_allclose(h,pop["activity"][rows,t],rtol=1e-5,atol=4e-5)
                np.testing.assert_array_equal(h[[0,2]],h[[1,3]])
                difference=h[2]-h[0]
                xy=difference@basis
                length2=difference@difference
                query_h=step(projected[:,-1],h,noise[:,-1])
                logits=query_h@actor.T+bout
                target=bank["target"][rows]
                signed=logits[np.arange(4),target]-logits[np.arange(4),1-target]
                yield dict(objective=objective,schedule=schedule,seed=int(seed[4:]),
                           family=family,drive=condition,frame=t,x=xy[0],y=xy[1],
                           squared_length=length2,projected_squared_length=xy@xy,
                           margin=signed.mean(),correct=int((logits.argmax(1)==target).sum()))


if __name__=="__main__":
    runs=sorted(Path(sys.argv[1]).glob("moving_fixed_horizon__*__seed*"))
    assert len(runs)==18
    with open(sys.argv[2],"w",newline="") as f:
        writer=None
        for run in runs:
            for row in drive(run):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
