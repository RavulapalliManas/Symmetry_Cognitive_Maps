"""Read all age-24 cue trajectories at one common receiving state and query."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from actor_cue_transfer import check_twins, family_rows


def records(run):
    _, objective, schedule, seed = run.name.split("__")
    params = torch.load(run/"checkpoint_final.pt", map_location="cpu", weights_only=False)["model"]
    cell = "backbone.rnn.cell."
    input_weights, rec, bias, actor, actor_bias = (params[k] for k in
        (cell+"weight_ih", cell+"weight_hh", cell+"bias", "actor.weight", "actor.bias"))
    with np.load(run/"bank_age_24.npz") as f:
        bank = dict(f)
    with np.load(run/"final_age_24_population.npz") as f:
        pop = dict(f)
    for family, rows in family_rows(bank, "testing"):
        check_twins(bank, pop, rows, 24)
        hist = torch.from_numpy(pop["activity"][rows, :-1])
        torch.testing.assert_close(hist[[0,2]], hist[[1,3]], rtol=0, atol=0)
        dif = hist[2]-hist[0]
        lengths = dif.norm(dim=1)
        mid = (hist[2,-1]+hist[0,-1])/2
        target = torch.from_numpy(bank["target"][rows])
        signs = torch.from_numpy(bank["context"][rows,None]).float()*2-1
        query = torch.from_numpy(np.concatenate((pop["visual_features"][rows,-1],
                                                  bank["signals"][rows,-1]), axis=1))
        noise = torch.from_numpy(pop["noise"][rows,-1])
        for frame in range(24):
            length = lengths[frame]
            if length == 0 and lengths[-1] != 0:
                raise ValueError("Cannot match a zero direction to a nonzero endpoint")
            vector = dif[frame]*(lengths[-1]/length) if length else dif[frame]
            cosine = (dif[frame]@dif[-1]/(length*lengths[-1])).item() if length*lengths[-1] else None
            for direction,states in (("forward",mid+signs*vector/2), ("reverse",mid-signs*vector/2)):
                for feasible, hidden in ((False,states),(True,states.relu())):
                    z = query@input_weights.T + hidden@rec.T
                    final = ((z-z.mean(1,keepdim=True))/(z.std(1,unbiased=False,keepdim=True)+1e-4)
                             +bias+noise).relu()
                    logits = final@actor.T + actor_bias
                    if frame==23 and direction=="forward":
                        torch.testing.assert_close(final,torch.from_numpy(pop["activity"][rows,-1]),atol=4e-6,rtol=1e-5)
                    for i,trial in enumerate(rows):
                        yield dict(objective=objective,schedule=schedule,seed=int(seed[4:]),
                                   family=family,trial=int(trial),frame=frame,direction=direction,
                                   clipped=int(feasible),length=length.item(),final_length=lengths[-1].item(),
                                   cosine=cosine,target=target[i].item(),prediction=int(logits[i].argmax()),
                                   margin=(logits[i,target[i]]-logits[i,1-target[i]]).item())


if __name__=="__main__":
    runs=sorted(Path(sys.argv[1]).glob("moving_fixed_horizon__*__seed*"))
    assert len(runs)==18
    with open(sys.argv[2],"w",newline="") as f:
        writer=None
        for run in runs:
            for row in records(run):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
