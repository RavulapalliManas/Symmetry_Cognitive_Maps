"""Per-network source rows for temporal decay, three-map geometry, and cue interventions."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from atlas_metrics import lattice


def write(path, rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def movement(file,xyz):
    data=np.load(file)
    loss=1 if file.stem.startswith("r3_roomaux") else int(file.stem.split("_")[2][1:])
    report=data["logit"]
    edges,_=lattice(xyz)
    i,j=np.where(np.triu(edges))
    rows=[]
    for k,chart in enumerate(data["charts"].astype(float)):
        # R, P, F, H: context, terminal pose, independent path, unit.
        a,b,n=chart
        u=b-a
        v=n-a
        delta=np.linalg.norm(u,axis=-1)
        edge=(a[i]-a[j])
        unit=np.sqrt(np.mean(np.sum(edge[:,0]*edge[:,1],-1)))
        row=dict(seed=int(file.stem.split("_")[-1][1:]),room_loss=loss,closed_walk_steps=(0,64,256)[k],
                 ab_gap_edge=np.median(delta)/unit,an_gap_edge=np.median(np.linalg.norm(v,axis=-1))/unit,
                 off_chord_over_gap=np.nan,rank1=np.nan,rank2=np.nan,translation_an=np.nan,
                 shape_naive=np.nan,shape_ceiling=np.nan,naive_readout=np.nan,cue_correct=np.nan)
        if loss:
            coord=(v*u).sum(-1)/delta**2
            off=v-coord[...,None]*u
            row["off_chord_over_gap"]=np.median(np.linalg.norm(off,axis=-1)/delta)
            row["naive_readout"]=np.median(expit(report[k,2]))
            cued=data["cued_logit"]
            row["cue_correct"]=np.mean([np.mean(cued[:,0,2]<0),np.mean(cued[:,1,2]>0)])
            scores=np.zeros(3)
            checker=xyz[:,:2].sum(1)%2==0
            for test in (checker,~checker):
                for fold in (0,1):
                    fit=chart[:,~test,fold].mean(1)
                    fit-=fit.mean(0)
                    _,_,vt=np.linalg.svd(fit,full_matrices=False)
                    z=chart[:,test,1-fold]
                    z=z-z.mean(0)
                    variance=np.square(z).sum()
                    scores[:2]+=np.cumsum(np.square(np.einsum("rpu,ku->rpk",z,vt[:2])).sum((0,1)))/variance
                    pred=(n-a)[~test,fold].mean(0)
                    obs=(n-a)[test,1-fold]
                    scores[2]+=1-np.square(obs-pred).sum()/np.square(obs).sum()
            row["rank1"],row["rank2"],row["translation_an"]=scores/4
        values=[]
        ceilings=[]
        for h in range(4):
            ix=xyz[:,2]==h
            values.append(spearmanr(pdist(a[ix,0]),pdist(n[ix,1])).statistic)
            ceilings.append(spearmanr(pdist(a[ix,0]),pdist(a[ix,1])).statistic)
        row["shape_naive"]=np.mean(values)
        row["shape_ceiling"]=np.mean(ceilings)
        rows.append(row)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("atlas","dynamics","third","move","transfer","out"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    xyz=np.load(args.atlas/"paths.npz")["xyz"]
    times=[]
    for file in sorted(args.dynamics.glob("*.npz")):
        tag,width,weight,seed=file.stem.split("_")
        gap=np.sqrt(np.load(file)["squared_delta"].astype(float).mean(1))
        for t,v in enumerate(gap):
            times.append(dict(width=int(width[1:]),room_loss=int(weight[1:]),seed=int(seed[1:]),
                              time=t,room_distance=v,cue_fraction=v/gap[0]))
    write(args.out/"pose_atlas_decay.csv",times)
    movement_rows=[r for f in sorted(args.move.glob("*.npz")) for r in movement(f,xyz)]
    write(args.out/"pose_atlas_three_maps.csv",movement_rows)
    chord=[]
    for file in sorted(args.third.glob("*.npz")):
        z=np.load(file)
        seed=int(file.stem.split("_")[-1][1:])
        assert z["start_mass"]>0
        for k,t in enumerate(z["t"]):
            for f,family in enumerate(("mean","walk0","walk7")):
                dist=z["dist"][k,f]/z["gap"][k,f,None,:,None]
                for dose in range(9):
                    ref=dist[dose].argmin(-1)
                    chord.append(dict(seed=seed,time=t,source=family,fraction=dose/8,
                                      outcome_a=(ref==0).mean(),outcome_b=(ref==1).mean(),outcome_naive=(ref==2).mean(),
                                      max_min_distance=dist[dose].min(-1).max(),median_naive_prob=np.median(expit(z["logits"][k,f,9])),
                                      max_cycle_error=np.max(z["period_error"][f,dose]/z["gap"][-1,f])))
    write(args.out/"pose_atlas_chords.csv",chord)
    transfer=[]
    for file in sorted(args.transfer.glob("*.npz")):
        data=np.load(file)
        ds=data["normalized_distance"]
        hit=(ds.argmin(-1)==2).mean(1)
        transfer.append(dict(seed=int(file.stem.split("_")[-1][1:]),chord=hit[3],transfer=hit[4],
                             random=hit[5:].mean(),max_naive_distance=ds[4,:,2].max(),
                             median_naive_distance=np.median(ds[4,:,2]),
                             max_logit_error=np.abs(data["start_logit"][2:]-data["start_logit"][2]).max(),
                             max_norm_error=np.abs(data["edit"][5:]-data["edit"][4]).max()))
    write(args.out/"pose_atlas_transfer.csv",transfer)
