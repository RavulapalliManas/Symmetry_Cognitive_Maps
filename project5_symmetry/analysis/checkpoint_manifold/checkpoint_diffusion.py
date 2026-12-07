"""Section 147. Diffusion maps and held-out goal prediction from saved checkpoint runs."""
import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr
import torch

from goal_transfer_checkpoint import (
    CHECKPOINTS, N, WORLDS, XY, bank, checkpoint_model, design,
    exact_inputs, features, reservoir_matrices,
)

K_VALUES=(8,12,20)
DIM=12
PHYSICAL=pdist(XY)
FAR=PHYSICAL>=4
HALF_TURN=squareform(np.minimum(squareform(PHYSICAL),cdist(XY,19-XY)),checks=False)
ADJ=squareform(PHYSICAL)==1


def diffusion(x,k):
    dist=squareform(pdist(x))
    np.fill_diagonal(dist,np.inf)
    ref=np.argsort(dist,axis=1,kind="stable")[:,:k]
    inds=np.arange(len(x))[:,None]
    radii=np.maximum(dist[inds,ref][:,-1],1e-12)
    affinity=np.zeros((len(x),len(x)))
    affinity[inds,ref]=np.exp(-np.square(dist[inds,ref])/(radii[:,None]*radii[ref]))
    affinity=np.maximum(affinity,affinity.T)
    components,labels=connected_components(affinity)
    largest=int(np.bincount(labels).max())
    if components != 1:
        return None,components,largest
    deg=affinity.sum(1)
    inv=deg**-.5
    markov=affinity/deg[:,None]
    np.testing.assert_allclose(markov.sum(1),1,atol=1e-13)
    np.testing.assert_allclose(deg@markov,deg,atol=1e-12)
    symmetric=(affinity*inv[:,None]*inv[None,:]+np.eye(len(x)))/2
    eig,v=eigh(symmetric,subset_by_index=[len(x)-DIM-1,len(x)-1])
    np.testing.assert_allclose(eig[-1],1,atol=1e-12)
    np.testing.assert_allclose(symmetric@v,v*eig,atol=1e-12)
    embed=v[:,-2:-DIM-2:-1]*inv[:,None]*eig[None,-2:-DIM-2:-1]**8
    assert np.isfinite(embed).all()
    return embed,components,largest


def pca(x):
    a=x-x.mean(0)
    n=len(a)
    eig,u=eigh(a@a.T,subset_by_index=[n-DIM,n-1])
    return u[:,::-1] * np.sqrt(np.maximum(0,eig[::-1]))


def rank(x,y):
    return float(spearmanr(x,y).statistic)


def embedding_metrics(x):
    distances=pdist(x)
    mat=squareform(distances)
    np.fill_diagonal(mat,np.inf)
    k4=np.argsort(mat,axis=1,kind="stable")[:,:4]
    numerator=np.sum(ADJ[np.arange(len(x))[:,None],k4],axis=1)
    return dict(physical_far=rank(distances[FAR],PHYSICAL[FAR]),
                half_turn_far=rank(distances[FAR],HALF_TURN[FAR]),
                physical_neighbor_recall=float(np.mean(numerator/ADJ.sum(1))))


def projection(x,goals):
    q,r=np.linalg.qr(x-x.mean(0))
    if np.min(np.abs(np.diag(r)))<1e-12:
        raise ValueError("Rank-deficient mode basis")
    centered=goals-goals.mean(1,keepdims=True)
    return (np.einsum("nd,gnf->gdf",q,centered)**2).sum(1)/(centered**2).sum(1)


def known_answers():
    rng=np.random.default_rng(852603)
    pos=(XY-9.5)/9
    x,y=pos.T
    sheet=np.c_[x,y,.45*np.sin(np.pi*x),.4*x*y,.25*y**2]
    sheet+=rng.normal(0,.012,sheet.shape)
    # Reassign whole 3x3 blocks; preserve exactly the original within-block geometry.
    tile=((XY-1)//3)@np.array([6,1])
    patch=np.empty(N,dtype=int)
    for dst,src in enumerate(rng.permutation(36)):
        dst_ids=np.flatnonzero(tile==dst)
        src_ids=np.flatnonzero(tile==src)
        patch[dst_ids]=src_ids
        np.testing.assert_array_equal(XY[dst_ids]-XY[dst_ids[:1]], XY[src_ids]-XY[src_ids[:1]])
    shuffle=rng.permutation(N)
    folded=np.c_[x*x-y*y, 2*x*y, .35*(x*x+y*y)]
    plants={"sheet":sheet,"patch_shuffle":sheet[patch],"shuffle":sheet[shuffle],"folded":folded}
    tests={}
    for k in K_VALUES:
        results={}
        for name,plant in plants.items():
            e,nc,largest=diffusion(plant,k)
            results[name]=dict(components=nc,largest=largest,
                               **(embedding_metrics(e) if e is not None else {}))
            if name=="sheet" and e is not None:
                mode=e[:,[0]].reshape(1,N,1)
                scores=projection(e,mode)[0,0],projection(e,mode[:,shuffle])[0,0]
                results[name]["own_mode"]=float(scores[0])
                results[name]["shuffled_mode"]=float(scores[1])
                assert scores[0]>.9999 and scores[1]<.3
        def score(name):
            return results[name].get("physical_far",float("inf"))
        accepted=(results["sheet"]["components"]==1 and score("sheet")>=.65
                  and all(score(n)<=.30 for n in ("patch_shuffle","shuffle")))
        tests[str(k)]={"passes":bool(accepted),"plants":results}
    return tests


def examine(geometry,goals,perm,tag,rows,targets,draw,show):
    a,c=geometry
    pa,pc=pca(a),pca(c)
    linear_metrics=dict(**tag,k=0,components_a=1,components_c=1,largest_a=N,largest_c=N,
                        embedding_agreement=rank(pdist(pa),pdist(pc)))
    linear_metrics.update({key+"_a":v for key,v in embedding_metrics(pa).items()})
    linear_metrics.update({key+"_c":v for key,v in embedding_metrics(pc).items()})
    rows.append(linear_metrics)
    for k in K_VALUES:
        u,nc,largest=diffusion(a,k)
        v,ncv,largestv=diffusion(c,k)
        both=u is not None and v is not None
        metrics=dict(**tag,k=k,components_a=nc,components_c=ncv,largest_a=largest,largest_c=largestv)
        if both:
            dm,dc=pdist(u),pdist(v)
            metrics.update(embedding_agreement=rank(dm,dc))
            metrics.update({key+"_a":value for key,value in embedding_metrics(u).items()})
            metrics.update({key+"_c":value for key,value in embedding_metrics(v).items()})
        rows.append(metrics)
        if k==12 and both and tag["model"]=="trained":
            value=projection(u,goals)
            sham=projection(u[perm],goals)
            linear=projection(pa,goals)
            for i,goalrow in enumerate(value):
                for j,family in enumerate(("shared","copy_specific")):
                    targets.append(dict(**tag,goal=i,family=family,diffusion=goalrow[j],
                                        pca=linear[i,j],shuffle=sham[i,j]))
        if k==12 and both and draw:
            show[draw]=u[:,:2]


def table(path,rows):
    col=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,col)
        w.writeheader()
        w.writerows(rows)


def run(repo,runs,out):
    torch.set_num_threads(4)
    out.mkdir(parents=True,exist_ok=True)
    known=known_answers()
    (out/"known_answers.json").write_text(json.dumps(known,indent=2)+"\n")
    print("Known answers",json.dumps(known,separators=(",",":")),flush=True)
    src=repo/"outputs/environment_memory/novel_goal_transfer"
    hashes=json.loads((src/"trained_provenance.json").read_text())["checkpoint_sha256"]
    with (src/"medium.csv").open() as f:
        recipes={r["world"]:ast.literal_eval(r["recipe"]) for r in csv.DictReader(f)
                 if r["model"]=="reservoir2000"}
    rows,targets,show=[],[],{}
    layouts={}
    for world,(n,_) in WORLDS.items():
        vision,_=exact_inputs(world)
        banks=[bank(vision,100216901+(i+1)*7113+int(world[1])*167) for i in (0,2)]
        layouts[world]=banks
        _,goal,_,perm=design(world)
        for seed in range(n):
            for step in CHECKPOINTS:
                path=runs/world/f"seed_{seed:02}"/f"ckpt_{step}.pt"
                assert sha256(path.read_bytes()).hexdigest()==hashes[f"{world}/{seed}/{step}"]
                model=checkpoint_model(path)
                reps=[features(x,y,500,model=model) for x,y in banks]
                label=f"s2_seed0_ckpt{step}" if world=="s2" and seed==0 and step in (5000,80000) else None
                examine(reps,goal,perm,dict(world=world,model="trained",seed=seed,step=step),
                        rows,targets,label,show)
        examine([features(x,y,152,mode="input") for x,y in banks],goal,perm,
                dict(world=world,model="input",seed=0,step=0),rows,targets,None,show)
        print(f"{world} checkpoint and input series complete",flush=True)
    for seed in (10,11,12):
        rec,u,_=reservoir_matrices(2000,seed)
        for world,banks in layouts.items():
            leak,rho,scale=recipes[world]
            reps=[features(x,y,2000,weights=(rec*rho,u,leak,scale),mode="reservoir") for x,y in banks]
            _,goal,_,perm=design(world)
            draw="s2_reservoir10" if world=="s2" and seed==10 else None
            examine(reps,goal,perm,dict(world=world,model="reservoir2000",seed=seed,step=0),
                    rows,targets,draw,show)
    table(out/"geometry.csv",rows)
    table(out/"goal_modes.csv",targets)
    np.savez_compressed(out/"display_embeddings.npz",xy=XY,**show)
    print(f"Finished {len(rows)} graph rows, {len(targets)} goal-mode rows, {len(show)} display maps")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","runs","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.repo,a.runs,a.output)
