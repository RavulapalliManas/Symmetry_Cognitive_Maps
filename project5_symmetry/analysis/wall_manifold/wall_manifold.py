"""Compare boundary cues and actual transitions in full and reduced state spaces."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata, spearmanr
import torch

from checkpoint_diffusion import diffusion
from correspondence_score import isomap, plants
from goal_transfer_checkpoint import N, XY, cell_id, exact_inputs
from pca_copy import pc_scores
from wall_train import ARMS, LAYOUTS, SEEDS, STAGES, SensoryPredictor, experience, render

KEYS=(157_689_101,157_689_129)


def geometry(layout):
    x=XY[:,0]
    y=XY[:,1]
    rows=np.arange(1,19)
    left=cell_id(np.c_[np.full(18,9),rows])
    right=cell_id(np.c_[np.full(18,10),rows])
    cut=np.isin(rows,LAYOUTS[layout])
    adjacency=cdist(XY,XY,"cityblock")==1
    adjacency[left[cut],right[cut]]=False
    adjacency[right[cut],left[cut]]=False
    geod=shortest_path(adjacency.astype(float),directed=False,unweighted=True)
    expected=1+2*np.min(np.abs(rows[:,None]-rows[~cut]),axis=1)
    np.testing.assert_array_equal(geod[left,right],expected)
    assert np.isfinite(geod).all()
    same=np.triu((cdist(XY,XY,"cityblock")==1)&((x<=9)[:,None]==(x<=9)[None,:]),1)
    a,b=np.where(same)
    index=np.triu_indices(N,1)
    geo=geod[index]
    euclid=pdist(XY)
    return (left,right,cut,expected,a,b,rankdata(geo),rankdata(euclid),index)


def residual(y,x):
    return y-x@np.linalg.lstsq(x,y,rcond=None)[0]


def distance_metrics(z, geom, raw):
    left,right,cut,detour,a,b,geo,euc,index=geom
    jump=np.linalg.norm(z[left]-z[right],axis=1)
    scale=np.median(np.linalg.norm(z[a]-z[b],axis=1))
    gap=jump/max(scale,1e-13)
    ind=np.c_[np.ones(len(euc)),euc,rankdata(pdist(raw))]
    partial=np.corrcoef(residual(geo,ind),residual(rankdata(pdist(z)),ind))[0,1]
    return dict(seam_rho=float(spearmanr(detour,gap).statistic) if np.std(gap)>1e-10 else 0.,
                seam_gap=float(gap[cut].mean()-gap[~cut].mean()),
                geodesic_partial=float(partial)),gap


def geometry_plants(geo, raw, detour_code):
    results = {}
    for name, features in (("flat", XY.astype(float)), ("geodesic", detour_code)):
        reductions = {
            "full": features,
            "PCA": pc_scores(features)[0],
            "diffusion": diffusion(features, 12)[0],
            "Isomap": isomap(features)[0],
        }
        for method, embedding in reductions.items():
            metrics, _ = distance_metrics(embedding, geo, raw)
            results[f"{name}_{method}"] = metrics
    return results


def known(views, method_checks=None):
    instrument=plants()
    assert instrument["diffusion"]["12"]["passes"] and instrument["Isomap"]["physical_gate"]
    tests={}
    for layout in LAYOUTS:
        geom=geometry(layout)
        left,right,wall,expected,a,b,_,_,_=geom
        euclidean=np.column_stack([XY,np.cos(.3*XY)])
        flat=XY.astype(float)
        ideal=cdist(XY,XY,"cityblock")==1
        ideal[left[wall],right[wall]]=False
        ideal[right[wall],left[wall]]=False
        g=shortest_path(ideal.astype(float),directed=False,unweighted=True)
        # Range-to-anchor code is a known positive for detour geometry.
        g_code=g[:,np.arange(0,N,19)]
        c,x=distance_metrics(flat,geom,euclidean)
        d,y=distance_metrics(g_code,geom,euclidean)
        assert abs(c["seam_gap"])<1e-12
        assert d["seam_gap"]>.40 and d["seam_rho"]>.70
        if method_checks is not None:
            method_checks[layout] = geometry_plants(geom, euclidean, g_code)
        key=15766731
        baseline=[experience(views,layout,arm,np.random.default_rng(key),length=96,batch=128)
                  for arm in ARMS]
        assert len({b[3] for b in baseline})==1
        for i,j in ((0,1),(2,3)):
            np.testing.assert_array_equal(baseline[i][1],baseline[j][1])
            np.testing.assert_array_equal(baseline[i][0][:,:,:152],baseline[j][0][:,:,:152])
        assert baseline[2][2].sum()>0 and baseline[0][2].sum()==0
        tests[layout]=dict(flat_gap=c["seam_gap"],geodesic_gap=d["seam_gap"],
                          geodesic_rank=d["seam_rho"],paths_check=True)
    return tests


def mean_states(z,ids):
    h=z.shape[-1]
    out=np.zeros((N,h),dtype=np.float64)
    counts=np.bincount(ids.ravel(),minlength=N)
    assert counts.min()>0,(counts.min(),len(ids))
    np.add.at(out,ids.ravel(),z.reshape(-1,h))
    return out/counts[:,None]


@torch.inference_mode()
def encode(m,batch,views,geom):
    x,ids,act,_=batch
    y=ids[20:-1]
    h=m.states(torch.from_numpy(x))
    state=mean_states(h[20:-1].numpy(),y)
    p=m.head(h)[20:-1,:,:147].numpy()
    hd=x[20:-1,:,148:152].argmax(-1)
    forward=x[20:-1,:,147]>0
    loc=XY[y]
    dirx=np.take(np.array([1,0,-1,0]),hd)
    from_left=(loc[:,:,0]==9)&(dirx==1)
    from_right=(loc[:,:,0]==10)&(dirx==-1)
    in_wall=np.take(geom[2],loc[:,:,1]-1)
    idx=(from_left|from_right)&in_wall&forward
    y0=loc[idx]
    headings=hd[idx]
    pd=p[idx]
    to=y0.copy()
    to[:,0]+=dirx[idx]
    stay,go=views[cell_id(y0),headings],views[cell_id(to),headings]
    diff=np.square(stay-go).mean(1)
    ok=diff>1e-10
    score=(np.square(pd-go).mean(1)-np.square(pd-stay).mean(1))
    assert ok.sum()>5
    return state,float(np.mean(score[ok]/diff[ok])),int(ok.sum())


def inspect(data,raw,geom,info):
    de,n,largest=diffusion(data,12)
    iso,n2,b,neg=isomap(data)
    all_rows,edges=[],[]
    for name,array,c in (("full",data,1),("PCA",pc_scores(data)[0],1),
                         ("diffusion",de,n),("Isomap",iso,n2)):
        row=dict(**info,method=name,components=c)
        if array is not None:
            mm,dy=distance_metrics(array,geom,raw)
            row.update(mm)
            for idx,value in enumerate(dy):
                edges.append(dict(**info,method=name,seam_row=idx+1,value=value,
                                  detour=int(geom[3][idx]),closed=bool(geom[2][idx])))
        all_rows.append(row)
    return all_rows,edges


def paired_effects(data):
    result=[]
    for (world,step,method),sub in data[data.seed>0].groupby(["layout","step","method"]):
        for metric in ("seam_gap","seam_rho","geodesic_partial","stop_preference"):
            a=sub.groupby(["seed","arm"])[metric].mean().unstack()
            for name,v in dict(
                blocking_blind=a.transparent-a.open, blocking_visible=a.solid-a.marker,
                visibility_open=a.marker-a.open, visibility_solid=a.solid-a.transparent,
                interaction=a.solid-a.marker-a.transparent+a.open).items():
                z=v.dropna()
                result.append(dict(layout=world,step=step,method=method,metric=metric,contrast=name,
                                   n=len(z),median=z.median(),mean=z.mean(),
                                   positive=int(z.gt(0).sum())))
    return pd.DataFrame(result)


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    views,_=exact_inputs("s1")
    args.out.mkdir(exist_ok=True)
    method_checks = {}
    audits = known(views, method_checks)
    (args.out/"known_answers.json").write_text(json.dumps(audits,indent=2))
    (args.out.parent/"geometry_method_plants.json").write_text(json.dumps(method_checks,indent=2))
    whole,edges=[],[]
    for name in LAYOUTS:
        geom=geometry(name)
        for arm,(hard,vis) in ARMS.items():
            batches=[experience(views,name,arm,np.random.default_rng(k),length=96,batch=128)
                     for k in KEYS]
            sensor=render(name) if vis else np.zeros((N,4),dtype=np.float32)
            # Uniform pose averages, independent of visitation and head-direction statistics.
            current=np.c_[views.mean(1),sensor.mean(1)]
            for bank,(x,ids,_,_) in enumerate(batches):
                empirical=mean_states(x[20:-1],ids[20:-1])
                results,e=inspect(empirical,current,geom,dict(
                    layout=name,arm=arm,seed=-1,step=0,bank=bank,
                    stop_preference=np.nan,approaches=0))
                whole.extend(results);edges.extend(e)
            for seed in SEEDS:
                for step in STAGES:
                    filename=Path(f"{name}_{arm}_{seed}_{step}.pt")
                    m=torch.load(args.checkpoints/filename,weights_only=True,map_location="cpu")
                    model=SensoryPredictor().eval()
                    model.load_state_dict(m["model"])
                    arrays=[]
                    for bank,t in enumerate(batches):
                        z,move,count=encode(model,t,views,geom)
                        a,e=inspect(z,current,geom,dict(layout=name,arm=arm,seed=seed,step=step,
                                                        bank=bank,stop_preference=move,approaches=count))
                        whole.extend(a);edges.extend(e)
                        arrays.append(z)
                    np.savez_compressed(args.out/filename.with_suffix(".npz"),
                                        states=np.stack(arrays),solid_seam_length=geom[3],
                                        left=geom[0],right=geom[1],condition=arm,
                                        source_weights=m["weights"])
            print(name,arm,"scored",flush=True)
    w=pd.DataFrame(whole)
    assert not w.duplicated(["layout","arm","seed","step","bank","method"]).any()
    w.to_csv(args.out/"metrics.csv",index=False)
    pd.DataFrame(edges).to_csv(args.out/"seam_pairs.csv",index=False)
    paired_effects(w).to_csv(args.out/"paired_effects.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoints",type=Path)
    p.add_argument("out",type=Path)
    run(p.parse_args())
