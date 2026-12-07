"""Independent edge-set reconstruction and matched cue audit."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_replay import HORIZONS, SEEDS, TOPOLOGIES


def edge_sets():
    edges={}
    points=list(product(range(1,19),repeat=2))
    for x,y in points:
        a=(x,y)
        edges[a]={a}
        for b in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if b not in points:
                continue
            if {a[0],b[0]}=={9,10} and y not in {8,9,10,11}:
                continue
            edges[a].add(b)
    return edges


def independent(sequence, start, edges):
    pts=[tuple(c) for c in sequence.tolist()]
    vals=list(zip(pts,pts[1:]))
    count=[abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in vals]
    gates=[(a[0]<10)!=(b[0]<10) for a,b in vals]
    breach=[c and not (abs(a[0]-b[0])==1 and a[1]==b[1] and {a[0],b[0]}=={9,10}
                       and a[1] in {8,9,10,11}) for (a,b),c in zip(vals,gates)]
    inside=all(x in edges for x in pts)
    grid_valid=all(q in edges.get(p,set()) for p,q in vals)
    displacement=sum(abs(x-y) for x,y in zip(pts[0],pts[-1]))
    close=sum(abs(x-y) for x,y in zip(start,pts[0]))<2
    stalled=count.count(1)<4 or displacement<3
    good=close and inside and grid_valid and not stalled
    return dict(safe=good, stasis=stalled, exactly_stationary=all(x==0 for x in count),
                anchors=close, across=any(gates), good_cross=good and any(gates),
                n_cross=sum(gates),illegal=sum(breach),jumps=sum(x>1 for x in count),
                unit_steps=count.count(1),waits=count.count(0),displace=displacement,
                inside=inside,crossing_valid=any(gates) and not any(breach))


def run(root):
    scores=pd.read_csv(root/"scores/episodes.csv").query("seed>0").set_index(
        ["seed","topology","horizon","mode","decoder","trial"]).sort_index()
    edges=edge_sets()
    checked=0
    for seed in SEEDS:
        training=[json.loads((root/"checkpoints"/f"{t}_h{h}_{seed}.json").read_text())["metadata"]
                    for t,h in product(TOPOLOGIES,HORIZONS)]
        assert len({m[0]["initial"] for m in training})==1
        assert len({m[0]["weights"] for m in training})==1
        for j in (0,1,2):
            assert len({m[j]["tape"] for m in training})==1
        assert all(m[-1]["observed_blocked"]==0 for m in training[:2])
        assert training[2][-1]["observed_blocked"]==training[3][-1]["observed_blocked"]>0
        for topo,horizon in product(TOPOLOGIES,HORIZONS):
            with np.load(root/"scores"/f"{topo}_h{horizon}_{seed}.npz") as d:
                for mode in ("zero","noise","reset","frozen","teacher","time_shuffle"):
                    stored="zero" if mode=="time_shuffle" else mode
                    for suffix,decode in (("pred","prototype"),("ridge","ridge")):
                        paths=d[f"{stored}_{suffix}"]
                        if mode=="time_shuffle":
                            paths=paths[d["perm"]]
                        starts=d["true_repeat"] if mode in ("noise","teacher") else d["true_start"]
                        for i,st in enumerate(starts):
                            result=independent(paths[:,i],st,edges)
                            row=scores.loc[(seed,topo,horizon,mode,decode,i)]
                            assert all(v==row[k] for k,v in result.items()),(seed,mode,decode,i,result,row)
                            checked+=1
                if seed==1101:
                    activity=d["zero_native"][:6].reshape(-1,128).astype(float)
                    proto=d["prototypes"]
                    # Direct broadcasting on every fourth point to cross-check the fitted static decoder.
                    expected=d["zero_pred"][:6].reshape(-1,2)[::4]
                    manual=[]
                    for z in activity[::4]:
                        ix=np.square(proto-z).sum(-1).argmin()//4
                        manual.append((ix//18+1,ix%18+1))
                    np.testing.assert_array_equal(manual,expected)
    assert checked==len(scores)
    (root/"scores/verification.json").write_text(json.dumps(dict(
        episodes_reconstructed=checked,
        all_matched_training_tapes=True,static_decoder_independently_verified=True),indent=2))
    print(checked,"independent episode reconstructions")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    run(a.parse_args().root)
