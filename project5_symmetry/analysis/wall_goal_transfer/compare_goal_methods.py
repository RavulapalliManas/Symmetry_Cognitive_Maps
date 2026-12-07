"""Common-source-fit sensitivity across full, PCA and Gaussian-kernel readouts."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from wall_goal_score import TARGET, SOURCE, match, three_grams, readout, wall_coefs, coefficient
from wall_train import LAYOUTS, SEEDS

METHODS = ("full","PCA","RBF")
ROLES = ("blocking","reservoir")


def compare(root, banks):
    rows=[]
    for layout in LAYOUTS:
        results = root/layout/"blind_attempted"
        spec = dict(np.load(banks/f"{layout}_design.npz"))
        base = banks/f"{layout}_blind_attempted"
        tune = json.loads((results/"reservoir.json").read_text())["recipe"]
        truth=spec["wall"][:,24:]
        v = truth[SOURCE].var(0)
        delta = wall_coefs(spec)
        for seed in SEEDS:
            inputs = [np.load(base/f"{n}.npy") for n in (f"transparent_{seed}_600",f"res_{seed}_{tune}")]
            tagged = []
            for (role, a), method in product(zip(ROLES,inputs),METHODS):
                grams, _ = three_grams(*a,method)
                tagged.append((role,method,readout(grams,spec)))
            cal, ok, gains=match([r for _,_,r in tagged])
            for (role, method, read),gain in zip(tagged,gains,strict=True):
                q = np.zeros((10,3))
                reg = read["ridge"]
                for i,(p,_,tr,vc,t) in enumerate(read["pool"]):
                    mu=truth[SOURCE[tr]].mean(0)
                    qpred=mu+gain*(p[reg,len(vc):,24:]-mu)
                    err = (qpred-truth)**2/v
                    q[i]=[err[SOURCE[t]].mean(), err[TARGET].mean(), coefficient(qpred[TARGET],delta).mean()]
                source,target,coef=q.mean(0)
                rows.append(dict(layout=layout,seed=seed,role=role,method=method,
                                 eligible=ok,calibration=cal,source=source,target=target,coef=coef))
    df=pd.DataFrame(rows)
    gate=df.groupby(["layout","seed"]).source.agg(["min","max"])
    gate["matched_all"]=gate["max"].le(.75)&(gate["max"]-gate["min"]).le(.08)
    df=df.merge(gate[["matched_all"]],left_on=["layout","seed"],right_index=True)
    df.to_csv(root/"matched_methods.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("banks",type=Path)
    a=p.parse_args()
    compare(a.results,a.banks)
