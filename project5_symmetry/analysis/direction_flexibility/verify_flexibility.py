"""Rebuild locked flexibility outcomes from the archived predictions, score rows and inputs."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import gzip
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from flexibility import ALPHAS, BASELINES, BUDGETS, COLUMNS, MODELS, ROLES, load_banks
from goal_transfer_checkpoint import XY
from wall_goal_features import SOURCE

COHORTS = ("doorway_159", "doorway_158", "end_detour_158")


def check_band_fit(repo, data, design, cohort, seed, index):
    stored = np.load(data / f"{cohort}_confirmation_predictions.npz")
    old = stored["source_reference"]
    unlabeled = design["test"]
    labeled = design["support"][0,:16]
    base,delta = design["wall"][:,24:],design["change"][:,24:]
    inputs = load_banks(repo,cohort,seed)
    err = 0.
    for role in ROLES:
        a,b,_,d = inputs[role]
        Z = a[SOURCE]-a[SOURCE].mean(0)
        # Recover the source basis from the feature covariance and use direct primal ridge.
        _,V = np.linalg.eigh(np.einsum("ni,nj->ij",Z,Z))
        V = V[:,::-1]
        for method,ii in (("top12",np.arange(12)),("with_band",np.r_[0:12,16:40]),
                          ("with_higher_band",np.r_[0:12,40:64]),("band_only",np.r_[16:40]),
                          ("native",np.arange(128))):
            X = np.concatenate([b[labeled],d[unlabeled]]) @ V[:,ii]
            X -= X[:16].mean(0)
            splits = [X] if method not in ("with_band","with_higher_band") else [X[:,:12],X[:,12:]]
            X = np.hstack([x / np.sqrt(np.sum(x[:16]**2)/16) for x in splits])
            Xt = X[:16]
            denom = np.sum(Xt**2)/16*ALPHAS[index[role,method]]
            for sign,i in ((1,0),(-1,1)):
                t = (base+sign*delta-old)[labeled]
                coeff = np.linalg.solve(Xt.T@Xt+denom*np.eye(Xt.shape[1]),
                                        Xt.T@(t-t.mean(0)))
                actual = old[unlabeled]+t.mean(0)+X[16:]@coeff
                err = max(err,float(np.max(np.abs(actual-stored[f"{role}_{method}"][i]))))
    assert err < 3e-8
    return err


def independent_summaries(folder, cohort, n):
    values = defaultdict(list)
    counts = set()
    path = folder / f"{cohort}_confirmation_scores.csv.gz"
    with gzip.open(path,"rt",newline="") as handle:
        for row in csv.DictReader(handle):
            s, k, r, g = (int(row[x]) for x in ("seed","budget","support_rep","goal"))
            key = (s,k,row["role"],row["method"])
            assert (key,r,g) not in counts
            counts.add((key,r,g))
            vals = tuple(float(row[k]) for k in ("change","even","total"))
            assert all(map(math.isfinite,vals))
            assert abs(vals[0]+vals[1]-vals[2]) < 1e-8
            if k == 0:
                assert abs(vals[0]-1.) < 1e-10
            values[key].append(vals)
    assert len(counts)==n*len(BUDGETS)*16*24*(len(ROLES)*len(MODELS)+len(BASELINES))
    means = {k:np.array([math.fsum(x)/len(x) for x in zip(*v,strict=True)]) for k,v in values.items()}
    return means,len(counts)


def test(v, minimum):
    a=np.asarray(v)
    signs=np.asarray(tuple(product((1.,-1.),repeat=len(a))))
    p=float(np.mean(signs@a>=a.sum()-1e-12))
    med=float(np.median(a))
    npositive=int(np.count_nonzero(a>0))
    return dict(seeds=a.tolist(),median=med,positive=npositive,p=p,
                pass_gate=bool(med>=minimum and npositive>=7 and p<=.05))


def tabulate(repo, folder):
    locked = {(r["role"],r["method"]):int(r["alpha_index"])
              for r in csv.DictReader((folder/"locked_penalties.csv").open())}
    all_tables = {}
    reconstruction = {}
    entries = []
    for cohort, start in zip(COHORTS,(1105,1001,1001),strict=True):
        seeds = range(start,start+8)
        layout = cohort.rsplit("_",1)[0]
        d = np.load(folder/f"{layout}_confirmation_design.npz")
        metrics,count = independent_summaries(folder,cohort,len(seeds))
        correction = [(seed,role,name,k,*vals) for (seed,k,role,name),vals in metrics.items()]
        for seed,role,name,k,*vals in sorted(correction):
            entries.append((cohort,seed,role,name,k,*vals))
        err = check_band_fit(repo,folder,d,cohort,start,locked)
        reconstruction[cohort]=dict(rows=count,fixture_max_error=err)
        all_m = lambda r,m,k=16: np.stack([metrics[s,k,r,m] for s in seeds])
        main = all_m("trained","with_band")
        v = lambda r,m: (all_m(r,m)-main)
        costs = defaultdict(list)
        with (folder/f"{cohort}_confirmation_fixed_band.csv").open() as handle:
            for r in csv.DictReader(handle):
                costs[int(r["seed"]),r["role"]].append(float(r["cost"]))
        assert all(len(costs[s,role])==24 for s in seeds for role in ROLES)
        fixed = test([math.fsum(costs[s,"trained"])/24 for s in seeds],.05)
        added = test(v("trained","top12")[:,0],.05)
        total = float(np.median(v("trained","top12")[:,2]))
        h = test(v("trained","with_higher_band")[:,0],.025)
        rnd = test(v("trained","with_random_band")[:,0],.025)
        o = test(v("open","with_band")[:,0],.025)
        rs = test(v("reservoir","with_band")[:,0],.025)
        all_tables[cohort]=dict(zero_shot_band_cost=fixed,added_band_change_gain=added,
            added_band_total_gain=total,rank_control=h,random_rank_control=rnd,
            open_control=o,reservoir_control=rs,
            passes_use_dependent_sign=bool(fixed["pass_gate"] and added["pass_gate"] and total>=0),
            passes_band_specificity=bool(h["pass_gate"] and rnd["pass_gate"]),
            passes_learned_advantage=bool(o["pass_gate"] and rs["pass_gate"]),
            median_at_16={r+"/"+m:np.median(all_m(r,m),axis=0).tolist()
                          for r,m in locked})
    with (folder/"seed_results.csv").open("w",newline="") as handle:
        w = csv.writer(handle)
        w.writerow(("cohort","seed","role","method","budget","change","even","total"))
        w.writerows(entries)
    summary = dict(cases=all_tables,checks=reconstruction)
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for a,b in all_tables.items():
        print(a)
        for k,v in b.items():
            if isinstance(v,dict) and "median" in v:
                print(k,round(v["median"],6),v["positive"],round(v["p"],6),v["pass_gate"])
            if k.startswith("passes"):
                print(k,v)
    print(reconstruction)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    tabulate(a.repo,a.data)
