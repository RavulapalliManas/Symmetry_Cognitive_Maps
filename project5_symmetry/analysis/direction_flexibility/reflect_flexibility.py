"""Separate source-to-target geometry from the geometry available to local correction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from direction_score import primal
from flexibility import ALPHAS, cols_center, load_banks, regress
from pca_copy import PENALTIES
from wall_goal_features import SOURCE, TARGET
from wall_goal_score import readout, three_grams


def mult(x, y):
    return np.einsum("ij,jk->ik",x,y)


def block_features(z, basis, labels):
    f = mult(z,basis)
    f -= f[:labels].mean(0)
    return f / np.sqrt(np.mean(np.sum(f[:labels]**2,axis=1)))


def check(repo, outputs, cohort, seed, alpha):
    f = outputs / f'{cohort.rsplit("_",1)[0]}_confirmation_design.npz'
    data = dict(np.load(f))
    inputs = load_banks(repo,cohort,seed)["trained"]
    a,b,c,d = inputs
    _,_,V = np.linalg.svd(cols_center(a[SOURCE]),full_matrices=False)
    v = V[16:40].T
    mid = a[SOURCE].mean(0)

    def reflect(states):
        z = states.copy()
        z[TARGET] -= 2*mult(mult(z[TARGET]-mid,v),v.T)
        np.testing.assert_array_equal(z[SOURCE],states[SOURCE])
        return z

    b2,d2 = reflect(b),reflect(d)
    original = [pdist(z[TARGET]) for z in (b,d)]
    reflected = [pdist(z[TARGET]) for z in (b2,d2)]
    distance_gap = float(np.max(np.abs(np.array(original)-np.array(reflected))))
    grams,_ = three_grams(a,b,c,d,"full")
    read = readout(grams,data)
    truth = data["wall"][:,24:]
    preds = []
    for z in (d,d2):
        predictions = []
        for _,_,tr,_,_ in read["pool"]:
            labeled = SOURCE[tr]
            w = primal(b[labeled],truth[labeled],PENALTIES[read["ridge"]])
            predictions.append(truth[labeled].mean(0)+mult(z-b[labeled].mean(0),w))
        preds.append(np.mean(predictions,axis=0))
    np.testing.assert_array_equal(preds[0][SOURCE],preds[1][SOURCE])
    support = data["support"][0,:16]
    test = data["test"]
    pair = data["change"][:,24:]
    blocks = []
    corrections = []
    dual_gap = 0.
    for x,y,base in zip((b,b2),(d,d2),preds,strict=True):
        stack = np.concatenate([x[support],y[test]],axis=0)
        X = np.hstack([block_features(stack,V[:12].T,16),block_features(stack,v,16)])
        B = X[:16]
        K = mult(B,B.T)
        Q = mult(X[16:],B.T)
        blocks.append((K,Q))
        values = np.concatenate([truth+pair-base,truth-pair-base],axis=1)[support]
        reg = ALPHAS[alpha]*np.trace(K)/len(K)
        weights = np.linalg.solve(mult(B.T,B)+reg*np.eye(B.shape[1]),
                                  mult(B.T,values-values.mean(0)))
        primal_fit = mult(X[16:],weights)+values.mean(0)
        dual_fit = regress(K,Q,values,ALPHAS[[alpha]])[0]
        dual_gap=max(dual_gap,float(np.max(np.abs(primal_fit-dual_fit))))
        p,m = np.split(primal_fit,2,axis=1)
        corrections.append((p-m)/2)
    kernel_gap = max(float(np.max(np.abs(a-b))) for a,b in zip(*blocks,strict=True))
    changed_gap = float(np.max(np.abs(corrections[0]-corrections[1])))
    displacement = float(np.sqrt(np.mean((preds[0][test]-preds[1][test])**2)))
    assert max(distance_gap,kernel_gap,changed_gap,dual_gap)<1e-9
    assert displacement>.005
    return dict(cohort=cohort,seed=seed,support_draw=0,within_target_distance_gap=distance_gap,
                local_gram_max_gap=kernel_gap,change_prediction_max_gap=changed_gap,
                fixed_source_target_shift_rms=displacement,primal_dual_max_gap=dual_gap)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    select = pd.read_csv(a.out/"locked_penalties.csv").set_index(["role","method"])
    idx = select.loc[("trained","with_band"),"alpha_index"]
    groups=(("doorway_159",1105),("doorway_158",1001),("end_detour_158",1001))
    results = [check(a.repo,a.out,cohort,seed,idx) for cohort,seed in groups]
    (a.out/"reflection.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))
