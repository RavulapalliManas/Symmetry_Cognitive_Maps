"""Reconstruct §167 source and locally labelled readers of frozen §152 state banks."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from reflection_failure import SEEDS, components

ARMS = ("shared", "reflected", "sensory", "reservoir")
PENALTIES = (.0001, .001, .01, .1)
READERS = ("source", "local")


def ridge(x_train, y_train, x_query, relative):
    """Feature-space SVD implements the archive's centered Gram ridge solution."""
    x_mean = x_train.mean(axis=0)
    y_mean = y_train.mean(axis=0)
    x = x_train - x_mean
    scale = np.sum(x*x) / len(x)  # mean diagonal of the centered training Gram
    if scale < 1e-13:
        return np.broadcast_to(y_mean,(len(x_query), len(y_mean)))
    u, s, vt = np.linalg.svd(x,full_matrices=False)
    factors = s / (s*s + relative*scale)
    coefficients = np.einsum("ik,ig->kg",u,y_train-y_mean)
    weights = np.einsum("kj,kg->jg",vt,factors[:,None]*coefficients)
    return y_mean + np.einsum("ij,jg->ig",x_query-x_mean,weights)


def fixtures():
    x = np.arange(-3.,4)[:,None]
    train, test = [0,2,4,6],[1,3,5]
    y = 10 + x
    wrong = ridge(x[train],y[train],-x[test],.0001)
    local = ridge(-x[train],y[train],-x[test],.0001)
    assert np.corrcoef(wrong[:,0],y[test,0])[0,1] < -.999
    assert np.corrcoef(local[:,0],y[test,0])[0,1] > .999
    flat = ridge(np.ones_like(x[train]),y[train],np.ones_like(x[test]),.0001)
    np.testing.assert_array_equal(flat,np.full((len(test),1),y[train].mean()))
    # Orthogonal feature recoding and rescaling leave centered relative ridge invariant.
    y2 = np.c_[x,x*x]
    X = np.c_[x,.5*x*x]
    q, _ = np.linalg.qr(np.array([[.3,-.6],[.7,.8]]))
    np.testing.assert_allclose(ridge(X[train],y2[train],X[test],.01),
                               ridge(3*X[train]@q+2,y2[train],3*X[test]@q+2,.01),atol=1e-12)


def archived_gains(folder, seed):
    expected = set(product(ARMS,range(10),range(48),(1,2,3)))
    gains = {}
    with (folder/f"s4_{seed}_1000_transfer.csv").open() as f:
        for r in csv.DictReader(f):
            arm, fold, goal, phase = r["arm"],int(r["repeat"]),int(r["goal"]),int(r["phase"])
            assert r["world"] == "s4" and int(r["seed"]) == seed and int(r["step"]) == 1000
            expected.remove((arm,fold,goal,phase))
            assert (r["eval"] == "True") == (goal >= 24)
            if goal >= 24:
                assert r["eligible"] == "True"
                gain = float(r["gain"])
                assert gains.setdefault(arm,gain) == gain
    assert not expected
    return gains


def evaluate_predictions(pred, truth, mirror):
    """Average the per-field scores over 24 evaluation fields and two partitions."""
    scores = []
    for partition in pred:
        cs = []
        for p, y in zip(components(partition,mirror),components(truth,mirror),strict=True):
            d = np.sqrt(np.sum(p*p,axis=0)*np.sum(y*y,axis=0))
            assert (d > 0).all()
            cs.append(np.sum(p*y,axis=0)/d)
        mse = np.mean((partition-truth)**2,axis=0) / np.var(truth,axis=0)
        scores.append([*cs,mse])
    return np.mean(scores,axis=(0,3)).T   # phase x metric


def analyze(folder, output):
    with np.load(folder/"s4_design.npz",allow_pickle=False) as a:
        ids, fields, mirror, splits, cuts, keys = (a[k] for k in
                                          ("ids","goal","mirror","splits","cuts","keys"))
    assert ids.shape == (81,4) and fields.shape == (81,48)
    np.testing.assert_array_equal(np.sort(ids.ravel()),np.arange(324))
    np.testing.assert_array_equal(mirror[mirror],np.arange(81))
    assert len(set(keys)) == 14
    # A,B[4],C[4],D[4],E are different trajectory seeds; no B test bank is reused.
    folds = [np.split(s,c) for s,c in zip(splits,cuts,strict=True)]
    for tr,va,te in folds:
        np.testing.assert_array_equal(np.sort(np.r_[tr,va,te]),np.arange(81))
    for start in (0,5):
        np.testing.assert_array_equal(np.sort(np.concatenate([f[2] for f in folds[start:start+5]])),
                                     np.arange(81))
    rows = []
    source_error = 0.
    for seed in SEEDS:
        gains = archived_gains(folder,seed)
        for arm in ARMS:
            filename = (f"s4_{seed}_reservoir.npz" if arm == "reservoir"
                        else f"s4_{seed}_1000_{arm}.npz")
            with np.load(folder/filename,allow_pickle=False) as a:
                banks, archived, choices = a["arrays"],a["pred"],a["penalty"]
            assert banks.shape == (5,324,128) and archived.shape == (10,81,4,48)
            assert choices.shape == (10,48) and np.issubdtype(choices.dtype,np.integer)
            choice = int(choices[0,0])
            assert 0 <= choice < len(PENALTIES) and (choices == choice).all()
            relative = PENALTIES[choice]
            maps = np.full((2,2,81,4,24),np.nan)  # reader, partition, canonical cell, phase, goal
            for fold,(tr,_,te) in enumerate(folds):
                # Verify source reader for all phases, locations and goals against the original solver.
                raw = ridge(banks[1,ids[tr,0]],fields[tr],banks[3,ids.ravel()],relative)
                source = raw.reshape(81,4,48)
                err = np.max(np.abs(source-archived[fold]))
                source_error = max(source_error,float(err))
                np.testing.assert_allclose(source,archived[fold],rtol=0,atol=2e-8)
                mu = fields[tr,24:].mean(axis=0)
                frozen = archived[fold,te,:,24:]
                maps[0,fold//5,te] = mu + gains[arm]*(frozen-mu)
                for phase in range(4):
                    local = ridge(banks[1,ids[tr,phase]],fields[tr,24:],
                                  banks[3,ids[te,phase]],relative)
                    maps[1,fold//5,te,phase] = mu + gains[arm]*(local-mu)
            assert np.isfinite(maps).all()
            np.testing.assert_allclose(maps[0,:,:,0],maps[1,:,:,0],atol=2e-8,rtol=0)
            for rid,reader in enumerate(READERS):
                stats = evaluate_predictions(maps[rid],fields[:,None,24:],mirror)
                for phase,(even,odd,nmse) in enumerate(stats):
                    rows.append(dict(seed=seed,arm=arm,reader=reader,phase=phase,
                                     even_cosine=even,odd_cosine=odd,goal_nmse=nmse,
                                     source_gain=gains[arm],relative_penalty=relative))
    assert len(rows) == 8*4*2*4
    with output.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows, 4,976,640 archived raw predictions rebuilt, max difference {source_error:.3g}")
    print("Training positions per fold:",[len(tr) for tr,_,_ in folds])
    for arm in ARMS:
        for modes in ((1,3),(2,),(0,)):
            data = []
            for seed in SEEDS:
                by_reader = []
                for reader in READERS:
                    group = [r for r in rows if r["seed"] == seed and r["arm"] == arm
                             and r["reader"] == reader and r["phase"] in modes]
                    by_reader.append([np.mean([r[k] for r in group])
                                      for k in ("even_cosine","odd_cosine","goal_nmse")])
                data.append(by_reader)
            data = np.array(data)
            print(arm,modes,"source/local [even cosine, odd cosine, NMSE]",
                  np.round(np.median(data,axis=0),4).tolist(),"paired odd deltas",
                  np.round(data[:,1,1]-data[:,0,1],4).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    fixtures()
    analyze(args.archive,args.output)
