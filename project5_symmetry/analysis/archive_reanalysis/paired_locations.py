"""Section 168. A single target-to-source feature map for 24 held-out goals."""
import argparse
import csv
from pathlib import Path

import numpy as np

from local_readout import ARMS, PENALTIES, SEEDS, archived_gains, ridge
from reflection_failure import components

METHODS = ("native", "mean", "paired", "shuffled")
SHIFTS = range(1,9)


def partner_orders(n, fold):
    positions = np.random.default_rng(168000 + fold).permutation(n)
    orders = [np.arange(n)]
    for shift in SHIFTS:
        partners = np.empty(n, int)
        partners[positions] = np.roll(positions, shift)
        assert (partners != np.arange(n)).all()
        orders.append(partners)
    return np.stack(orders)


def anchor_weights(x, query, relative=.01):
    """Compute affine dual ridge weights. Each row sums to one."""
    n = len(x)
    centered = x - x.mean(axis=0)
    gram = np.einsum("ih,jh->ij",centered,centered)
    scale = np.trace(gram)/n
    if scale < 1e-13:
        return np.full((len(query),n),1/n)
    cross = np.einsum("ih,jh->ij",query-x.mean(axis=0),centered)
    h = np.linalg.solve(gram + relative*scale*np.eye(n),cross.T).T
    return h - h.mean(axis=1,keepdims=True) + 1/n


def fixtures():
    rng = np.random.default_rng(168)
    a = rng.normal(size=(16,3))
    test = rng.normal(size=(17,3))
    q,_ = np.linalg.qr(rng.normal(size=(3,3)))
    source = a @ q + 1
    wanted = test @ q + 1
    weights = anchor_weights(a,test)
    np.testing.assert_allclose(weights.sum(1),1)
    mapped = weights @ source
    pred = mapped[:,0]
    assert np.corrcoef(pred,wanted[:,0])[0,1] > .999
    shuffle = partner_orders(len(a),0)[1:]
    assert np.mean([np.corrcoef(weights @ source[o,0],wanted[:,0])[0,1] for o in shuffle]) < .5
    np.testing.assert_allclose(mapped,ridge(a,source,test,.01),atol=1e-12)
    # Nonconstant, independent unseen features in a subspace orthogonal to the anchors.
    distinct = np.eye(33)
    w = anchor_weights(distinct[:16],distinct[16:])
    np.testing.assert_allclose(w,1/16,atol=1e-13)
    np.testing.assert_allclose(anchor_weights(np.ones_like(a),test),1/16,atol=1e-13)


def measure(maps, truth, mirror):
    # maps: two stitched partitions x cell x phase x evaluation goal
    per_partition = []
    zeros = np.zeros((4,2),int)
    for field in maps:
        cosines = []
        for j,(p,y) in enumerate(zip(components(field,mirror),components(truth,mirror),strict=True)):
            target_power = (y*y).sum(0)
            assert (target_power > 0).all()
            denominator = np.sqrt((p*p).sum(0)*target_power)
            valid = (np.ptp(p,axis=0) > 0) & (denominator > 0)
            cosine = np.divide((p*y).sum(0),denominator,where=valid,out=np.zeros_like(denominator))
            zeros[:,j] += (~valid).sum(axis=1)
            cosines.append(cosine)
        nmse = ((field-truth)**2).mean(0)/truth.var(0)
        per_partition.append([*cosines,nmse])
    return np.mean(per_partition,axis=(0,3)).T, zeros


def analyze(folder, output):
    with np.load(folder/"s4_design.npz",allow_pickle=False) as a:
        ids, mirror, goals, splits, cuts, keys = (a[k] for k in
                                             ("ids","mirror","goal","splits","cuts","keys"))
    assert ids.shape == (81,4) and goals.shape == (81,48) and len(set(keys)) == 14
    np.testing.assert_array_equal(np.sort(ids.ravel()),np.arange(324))
    np.testing.assert_array_equal(mirror[mirror],np.arange(81))
    folds = [np.split(s,c) for s,c in zip(splits,cuts,strict=True)]
    for tr,cal,test in folds:
        np.testing.assert_array_equal(np.sort(np.r_[tr,cal,test]),np.arange(81))
    for start in (0,5):
        np.testing.assert_array_equal(np.sort(np.concatenate([f[2] for f in folds[start:start+5]])),
                                     np.arange(81))
    rows = []
    max_source = max_reconstruction = 0.
    for seed in SEEDS:
        gains = archived_gains(folder,seed)
        for arm in ARMS:
            name = (f"s4_{seed}_reservoir.npz" if arm == "reservoir"
                    else f"s4_{seed}_1000_{arm}.npz")
            with np.load(folder/name,allow_pickle=False) as a:
                banks, predictions, choices = a["arrays"],a["pred"],a["penalty"]
            assert banks.shape == (5,324,128) and predictions.shape == (10,81,4,48)
            assert choices.shape == (10,48) and np.issubdtype(choices.dtype,np.integer)
            ix = int(choices[0,0])
            assert 0 <= ix < len(PENALTIES) and (choices == ix).all()
            source_penalty = PENALTIES[ix]
            # Two controls followed by the correct anchor ordering and eight derangements.
            maps = np.full((3+len(SHIFTS),2,81,4,24),np.nan)
            for fold,(tr,cal,test) in enumerate(folds):
                bs = banks[1,ids[tr,0]]
                source_anchors = banks[4,ids[cal,0]]
                input_source = banks[3,ids.ravel()]
                reconstructed = ridge(bs,goals[tr],input_source,source_penalty).reshape(81,4,48)
                max_source = max(max_source,float(np.max(np.abs(reconstructed-predictions[fold]))))
                np.testing.assert_allclose(reconstructed,predictions[fold],atol=2e-8,rtol=0)
                orders = partner_orders(len(cal),fold)
                ys = goals[tr,24:]
                mu = ys.mean(0)
                gain = gains[arm]
                maps[0,fold//5,test] = mu + gain*(predictions[fold,test,:,24:]-mu)
                # Independent witness: transporting the frozen source reader's *predictions*
                # must agree with transforming features and then reading out each goal.
                source_at_anchors = np.einsum("qt,tg->qg",anchor_weights(bs,source_anchors,source_penalty),ys)
                for ph in range(4):
                    target_anchors = banks[0,ids[cal,ph]]
                    query = banks[3,ids[test,ph]]
                    w = anchor_weights(target_anchors,query)
                    transported = np.einsum("qa,sah->sqh",w,source_anchors[orders])
                    mean = np.broadcast_to(source_anchors.mean(0), (1,len(test),128))
                    features = np.concatenate([mean,transported])
                    readouts = ridge(bs,ys,features.reshape(-1,128),source_penalty)
                    readouts = readouts.reshape(len(features),len(test),24)
                    ordered_goals = source_at_anchors[orders].transpose(1,0,2).reshape(len(cal),-1)
                    witnesses = ridge(target_anchors,ordered_goals,query,.01).reshape(len(test),len(orders),24)
                    max_reconstruction = max(max_reconstruction,float(np.max(
                        np.abs(readouts[1:]-witnesses.transpose(1,0,2)))))
                    np.testing.assert_allclose(readouts[1:],witnesses.transpose(1,0,2),
                                               atol=2e-8,rtol=0)
                    maps[1:,fold//5,:,ph,:][:,test] = mu + gain*(readouts-mu)
            assert np.isfinite(maps).all()
            scored = [measure(m,goals[:,None,24:],mirror) for m in maps]
            # Each shuffled ordering gets its own nonlinear cosine and squared error first.
            aggregates = [*scored[:3], (np.mean([s[0] for s in scored[3:]],axis=0),
                                          np.sum([s[1] for s in scored[3:]],axis=0))]
            for method,(score,zeros) in zip(METHODS,aggregates,strict=True):
                for phase in range(4):
                    even,odd,nmse = score[phase]
                    rows.append(dict(seed=seed,arm=arm,method=method,phase=phase,
                                     even_cosine=even,odd_cosine=odd,goal_nmse=nmse,
                                     even_zero=int(zeros[phase,0]),odd_zero=int(zeros[phase,1])))
    assert len(rows)==512
    with output.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} seed/arm/method/copy rows. Max source reconstruction {max_source:.3g}; "
          f"max independent transported-output reconstruction {max_reconstruction:.3g}.")
    print("Zero cosines from degenerate maps:",sum(r["even_zero"]+r["odd_zero"] for r in rows))
    print("Folds (label sites, pair anchors, tests):",[tuple(map(len,f)) for f in folds])
    for arm in ARMS:
        for phases in ((1,3),(2,),(0,)):
            data = []
            for seed in SEEDS:
                values = []
                for method in METHODS:
                    group = [r for r in rows if (r["seed"],r["arm"],r["method"]) == (seed,arm,method)
                             and r["phase"] in phases]
                    values.append([np.mean([r[k] for r in group])
                                   for k in ("even_cosine","odd_cosine","goal_nmse")])
                data.append(values)
            data = np.array(data)
            print(arm,phases,"native/mean/paired/shuffled [even,odd,NMSE]",
                  np.round(np.median(data,axis=0),4).tolist(),
                  "paired–native odd",np.round(data[:,2,1]-data[:,0,1],4).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    fixtures()
    analyze(args.archive,args.output)
