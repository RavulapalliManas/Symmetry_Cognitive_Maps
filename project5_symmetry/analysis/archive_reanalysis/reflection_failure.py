"""Section 166. Reconstruct mirror components of held-out §152 goal predictions."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np


SEEDS = range(961, 969)
ARMS = ("shared", "reflected")
ALL_ARMS = (*ARMS, "sensory", "reservoir")
PARITIES = ("even", "odd")
METRICS = ("slope", "residual_power", "cosine")


def components(field, mirror):
    """Mirror acts on axis 0. Centre first, keeping all phases and goals separate."""
    centered = field - field.mean(axis=0)
    return ((centered + centered[mirror]) / 2, (centered - centered[mirror]) / 2)


def score(prediction, truth, mirror):
    """Return parity x metric x phase x goal, with truth broadcast across phases."""
    results = []
    for p, y in zip(components(prediction, mirror), components(truth, mirror), strict=True):
        truth_power = np.sum(y**2, axis=0)
        assert (truth_power > 0).all()
        pred_power = np.sum(p**2, axis=0)
        alignment = np.sum(p*y, axis=0)
        slope = alignment / truth_power
        residual = np.sum((p-slope*y)**2, axis=0) / truth_power
        denominator = np.sqrt(truth_power*pred_power)
        cosine = np.divide(alignment, denominator, out=np.full_like(alignment, np.nan),
                           where=denominator > 0)
        np.testing.assert_allclose(pred_power / truth_power, slope**2 + residual, atol=1e-12)
        results.append(np.stack((slope, residual, cosine)))
    return np.stack(results)


def fixtures():
    m = np.arange(7)[::-1]
    y = np.array([0., 1., 3., 8., 12., 4., 3.])[:,None,None]
    even, odd = components(y,m)
    rng = np.random.default_rng(166)
    _, noise = components(rng.normal(size=y.shape), m)
    noise -= (noise*odd).sum() / (odd**2).sum() * odd
    noise *= np.linalg.norm(odd) / np.linalg.norm(noise)
    for p, slopes, residuals in ((y,(1,1),(0,0)), (y[m],(1,-1),(0,0)),
                                  (even,(1,0),(0,0)), (even+noise,(1,0),(0,1))):
        values = score(p, y, m)[:,:,0,0]
        np.testing.assert_allclose(values[:,0], slopes, atol=1e-13)
        np.testing.assert_allclose(values[:,1], residuals, atol=1e-13)


def archived_rows(folder, seed):
    """Check coverage of the four archived arms and select endpoint evaluation rows."""
    expected = set(product(ALL_ARMS, range(10), range(48), (1,2,3)))
    gains = {}
    losses = {arm:np.empty((10,3,24,4)) for arm in ARMS}
    with (folder / f"s4_{seed}_1000_transfer.csv").open() as f:
        for row in csv.DictReader(f):
            arm = row["arm"]
            fold, goal, phase = (int(row[k]) for k in ("repeat","goal","phase"))
            assert row["world"] == "s4" and int(row["seed"]) == seed and int(row["step"]) == 1000
            expected.remove((arm, fold, goal, phase))
            assert (row["eval"] == "True") == (goal >= 24)
            if goal < 24:
                continue
            assert row["eligible"] == "True"
            if arm in ARMS:
                gain = float(row["gain"])
                assert gains.setdefault(arm,gain) == gain
                losses[arm][fold,phase-1,goal-24] = [
                    float(row[k]) for k in ("source","target","target_raw","shape")]
    assert not expected
    return gains, losses


def write_summary(folder, output):
    with np.load(folder / "s4_design.npz",allow_pickle=False) as design:
        mirror, xy, goals, splits, cuts = (design[k] for k in ("mirror","xy","goal","splits","cuts"))
    np.testing.assert_array_equal(mirror[mirror], np.arange(81))
    np.testing.assert_array_equal(xy[mirror,0], 10-xy[:,0])
    np.testing.assert_array_equal(xy[mirror,1], xy[:,1])
    assert np.sum(mirror == np.arange(81)) == 9
    truth = goals[:,None,24:]
    variance = truth.var(0)
    folds = [np.split(split, cut) for split,cut in zip(splits,cuts,strict=True)]
    for train,calibrate,test in folds:
        np.testing.assert_array_equal(np.sort(np.r_[train,calibrate,test]),np.arange(81))
    for start in (0,5):
        block = folds[start:start+5]
        np.testing.assert_array_equal(np.sort(np.concatenate([f[2] for f in block])),np.arange(81))
    table = []
    max_difference = 0.
    source_errors = []
    for seed in SEEDS:
        gains, losses = archived_rows(folder, seed)
        source_errors.append([losses[arm][:,0,:,0].mean() for arm in ARMS])
        for arm in ARMS:
            with np.load(folder / f"s4_{seed}_1000_{arm}.npz",allow_pickle=False) as a:
                raw = a["pred"][:,:,:,24:]
            assert raw.shape == (10,81,4,24) and np.isfinite(raw).all()
            stitched = np.full((2,81,4,24), np.nan)
            full_scores = []
            for j,(tr,_,te) in enumerate(folds):
                intercept = truth[tr].mean(0)
                p = intercept + gains[arm]*(raw[j]-intercept)
                stitched[j//5,te] = p[te]
                full_scores.append(score(p,truth,mirror))
                mse = np.mean((p[te]-truth[te])**2,axis=0)/variance
                raw_mse = np.mean((raw[j,te]-truth[te])**2,axis=0)/variance
                a = raw[j,te]-raw[j,te].mean(0)
                b = truth[te]-truth[te].mean(0)
                shape = np.sum(a*b,0)/np.sqrt(np.sum(a**2,0)*np.sum(b**2,0))
                calculated = np.stack((np.broadcast_to(mse[:1],(3,24)),mse[1:],
                                       raw_mse[1:],shape[1:]),axis=-1)
                np.testing.assert_allclose(calculated,losses[arm][j],atol=1e-10,rtol=0)
                max_difference = max(max_difference,float(np.abs(calculated-losses[arm][j]).max()))
            assert np.isfinite(stitched).all()
            heldout_scores = [score(p,truth,mirror) for p in stitched]
            for method, collection in (("heldout",heldout_scores),("full_each_fold",full_scores)):
                all_scores = np.stack(collection)
                assert np.isfinite(all_scores).all()
                summary = all_scores.mean(axis=(0,4)) # average maps and goals, retaining phase
                for k, parity in enumerate(PARITIES):
                    for phase in range(4):
                        table.append(dict(seed=seed,arm=arm,phase=phase,parity=parity,
                                          method=method,maps=len(collection),goals=24,
                                          **dict(zip(METRICS, summary[k,:,phase],strict=True))))
    source_errors = np.array(source_errors)
    gaps = np.abs(source_errors[:,0]-source_errors[:,1])
    assert gaps.mean() <= .08 and gaps.max() <= .12 and source_errors.max() <= .75
    print(f"Shared/reflected heldout source NMSE: mean gap {gaps.mean():.6f}, "
          f"maximum gap {gaps.max():.6f}, worst seed/arm {source_errors.max():.6f}")
    with output.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=table[0].keys())
        w.writeheader()
        w.writerows(table)
    print(f"{len(table)} summary rows; 46080 archive keys; "
          f"max error against archived values {max_difference:.3g}")
    for method, arm, parity in product(("heldout","full_each_fold"),ARMS,PARITIES):
        for phases in ((0,),(2,),(1,3)):
            by_seed = []
            for seed in SEEDS:
                rows = [r for r in table if (r["method"],r["arm"],r["parity"],r["seed"]) ==
                        (method,arm,parity,seed) and r["phase"] in phases]
                by_seed.append(np.mean([[r[k] for k in METRICS] for r in rows],axis=0))
            print(method,arm,parity,phases,"median",np.round(np.median(by_seed,axis=0),4),
                  "slopes",np.round(np.array(by_seed)[:,0],4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,help="correspondence_objective/replication folder")
    parser.add_argument("csv",type=Path,help="output seed-level summaries")
    args = parser.parse_args()
    fixtures()
    write_summary(args.archive,args.csv)
