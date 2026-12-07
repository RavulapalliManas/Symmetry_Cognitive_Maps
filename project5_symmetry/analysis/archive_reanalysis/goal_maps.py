"""Explore §165 goal-copy transfer from §163 point predictions. Requires NumPy."""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

ARMS = ("conflict_joint", "conflict_view", "reservoir_conflict")
ALL_ARMS = ("conflict_view", "conflict_joint", "aligned_view", "aligned_joint",
            "aligned_now", "reservoir_conflict")
SEEDS = tuple(range(981, 989))


def corr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    norm = np.sqrt((a*a).sum(0) * (b*b).sum(0))
    return np.divide((a*b).sum(0), norm, where=norm > 1e-14, out=np.zeros_like(norm))


def measure(pred, visual, odor, null):
    mid = (visual + odor) * 0.5
    truths = (visual, odor, mid)
    return np.stack([((pred - y)**2).mean(0) for y in truths]
                    + [((null - mid)**2).mean(0)]
                    + [corr(pred, y) for y in truths])


def classify(values):
    ev, eo, em, en, cv, co, cm = values
    mid = (em < ev) & (em < eo)
    informative = mid & (em < en)
    shape = (cm > cv) & (cm > co)
    return np.array([mid, informative, shape, informative & shape])


def fixtures():
    v = np.array([0., 0., 0., 1., 3., 6.])[:, None]
    o = v[::-1]
    m = (v+o)/2
    n = np.full_like(v, v.mean())
    for p in (v, o):
        assert classify(measure(p, v, o, n))[:, 0].tolist() == [False]*4
    assert classify(measure(m, v, o, n))[:, 0].tolist() == [True]*4
    assert classify(measure(n, v, o, n))[:, 0].tolist() == [True, False, False, False]
    for p in (n + .2*(v-n), n + .2*(o-n)):
        assert not classify(measure(p, v, o, n))[2, 0]
    switched = np.concatenate([v, o], axis=1)
    assert not classify(measure(switched, np.tile(v,(1,2)), np.tile(o,(1,2)), n)).any()
    assert not classify(measure(m,v,v,n)).any()


if __name__ == "__main__":
    fixtures()
    print("All constructed controls passed.")


def analyze(folder, detail):
    # Verify full-run key coverage and recover recorded source-only calibration gains.
    expected = set(product(SEEDS, (250, 1000), ALL_ARMS, range(10), range(48), (1,2,3)))
    n_rows = len(expected)
    gains, recorded, sources = {}, {}, {}
    with (folder / "raw_scores.csv").open() as f:
        for row in csv.DictReader(f):
            seed, step, repeat, goal, phase = (int(row[k]) for k in
                                                ("seed","step","repeat","goal","phase"))
            arm = row["arm"]
            assert row["world"] == "s4" and (row["eval"] == "True") == (goal >= 24)
            key = seed, step, arm, repeat, goal, phase
            expected.remove(key)  # Unexpected or duplicate key raises KeyError.
            if step != 1000 or goal < 24:
                continue
            assert row["eligible"] == "True"
            gain = float(row["gain"])
            assert gains.setdefault((seed,arm),gain) == gain
            if phase == 1:
                sources.setdefault((seed,arm), []).append(float(row["source"]))
            if arm in ARMS:
                recorded[seed,arm,repeat,goal,phase] = [
                    float(row["visual_nmse"]), float(row["odor_nmse"])]
    assert not expected
    worst_source, max_gap = 0., 0.
    for seed in SEEDS:
        source = [np.mean(sources[seed,a]) for a in ALL_ARMS]
        assert all(len(sources[seed,a]) == 240 for a in ALL_ARMS)
        worst_source = max(worst_source, max(source))
        max_gap = max(max_gap, max(source)- min(source))
    assert worst_source <= .75 and max_gap <= .08
    print(f"Rows {n_rows}; missing/duplicate 0; worst heldout source {worst_source:.6f}; max gap {max_gap:.6f}")
    with np.load(folder / "design.npz", allow_pickle=False) as d:
        goals, mirror, splits, cuts = (d[k] for k in ("goal","mirror","splits","cuts"))
    assert goals.shape[1] == 48
    np.testing.assert_array_equal(goals[:,1::2],goals[mirror,::2])
    folds = [np.split(row, cut) for row, cut in zip(splits,cuts,strict=True)]
    with np.load(folder / "heldout_predictions.npz", allow_pickle=False) as f:
        raw, seeds, steps, arms, held, ends = (f[k] for k in
                        ("raw", "seed", "step", "arm", "held_cells", "fold_ends"))
    np.testing.assert_array_equal(seeds, SEEDS)
    np.testing.assert_array_equal(steps, [250,1000])
    np.testing.assert_array_equal(arms, ALL_ARMS)
    np.testing.assert_array_equal(held, np.concatenate([f[2] for f in folds]))
    np.testing.assert_array_equal(ends, np.cumsum([len(f[2]) for f in folds]))
    assert np.isfinite(raw).all()
    for tr, va, te in folds:
        np.testing.assert_array_equal(np.sort(np.concatenate([tr,va,te])),np.arange(len(goals)))
    variance = goals[:,24:].var(0)
    groups = {arm:[] for arm in ARMS}
    undefined = np.zeros(4, int)
    ties_odd = np.zeros(3, int)
    max_endpoint_diff = 0.
    detail_rows = []
    for i, seed in enumerate(seeds):
        for arm in ARMS:
            idx = list(arms).index(arm)
            stats = []
            for fold, (tr, _, te) in enumerate(folds):
                null = goals[tr,24:].mean(0)
                bank = raw[i,1,idx,0 if fold == 0 else ends[fold-1]:ends[fold],:,24:]
                pred = null + gains[seed,arm] * (bank - null)
                per_phase = []
                for ph in (1,2,3):
                    v = goals[te,24:]
                    o = goals[mirror[te],24:] if ph % 2 else v
                    p = pred[:,ph]
                    for j, m in enumerate((p,v,o,(v+o)/2)):
                        undefined[j] += np.sum(np.ptp(m,axis=0) == 0)
                    measure_fold = measure(p,v,o,null)
                    archived = np.array([recorded[seed,arm,fold,g,ph] for g in range(24,48)]).T
                    computed = measure_fold[:2]/variance
                    max_endpoint_diff = max(max_endpoint_diff, np.abs(archived-computed).max())
                    np.testing.assert_allclose(computed, archived, rtol=0, atol=2e-10)
                    per_phase.append(measure_fold)
                stats.append(per_phase)
            pooled = np.mean(stats,0)      # phase x measurement x goal; equal weight per fold
            counts = np.stack([classify(p) for p in pooled])  # phase x classification x goal
            assert not counts[1].any()
            total = counts[[0,2]].sum(axis=(0,2))
            groups[arm].append(total)
            for ph in (1,3):
                ev,eo,em,en,cv,co,cm = pooled[ph-1]
                ties_odd += [np.sum((em==ev)|(em==eo)),np.sum(em==en),np.sum((cm==cv)|(cm==co))]
                for g in range(24):
                    detail_rows.append((seed,arm,ph,24+g,*pooled[ph-1,:,g],*counts[ph-1,:,g].astype(int)))
            print(f"{seed} {arm:18s} {total.tolist()} /48")
    print("Columns: midpoint nearest; also beats constant; midpoint shape best; all three")
    for arm, rows in groups.items():
        data=np.array(rows)
        print(f"{arm:18s} median {np.median(data,axis=0).tolist()} range {data.min(0).tolist()}..{data.max(0).tolist()}")
    for arm in ("conflict_view","reservoir_conflict"):
        diffs = np.array(groups["conflict_joint"])-np.array(groups[arm])
        print("joint minus",arm, "all-three counts by seed",diffs[:,-1].tolist())
    print(f"Maximum absolute error against published endpoints {max_endpoint_diff:.3g}")
    print("Zero-variance fold vectors [prediction, visual, odor, midpoint]",undefined.tolist())
    print("Odd-copy pooled exact ties [nearest error, constant, nearest shape]",ties_odd.tolist())
    print("Even-copy strict wins 0 throughout")
    if detail:
        with detail.open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(("seed","arm","phase","goal","visual_error","odor_error","mid_error",
                            "constant_mid_error","visual_shape","odor_shape","mid_shape",
                            "nearest","nearest_and_beats_constant","shape_best","all"))
            writer.writerows(detail_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?")
    parser.add_argument("--detail",type=Path,help="optional output with errors for each case")
    args = parser.parse_args()
    if args.folder:
        analyze(args.folder, args.detail)
