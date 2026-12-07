"""Score goal readouts with matched source loss and two protected target truths."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata

from goal_transfer_checkpoint import PARAMS, XY, fit_from_grams
from pca_copy import PENALTIES, gain_for_loss
from source_manifold import nonlinear
from wall_goal_features import HISTORIES, OPEN, PAIR, SOURCE, TARGET
from wall_train import LAYOUTS, SEEDS, STAGES

METHODS = ("full", "PCA", "diffusion", "Isomap", "RBF")
ROLES = ("blocking", "permeable", "reservoir")


def cols_center(z):
    return z - z.mean(axis=0)


def column_cosine(x, y):
    den = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    return np.divide((x * y).sum(axis=0), den, out=np.zeros_like(den), where=den > 1e-12)


def three_grams(a, label, cal, evaluation, method):
    if method == "RBF":
        sigma = np.median(pdist(a[SOURCE]))
        kernel = lambda x, y: np.exp(-cdist(x, y, "sqeuclidean") / (2 * sigma**2))
        x = label[SOURCE]
        return (kernel(x, x), kernel(cal[SOURCE], x), kernel(evaluation, x)), "ok"
    mats = [label[SOURCE], cal[SOURCE], evaluation]
    train = a[SOURCE]
    if method == "PCA":
        _, _, vectors = np.linalg.svd(cols_center(train), full_matrices=False)
        mats = [(x - train.mean(0)) @ vectors[:12].T for x in mats]
    if method in ("diffusion", "Isomap"):
        em, _, status = nonlinear(train, np.concatenate(mats), method, k=12)
        if em is None:
            return None, status
        mats = np.split(em[1], [len(SOURCE), 2 * len(SOURCE)])
    x, c, d = mats
    return (x @ x.T, c @ x.T, d @ x.T), "ok"


def partitions(folds):
    for tape in folds:
        part = np.array_split(np.searchsorted(SOURCE, tape), 5)
        for i, cal in enumerate(part):
            j = (i + 1) % 5
            fit = np.concatenate([p for k, p in enumerate(part) if k not in (i, j)])
            yield fit, cal, part[j]


def ridge_matrix(k, kq, labels):
    u = k.mean(axis=0)
    k = k - u - u[:, None] + u.mean()
    kq = kq - kq.mean(axis=1, keepdims=True) - u + u.mean()
    eig, basis = eigh(k)
    reg = max(np.trace(k) / len(k), 1e-13) * np.asarray(PENALTIES)
    weights = basis.T @ cols_center(labels)
    alpha = weights[None] / (eig[None, :, None] + reg[:, None, None])
    return labels.mean(0) + (kq @ basis)[None] @ alpha


def readout(grams, spec):
    ss, cs, ds = grams
    y = spec["wall"][SOURCE]
    variance = y.var(axis=0)
    pool = []
    for fit, cal, test in partitions(spec["folds"]):
        pred = ridge_matrix(ss[np.ix_(fit, fit)], np.concatenate([cs[np.ix_(cal, fit)], ds[:, fit]]), y[fit])
        dev_loss = ((pred[:, :len(cal), :24] - y[cal, :24])**2 / variance[:24]).mean(axis=(1, 2))
        pool.append((pred, dev_loss, fit, cal, test))
    ridge = int(np.argmin(np.mean([x[1] for x in pool], axis=0)))
    coefficients = []
    for pred, _, fit, cal, _ in pool:
        u = pred[ridge, :len(cal), 24:] - y[fit, 24:].mean(0)
        v = y[cal, 24:] - y[fit, 24:].mean(0)
        coefficients.append([(z / variance[24:]).mean() for z in
                             ((u**2).mean(0), (u*v).mean(0), (v**2).mean(0))])
    assert all(np.isfinite(p[0]).all() for p in pool)
    return dict(ridge=ridge, coefs=np.mean(coefficients, axis=0), pool=pool,
                dev=float(np.mean([x[1][ridge] for x in pool])))


def tune(bundle, spec):
    scores = []
    for recipe, config in enumerate(PARAMS):
        for seed in (2978, 2979):
            b, c = np.load(bundle / f"dev_{seed}_{recipe}.npy")
            grams, _ = three_grams(b, b, c, c, "full")
            s = readout(grams, spec)["dev"]
            scores.append(dict(recipe=recipe, draw=seed, source_dev=s, config=config))
    avg = pd.DataFrame(scores).groupby("recipe").source_dev.mean()
    return int(avg.idxmin()), scores


def wall_coefs(spec):
    z = cols_center(spec["open_field"][TARGET, 24:])
    y = cols_center(spec["wall"][TARGET, 24:])
    delta = y - z
    d = delta - z * (delta * z).sum(0) / (z**2).sum(0)
    assert np.min((d**2).sum(0)) > 1e-6
    return d


def coefficient(pred, delta):
    return ((pred - pred.mean(0)) * delta).sum(0) / (delta**2).sum(0)


def partial_rank(distance, wall):
    rank_open = rankdata(OPEN[np.ix_(SOURCE, TARGET)].ravel())
    rank_open -= rank_open.mean()
    def residual(d):
        r = rankdata(d.ravel())
        r -= r.mean()
        return r - rank_open * np.dot(r, rank_open) / np.dot(rank_open, rank_open)
    return float(column_cosine(residual(distance), residual(wall)))


def controls(spec):
    v = spec["wall"][SOURCE,24:].var(0)
    d = wall_coefs(spec)
    z, y = spec["open_field"][TARGET, 24:], spec["wall"][TARGET, 24:]
    np.testing.assert_allclose(coefficient(z,d), 0, atol=1e-12)
    np.testing.assert_allclose(coefficient(y,d), 1, atol=1e-12)
    np.testing.assert_allclose(coefficient(z*.2+.1,d), 0, atol=1e-12)
    dist = spec["distance"][np.ix_(SOURCE, TARGET)]
    assert abs(partial_rank(dist, dist) - 1) < 1e-12
    assert abs(partial_rank(OPEN[np.ix_(SOURCE, TARGET)], dist)) < 1e-12
    rng = np.random.default_rng(55283)
    f, q, labels = rng.normal(size=(60, 15)), rng.normal(size=(17, 15)), rng.normal(size=(60, 3))
    np.testing.assert_allclose(ridge_matrix(f@f.T, q@f.T, labels),
                               np.stack([fit_from_grams(f@f.T, q@f.T, labels, x) for x in PENALTIES]),
                               atol=5e-10)
    anchors = np.setdiff1d(SOURCE, spec["goals"])
    assert not set(anchors).intersection(spec["goals"])
    result = {}
    for name, dd in (("open_graph", OPEN), ("wall_graph", spec["distance"])):
        x = np.exp(-.1 * dd[:, anchors])
        g, _ = three_grams(x, x, x, x, "full")
        r = readout(g, spec)
        ep = np.stack([p[r["ridge"], len(c):, 24:][TARGET] for p, _, _, c, _ in r["pool"]])
        result[name] = dict(target_wall=float((((ep-y)**2).mean(axis=1)/v).mean()),
                            target_open=float((((ep-z)**2).mean(axis=1)/v).mean()),
                            wall_coefficient=float(np.mean([coefficient(p,d).mean() for p in ep])))
    for graph, target_field in ((OPEN, spec["open_field"]), (spec["distance"], spec["wall"])):
        adj = graph == 1
        neighbors = np.stack([np.pad(np.flatnonzero(row), (0, 4-row.sum()),
                                     constant_values=len(adj)) for row in adj])
        y_known = target_field[:,24:]
        value = np.zeros_like(y_known)
        value[SOURCE] = y_known[SOURCE]
        for _ in range(int(graph.max()) + 1):
            value[TARGET] = np.exp(-.1) * np.vstack([value,np.zeros_like(value[:1])])[neighbors[TARGET]].max(axis=1)
        np.testing.assert_allclose(value, y_known, atol=1e-12)
        label = "open" if graph is OPEN else "wall"
        result[label + "_bellman"] = dict(max_error=float(np.max(np.abs(value - y_known))),
                                          wall_coefficient=float(coefficient(value[TARGET],d).mean()))
    return result


def match(results):
    c = np.stack([r["coefs"] for r in results])
    dest = float(np.max(c[:, 0] - 2 * c[:, 1] + c[:, 2]))
    ok = bool(dest <= .70 and dest <= np.min(c[:, 2]))
    gain = gain_for_loss(*c.T, dest) if ok else np.full(len(c), np.nan)
    if ok:
        np.testing.assert_allclose(c[:,0]*gain**2 - 2*c[:,1]*gain+c[:,2], dest, atol=2e-10)
    return dest, ok, gain


def rows_for(results, spec, base, audit_path=None):
    target, eligible, gain = match(results)
    true = spec["wall"][:, 24:]
    open_field = spec["open_field"][TARGET, 24:]
    goal_variance = true[SOURCE].var(0)
    delta = wall_coefs(spec)
    out, audits, tests = [], [], []
    for role, res, g in zip(ROLES, results, gain, strict=True):
        for fold, (p, _, fit, cal, test) in enumerate(res["pool"]):
            pred = p[res["ridge"], len(cal):, 24:]
            mu = true[SOURCE[fit]].mean(0)
            matched = mu + g * (pred - mu)
            if audit_path is not None:
                audits.append(pred)
                tests.append(SOURCE[test])
            values = {}
            for name, arr in (("raw", pred), ("matched", matched)):
                y = arr[TARGET]
                values[f"source_{name}"] = ((arr[SOURCE[test]] - true[SOURCE[test]])**2).mean(0) / goal_variance
                values[f"wall_{name}"] = ((y - true[TARGET])**2).mean(0) / goal_variance
                values[f"open_{name}"] = ((y - open_field)**2).mean(0) / goal_variance
                values[f"wall_coef_{name}"] = coefficient(y, delta)
            values["shape"] = column_cosine(cols_center(pred[TARGET]), cols_center(true[TARGET]))
            for j in range(24):
                out.append(dict(**base, role=role, fold=fold, goal=int(spec["goals"][24+j]),
                                eligible=eligible, gain=g, cal_target=target, ridge=res["ridge"],
                                **{k: z[j] for k,z in values.items()}))
    if audit_path is not None:
        np.savez_compressed(audit_path, predictions=np.stack(audits).reshape(3,10,324,24),
                            source_test=np.stack(tests[:10]) if len(set(map(len,tests)))==1
                            else np.stack([np.pad(t,(0,33-len(t)),constant_values=-1) for t in tests[:10]]),
                            gains=gain, calibration_goal=target, roles=np.array(ROLES),
                            source_coefficients=np.stack([r["coefs"] for r in results]),
                            ridge=np.array([r["ridge"] for r in results]))
    return out


def run(out, banks, layout, ready_log=None):
    def wait_for(predicate):
        if ready_log is None:
            return
        deadline = monotonic() + 900
        while not predicate():
            if monotonic() > deadline or "Traceback" in ready_log.read_text():
                raise RuntimeError("Feature extraction did not complete")
            sleep(1)
    wait_for(lambda: (banks / f"{layout}_design.npz").exists())
    spec = dict(np.load(banks / f"{layout}_design.npz"))
    out.mkdir(exist_ok=True)
    (out / "plants.json").write_text(json.dumps(controls(spec), indent=2))
    walls = spec["distance"][np.ix_(SOURCE, TARGET)]
    for vis, history in product(PAIR, HISTORIES):
        wait_for(lambda: f"{layout} {vis} {history} ready" in ready_log.read_text())
        base = dict(layout=layout, vis=vis, history=history)
        dest = out / f"{vis}_{history}"
        dest.mkdir(exist_ok=True)
        b = banks / f"{layout}_{vis}_{history}"
        perm, block = PAIR[vis]
        recipe, tuning = tune(b,spec)
        (dest / "reservoir.json").write_text(json.dumps(dict(recipe=recipe, tuning=tuning), indent=2))
        raw = np.load(b / "input.npy")
        grams, _ = three_grams(*raw, "full")
        input_score = readout(grams,spec)
        input_rows = rows_for([input_score]*3,spec,{**base,"step":0,"seed":-1,"method":"input"})
        pd.DataFrame(input_rows[:240]).to_csv(dest/"input.csv",index=False)
        rows, geometry, status = [],[],[]
        for seed in SEEDS:
            reservoir = np.load(b / f"res_{seed}_{recipe}.npy")
            rr = {}
            for method in METHODS:
                k,s = three_grams(*reservoir, method)
                rr[method] = (readout(k, spec) if k is not None else None, s)
            for step in STAGES:
                x = np.load(b / f"{block}_{seed}_{step}.npy")
                y = np.load(b / f"{perm}_{seed}_{step}.npy")
                if step == 0:
                    np.testing.assert_array_equal(x,y)
                for m,z in zip(ROLES,(x,y,reservoir),strict=True):
                    geometry.append(dict(**base, seed=seed, step=step, role=m,
                                         detour_partial=partial_rank(cdist(z[0,SOURCE],z[0,TARGET]), walls)))
                for method in METHODS:
                    info = dict(**base, step=step, seed=seed, method=method)
                    a, sa = three_grams(*x, method)
                    p, sp = three_grams(*y, method)
                    r, sr = rr[method]
                    status.append(dict(**info, blocking=sa, permeable=sp, reservoir=sr))
                    if a is None or p is None or r is None:
                        continue
                    audit = dest/f"seed_{seed}_predictions.npz" if (
                        step==600 and method=="full" and vis=="blind" and history=="attempted") else None
                    rows.extend(rows_for((readout(a,spec),readout(p,spec),r),spec,info,audit))
            print(layout, vis, history, seed, "scored",flush=True)
        pd.DataFrame(rows).to_csv(dest/"scores.csv",index=False)
        pd.DataFrame(geometry).to_csv(dest/"geometry.csv",index=False)
        pd.DataFrame(status).to_csv(dest/"graph_status.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("banks", type=Path)
    p.add_argument("layout", choices=LAYOUTS)
    p.add_argument("--ready-log", type=Path)
    a = p.parse_args()
    run(a.out, a.banks, a.layout, a.ready_log)
