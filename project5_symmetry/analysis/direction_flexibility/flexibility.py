"""Measure the use of the same latent directions before and after new target labels."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist

from direction_score import primal
from goal_transfer_checkpoint import XY, exact_inputs
from pca_copy import PENALTIES as SOURCE_PENALTIES
from wall_goal_score import cols_center, match, readout, three_grams
from wall_goal_features import SOURCE, TARGET

ALPHAS = np.array([.0001, .001, .01, .03, .1, .3, 1., 3.])
BUDGETS = (0, 4, 8, 16, 32)
KEYS = {"development": 161070301, "confirmation": 161070409}
ROLES = ("trained", "open", "reservoir")
MODELS = ("top12", "with_band", "with_higher_band", "with_random_band", "band_only", "native", "rbf")
BASELINES = ("coordinate", "vision", "constant")


def make_design(distance, phase):
    rng = np.random.default_rng(KEYS[phase])
    parity = int(phase == "development")
    accessible = (XY[:, 1] % 2 == parity)
    start = np.flatnonzero((XY[:, 0] >= 3) & (XY[:, 0] <= 9) & accessible)
    end = np.flatnonzero((XY[:, 0] >= 11) & (XY[:, 0] <= 17) & accessible)
    triples = []
    while len(triples) < 48:
        draw = tuple(sorted(rng.choice(start, size=3, replace=False)))
        if draw not in triples:
            triples.append(draw)
    pairs = []
    while len(pairs) < 48:
        draw = tuple(sorted(rng.choice(end, size=2, replace=False)))
        if draw not in pairs and np.linalg.norm(XY[draw[0]] - XY[draw[1]]) >= 5:
            pairs.append(draw)
    centers = np.asarray(pairs)
    gaussian = np.exp(-cdist(XY[TARGET], XY[centers.ravel()], "sqeuclidean") / (2 * 2.5**2))
    polarity = rng.choice((-1, 1), size=48)
    patch = (gaussian[:, ::2] - gaussian[:, 1::2]) * polarity
    patch *= .20 / np.sqrt(np.mean(patch**2, axis=0))
    support_pool, test = np.split(rng.permutation(TARGET), [48])
    support_orders = np.stack([rng.permutation(support_pool) for _ in range(16)])
    y = np.exp(-.1 * distance[:, triples]).mean(axis=2)
    change = np.zeros_like(y)
    change[TARGET] = patch
    return dict(wall=y, change=change, centers=np.asarray(triples), patch_centers=centers,
                polarity=polarity, folds=np.stack([rng.permutation(SOURCE) for _ in range(2)]),
                support=support_orders, test=np.sort(test))


def design_checks(a, b):
    for k in ("centers", "patch_centers"):
        assert not set(a[k].ravel()).intersection(b[k].ravel())
    for d in (a, b):
        assert set(d["support"].ravel()).isdisjoint(d["test"])
        assert np.all(d["change"][SOURCE] == 0)
        np.testing.assert_allclose(d["change"][TARGET].std(axis=0)**2 +
                                   d["change"][TARGET].mean(axis=0)**2, .04, atol=1e-14)


def load_banks(repository, cohort, seed):
    source = repository / "outputs/environment_memory"
    if cohort == "doorway_159":
        bank = source / "wall_directions/banks"
        files = (f"transparent_{seed}.npy", f"open_{seed}.npy", f"reservoir_{seed}_0.npy")
    else:
        layout = cohort.removesuffix("_158")
        p = source / "wall_goal_transfer"
        bank = p / "banks" / f"{layout}_blind_attempted"
        recipe = json.loads((p / "results" / layout / "blind_attempted/reservoir.json").read_text())["recipe"]
        files = (f"transparent_{seed}_600.npy", f"open_{seed}_600.npy", f"res_{seed}_{recipe}.npy")
    return {role: np.load(bank/file).astype(float) for role, file in zip(ROLES, files, strict=True)}


def fixed_source(banks, design):
    configs = {}
    axes = {}
    for role, states in banks.items():
        a, b, c, d = states
        axes[role] = np.linalg.svd(cols_center(a[SOURCE]), full_matrices=False)[2].T
        for name in ("full", "PCA"):
            grams, status = three_grams(a, b, c, d, name)
            assert status == "ok"
            configs[role, name] = readout(grams, design)
    _, eligible, gains = match(list(configs.values()))
    gains = dict(zip(configs, gains, strict=True)) if eligible else dict.fromkeys(configs, 1.0)
    fields = design["wall"][:, 24:]
    test = design["test"]
    energy = np.mean(design["change"][test, 24:]**2, axis=0)
    stats, reference, band_cost = {}, [], {}
    max_rebuild = 0.
    for (role, name), fit in configs.items():
        _, b, _, d = banks[role]
        local_axes = axes[role]
        gain = gains[role, name]
        end = []
        costs = []
        for pp, _, i, c, j in fit["pool"]:
            label = SOURCE[i]
            evaluate = SOURCE[j]
            mu = fields[label].mean(0)
            pred = mu + gain*(pp[fit["ridge"], len(c):, 24:]-mu)
            end.append(np.mean((pred[evaluate]-fields[evaluate])**2 / fields[SOURCE].var(0), axis=0))
            if role == "trained" and name == "PCA":
                reference.append(pred)
            if name == "full":
                coefs = gain * primal(b[label], fields[label], SOURCE_PENALTIES[fit["ridge"]])
                f = d-b[label].mean(0)
                reconstruction = mu+f@coefs
                max_rebuild = max(max_rebuild, float(np.max(np.abs(pred-reconstruction))))
                band = local_axes[:,16:40]
                edited = pred.copy()
                edited[TARGET] -= f[TARGET] @ band @ (band.T @ coefs)
                np.testing.assert_array_equal(edited[SOURCE], pred[SOURCE])
                costs.append(np.mean(((pred[test]-fields[test])**2 -
                                      (edited[test]-fields[test])**2), axis=0)/energy)
        stats[role, name] = float(np.mean(end))
        if name == "full":
            band_cost[role] = np.mean(costs, axis=0)
    assert max_rebuild < 1e-8
    errors = list(stats.values())
    return (np.mean(reference, axis=0), axes, band_cost, eligible and max(errors) <= .75
            and max(errors)-min(errors) <= .08, stats, max_rebuild)


def projection(Z, train, test):
    ctr = Z[train].mean(0)
    x = Z[train] - ctr
    y = Z[test] - ctr
    return x, y


def gram_linear(fit, query):
    scale = max(np.square(fit).sum()/len(fit), 1e-12)
    return fit @ fit.T / scale, query @ fit.T / scale


def gram_rbf(fit, query):
    d = cdist(fit, fit, "sqeuclidean")
    bandwidth_sq = max(float(np.median(d[np.triu_indices(len(fit), 1)])), 1e-12)
    k = np.exp(-d / (2*bandwidth_sq))
    q = np.exp(-cdist(query, fit, "sqeuclidean")/(2*bandwidth_sq))
    return k, q


def linear_sets(z_b, z_d, basis, rng):
    U = np.concatenate((basis[:,12:16], basis[:,64:]), axis=1)
    mixing, _ = np.linalg.qr(rng.normal(size=(U.shape[1],24)))
    random = U@mixing[:, :24]
    idx = [("with_band", basis[:,16:40]), ("with_higher_band",basis[:,40:64]),
           ("with_random_band",random)]
    lead = (z_b@basis[:,:12], z_d@basis[:,:12])
    ans = {"top12": (lead,), "native": ((z_b,z_d),)}
    ans.update({key:(lead,(z_b@p,z_d@p)) for key,p in idx})
    ans["band_only"] = ((z_b@basis[:,16:40],z_d@basis[:,16:40]),)
    return ans


def centered_grams(K, Q):
    mid = K.mean(0)
    return (K-mid-mid[:,None]+mid.mean(),
            Q-Q.mean(axis=1,keepdims=True)-mid+mid.mean())


def regress(K, Q, labels, alphas):
    K, Q = centered_grams(K, Q)
    val, V = eigh(K)
    scale = max(float(np.trace(K)/len(K)), 1e-12)
    coef = V.T @ cols_center(labels)
    weights = coef[None]/(np.maximum(val,0)[None,:,None]+scale*alphas[:,None,None])
    return (Q@V)[None] @ weights + labels.mean(0)


def matrices(model, support, test, linear, zb, zd):
    if model in linear:
        comps = []
        for U, V in linear[model]:
            x, y = U[support], V[test]
            center = x.mean(0)
            comps.append(gram_linear(x-center,y-center))
        return tuple(sum(x) for x in zip(*comps, strict=True))
    return gram_rbf(zb[support], zd[test])


def pair_errors(p, m, base, delta):
    energy = np.square(delta).mean(0)
    change = np.square((p-m)*.5 - delta).mean(-2)/energy
    even = np.square((p+m)*.5 - base).mean(-2)/energy
    direct = (np.square(p-base-delta)+np.square(m-base+delta)).mean(-2)*.5/energy
    np.testing.assert_allclose(direct,even+change,atol=1e-12,rtol=1e-12)
    return change, even


def score_one(role, method, sets, zb, zd, reference, spec, counts, chosen=None):
    test = spec["test"]
    base, delta = (spec[name][:,24:] for name in ("wall","change"))
    labels = np.hstack([base+delta-reference, base-delta-reference])
    rows, raw = [], None
    for rep, support_set in enumerate(spec["support"]):
        for size in counts:
            support = support_set[:size]
            aa = ALPHAS if chosen is None else ALPHAS[[chosen]]
            if size == 0:
                answer = np.broadcast_to(np.hstack((reference[test],reference[test])),
                                         (len(aa), len(test), 48))
            elif method == "constant":
                answer = np.broadcast_to(np.hstack((reference[test],reference[test]))
                                         + labels[support].mean(0), (len(aa),len(test),48))
            else:
                K, Q = matrices(method,support,test,sets,zb,zd)
                answer = np.hstack((reference[test],reference[test])) + regress(K,Q,labels[support],aa)
            p, m = np.split(answer,2,axis=2)
            changed, even = pair_errors(p,m,base[test],delta[test])
            for ix in range(len(aa)):
                for j in range(24):
                    rows.append((role,method,rep,size,ix if chosen is None else chosen,j,
                                 changed[ix,j],even[ix,j],changed[ix,j]+even[ix,j]))
            if rep == 0 and size == 16 and chosen is not None:
                raw = p[0],m[0]
    return rows,raw


def plants():
    rng = np.random.default_rng(161771551)
    target = np.repeat(np.arange(8),16)
    base = np.cos(target).reshape(-1,1)
    sign = rng.normal(size=(len(target),1))
    fit = np.arange(0,len(target),3)
    test = np.setdiff1d(np.arange(len(target)),fit)
    x = np.column_stack([base,sign])
    planted = .50*sign
    sh = sign.copy()
    for level in sorted(set(target)):
        rows = np.flatnonzero(target==level)
        sh[rows] = rng.permutation(sh[rows])
    shuffled = np.column_stack([base,sh])
    np.testing.assert_allclose(shuffled.T@shuffled, x.T@x, atol=1e-12)
    er = []
    max_difference = 0.
    for z in (x,shuffled):
        xt, yt = projection(z,fit,test)
        k, q = gram_linear(xt,yt)
        a = np.array([.001])
        p, m = np.split(regress(k,q,np.hstack((planted[fit],-planted[fit])),a)[0],2,axis=1)
        sq = np.square(xt).sum()/len(xt)
        alternative = yt@solve(xt.T@xt+sq*a[0]*np.eye(xt.shape[1]),
                               xt.T@cols_center(planted[fit]),assume_a="pos")+planted[fit].mean(0)
        max_difference = max(max_difference,float(np.max(np.abs(p-alternative))))
        er.append(float(pair_errors(p,m,np.zeros_like(p),planted[test])[0][0]))
    assert er[0]<1e-4 and er[1]>.8 and max_difference<1e-10
    np.testing.assert_allclose(pair_errors(base[test],base[test],base[test],planted[test])[0],1)
    return {"correct_channel_error":er[0], "permuted_channel_error":er[1],
            "dual_primal_max_gap":max_difference, "zero_label_bound":1.0}


COLUMNS = ["role","method","support_rep","budget","alpha_index","goal","change","even","total"]


def execute(repo, out, design, cohort, seeds, phase, selection=None):
    examples = {}
    all_rows, state_stats, ablation = [], [], []
    vision = exact_inputs("s1")[0].mean(1).astype(float)
    for seed in seeds:
        banks = load_banks(repo,cohort,seed)
        ref,axes,cost,gate,loss,rebuild = fixed_source(banks,design)
        state_stats.extend((cohort,seed,r,m,v,gate,rebuild) for (r,m),v in loss.items())
        ablation.extend((cohort,seed,r,j,a) for r,x in cost.items() for j,a in enumerate(x))
        for role,bank in banks.items():
            _,b,_,d = bank
            sets = linear_sets(b,d,axes[role],np.random.default_rng(161897701+seed))
            for method in MODELS:
                counts = (16,) if selection is None else BUDGETS
                selected = None if selection is None else selection[role,method]
                rows,raw = score_one(role,method,sets,b,d,ref,design,counts,selected)
                all_rows.extend((cohort,seed,*row) for row in rows)
                if raw is not None and seed==seeds[0]:
                    examples[f"{role}_{method}"] = np.stack(raw)
        for method in BASELINES:
            z = XY if method == "coordinate" else vision
            selected = None if selection is None else selection[method,method]
            counts = (16,) if selection is None else BUDGETS
            rows,raw = score_one(method,method,{},z,z,ref,design,counts,selected)
            all_rows.extend((cohort,seed,*row) for row in rows)
            if raw is not None and seed==seeds[0]:
                examples[method] = np.stack(raw)
        if seed==seeds[0] and selection is not None:
            examples["source_reference"],examples["test"] = ref,design["test"]
        print(phase,cohort,seed,"matched source",gate,"max source gap",
              max(loss.values())-min(loss.values()),flush=True)
    tab = pd.DataFrame(all_rows,columns=["cohort","seed",*COLUMNS])
    assert not tab.duplicated(tab.columns[:8].tolist()).any()
    tab.to_csv(out/f"{cohort}_{phase}_scores.csv.gz",index=False,float_format="%.12g")
    pd.DataFrame(state_stats,columns=["cohort","seed","role","method","source","matched","primal_error"]
                 ).to_csv(out/f"{cohort}_{phase}_source.csv",index=False)
    pd.DataFrame(ablation,columns=["cohort","seed","role","goal","cost"]
                 ).to_csv(out/f"{cohort}_{phase}_fixed_band.csv",index=False)
    if examples:
        np.savez_compressed(out/f"{cohort}_{phase}_predictions.npz",**examples)
    return tab


def run(repo, out, stage):
    out.mkdir(parents=True,exist_ok=True)
    (out/"plant_checks.json").write_text(json.dumps(plants(),indent=2)+"\n")
    bank = repo/"outputs/environment_memory/wall_goal_transfer/banks"
    dist = {name:np.load(bank/f"{name}_design.npz")["distance"] for name in ("doorway","end_detour")}
    ds = {name: {key:make_design(d,key) for key in KEYS} for name,d in dist.items()}
    for name,pair in ds.items():
        design_checks(*pair.values())
        for key,design in pair.items():
            np.savez_compressed(out/f"{name}_{key}_design.npz",**design)
    if stage == "development":
        dev = execute(repo,out,ds["doorway"]["development"],"doorway_159",
                      tuple(range(1101,1105)),"development")
        tune = dev.groupby(["role","method","alpha_index"]).total.mean()
        vals = tune.reset_index().sort_values(["role","method","total","alpha_index"])
        frozen = vals.drop_duplicates(["role","method"])[["role","method","alpha_index"]]
        frozen.to_csv(out/"locked_penalties.csv",index=False)
        return
    tab = pd.read_csv(out/"locked_penalties.csv")
    selection = {(row.role,row.method):row.alpha_index for row in tab.itertuples()}
    for cohort,start in (("doorway_159",1105),("doorway_158",1001),("end_detour_158",1001)):
        execute(repo,out,ds[cohort.rsplit("_",1)[0]]["confirmation"],cohort,
                tuple(range(start,start+8)),"confirmation",selection)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("repo",type=Path)
    cmd.add_argument("out",type=Path)
    cmd.add_argument("stage",choices=("development","confirmation"))
    args = cmd.parse_args()
    run(args.repo,args.out,args.stage)
