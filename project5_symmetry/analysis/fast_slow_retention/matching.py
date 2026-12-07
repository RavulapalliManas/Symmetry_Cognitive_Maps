"""Retention equivalence and source-only goal calibration."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .task import LAGS

PENALTIES = (.0001, .001, .01, .1)
GOALS_PER_SPLIT = 24


def retention(fit, test, ambiguous, swapped):
    """Each batch contains both rooms at each lag under paired actions."""
    def score(model, h, reverse=False):
        truth = np.broadcast_to(np.arange(2), h.shape[:2]).ravel()
        return float(np.mean(model.predict(h.reshape(-1,h.shape[-1])) == (1-truth if reverse else truth)))

    out = {"retention": [], "ambiguous": [], "swapped": []}
    for i in range(len(LAGS)):
        data = fit[:,:,i]
        truth = np.broadcast_to(np.arange(2), data.shape[:2]).ravel()
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        probe.fit(data.reshape(-1,data.shape[-1]),truth)
        out["retention"].append(score(probe,test[:,:,i]))
        out["ambiguous"].append(score(probe,ambiguous[:,:,i]))
        out["swapped"].append(score(probe,swapped[:,:,i],True))
    np.testing.assert_array_equal(out["ambiguous"], np.full(len(LAGS), .5))
    np.testing.assert_allclose(out["swapped"], out["retention"], atol=1e-12, rtol=0)
    return out


def forecast_contrast(prediction, revelation):
    """Zero for identical predictions and one for the exact paired reveal."""
    p = prediction[:,0]-prediction[:,1]
    y = revelation[:,0]-revelation[:,1]
    power = np.square(y).sum(axis=-1)
    if not np.isfinite(power).all() or np.min(power) <= 0:
        raise ValueError("a forecast probe does not have distinct future views")
    return (p*y).sum(axis=-1)/power


def acquisition_vector(record):
    return np.array([*record["retention"], record["reveal_contrast"], record["view_mse"]])


def intervals(pairs, *, confidence=.95, seed=162891, resamples=10000):
    pairs = np.asarray(pairs, dtype=float)
    if pairs.ndim == 1:
        pairs = pairs[:,None]
    n, k = pairs.shape
    if n < 2 or not np.isfinite(pairs).all():
        raise ValueError("intervals require finite observations from independent paired seeds")
    rng = np.random.default_rng(seed)
    bootstrap = pairs[rng.integers(n,size=(resamples,n))].mean(1)
    tail = (1-confidence)/(2*k)
    return np.quantile(bootstrap,[tail,1-tail],axis=0)


def equivalence(deltas, margins):
    deltas = np.asarray(deltas)
    margins = np.asarray(margins)
    limits = intervals(deltas)
    passed = bool(np.all(limits[0] > -margins) and np.all(limits[1] < margins))
    return dict(passed=passed, mean=deltas.mean(0).tolist(), limits=limits.tolist(),
                margins=margins.tolist())


@dataclass(frozen=True)
class GoalDesign:
    fields: np.ndarray
    folds: tuple


def goal_design(xy, key):
    """Canonical source coordinates define shared held-out fields for the scorer."""
    rng = np.random.default_rng(key)
    possible = [(a,b) for a,b in combinations(range(len(xy)),2)
                if np.linalg.norm(xy[a]-xy[b]) >= 3.]
    pair = np.asarray(possible)[rng.permutation(len(possible))[:2*GOALS_PER_SPLIT]]
    if len(pair) != 2*GOALS_PER_SPLIT:
        raise ValueError("too few distinct goal fields")
    bump = np.exp(-cdist(xy,xy,"sqeuclidean")/(2*2.8**2))
    weight = rng.uniform(.35,.65,len(pair))
    fields = bump[:,pair[:,0]]*weight + bump[:,pair[:,1]]*(1-weight)
    blocks = np.array_split(rng.permutation(len(xy)),5)
    folds = tuple((np.concatenate([b for j,b in enumerate(blocks) if j not in (i,(i+1)%5)]),
                   blocks[i],blocks[(i+1)%5]) for i in range(5))
    return GoalDesign(fields,folds)


def ridge(features, labels, alpha):
    offset = features.mean(0)
    center = labels.mean(0)
    x = features-offset
    reg = max(np.square(x).sum()/len(x),1e-12)*alpha
    # Dual fit is small, since only source fit cells provide labels.
    gram = np.einsum("ij,kj->ik", x, x)
    dual = solve(gram + reg*np.eye(len(x)), labels-center, assume_a="pos")
    beta = np.einsum("ij,ik->jk", x, dual)
    return offset,center,beta


def prediction(x, fit, gain=1.):
    offset, center, beta = fit
    return center + gain*np.einsum("...j,jk->...k", x-offset, beta)


def normalized_error(p,y,var):
    return np.mean((p-y)**2/var,axis=0)


def source_fit(fit, calibrate, held, design):
    """All feature arguments are source only. The returned coefficients remain frozen."""
    y = design.fields
    var = y.var(0)
    if np.any(var <= 0):
        raise ValueError("source goal variance must be positive")
    grid = []
    for alpha in PENALTIES:
        dev = []
        fits = []
        for train, cal, test in design.folds:
            fitted = ridge(fit[train],y[train],alpha)
            fits.append(fitted)
            p = prediction(calibrate[cal],fitted)
            dev.append(normalized_error(p,y[cal],var)[:GOALS_PER_SPLIT].mean())
        grid.append((float(np.mean(dev)),alpha,fits))
    _,alpha,fitted = min(grid,key=lambda key: (key[0],key[1]))
    scale_terms = []
    held_predictions = []
    for (train, cal, test), head in zip(design.folds, fitted, strict=True):
        y0 = head[1]
        p = (prediction(calibrate[cal],head)-y0)[:,GOALS_PER_SPLIT:]
        loss = (y[cal]-y0)[:,GOALS_PER_SPLIT:]
        v = var[GOALS_PER_SPLIT:]
        scale_terms.append([np.mean(np.square(p)/v),np.mean(p*loss/v),np.mean(np.square(loss)/v)])
        held_predictions.append((prediction(held[test],head)-y0,y0,y[test]))
    return dict(penalty=alpha,heads=fitted,coefs=np.mean(scale_terms,axis=0),
                held=held_predictions,variance=var)


def source_match(fits, maximum=.75, max_gap=.08):
    coefs = np.stack([p["coefs"] for p in fits.values()])
    sq,cross,null = coefs.T
    target = max(sq-2*cross+null)
    if not np.isfinite(target) or target > maximum or target > min(null):
        return dict(passed=False, reason="no feasible common calibration loss",
                    calibration=float(target) if np.isfinite(target) else None, gained={}, held={})
    gains = {}
    held = {}
    for name, data in fits.items():
        a,b,c = data["coefs"]
        def loss(g):
            return a*g*g-2*b*g+c
        right = min(1.,b/a) if a>0 and b>0 else 0.
        if c <= target:
            gain = 0.
        elif np.isclose(loss(right),target,atol=1e-12,rtol=0):
            gain = right
        else:
            gain = brentq(lambda g: loss(g)-target,0.,right)
        np.testing.assert_allclose(loss(gain),target,atol=1e-9,rtol=0)
        gains[name] = float(gain)
        held[name] = float(np.mean([normalized_error(mu+gain*u,y,data["variance"])[GOALS_PER_SPLIT:].mean()
                                   for u,mu,y in data["held"]]))
    gap = max(held.values())-min(held.values())
    success = max(held.values()) <= maximum and gap <= max_gap
    return dict(passed=bool(success), reason=None if success else "held-out source fit missed gate",
                calibration=float(target), gained=gains, held=held, source_gap=gap)


def target_score(features, model, gain, design):
    """Run only after source matching, with no gain or penalty changes."""
    y = design.fields
    var = model["variance"]
    raw = []
    for (_,_,test),head in zip(design.folds,model["heads"],strict=True):
        score = prediction(features[test],head,gain)[:,GOALS_PER_SPLIT:]
        true = y[test,GOALS_PER_SPLIT:]
        norm = np.linalg.norm(score-score.mean(0),axis=0)*np.linalg.norm(true-true.mean(0),axis=0)
        alignment = np.sum((score-score.mean(0))*(true-true.mean(0)),axis=0)
        shape = np.divide(alignment,norm,out=np.zeros_like(alignment),where=norm>1e-12)
        raw.append((normalized_error(score,true,var[GOALS_PER_SPLIT:]),shape))
    return np.asarray(raw)


def known_answers():
    rng = np.random.default_rng(42359)
    prediction = rng.normal(size=(12,2,147))
    np.testing.assert_allclose(forecast_contrast(prediction,prediction),1.)
    np.testing.assert_array_equal(
        forecast_contrast(np.repeat(prediction[:,:1],2,axis=1),prediction),0.)

    # Independent paired examples with a room signal in only one feature.
    def planted_probe():
        nuisance = rng.normal(size=(24,1,len(LAGS),4))
        data = np.repeat(nuisance,2,axis=1)
        data[...,0] = np.array([-4.,4.])[None,:,None]
        return data

    fit, test = planted_probe(), planted_probe()
    ambiguous = np.repeat(test[:,:1],2,axis=1)
    ambiguous[...,0] = 0.
    positive = retention(fit,test,ambiguous,test[:,::-1])
    np.testing.assert_array_equal(positive["retention"],np.ones(len(LAGS)))
    # Remove the planted room feature only at the last lag.
    test[:,:,-1] = ambiguous[:,:,-1]
    erased = retention(fit,test,ambiguous,test[:,::-1])
    np.testing.assert_array_equal(erased["retention"],[1.,1.,1.,1.,.5])

    g = goal_design(np.stack(np.unravel_index(np.arange(36),(6,6)),axis=1),228)
    # A shared spatial code transfers; a reversed target code does not.
    x = g.fields.copy()
    same = source_fit(x,x,x,g)
    match = source_match({"a":same,"b":same})
    assert match["passed"]
    gain = match["gained"]["a"]
    a = target_score(x,same,gain,g)
    b = target_score(2*x.mean(0)-x,same,gain,g)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a[:,0].mean() < b[:,0].mean()
    mismatch = source_fit(x,x,2*x.mean(0)-x,g)
    rejected = source_match({"a":same,"b":mismatch})
    assert not rejected["passed"] and rejected["reason"]=="held-out source fit missed gate"

    # The strong centered predictor has gain 1 and the weak one gain .8.
    # Their exact common squared error after matching is (1 - .8)^2.
    ones = np.ones((1,2*GOALS_PER_SPLIT))
    zeros = np.zeros_like(ones)
    def source_plant(scale):
        return dict(coefs=np.array([scale**2,scale,1.]),variance=ones[0],
                    held=[(scale*ones,zeros,ones)])
    scaled = source_match({"strong":source_plant(1.),"weak":source_plant(.8)})
    assert scaled["passed"]
    np.testing.assert_allclose([scaled["gained"]["strong"],scaled["gained"]["weak"]],[.8,1.])
    np.testing.assert_allclose(list(scaled["held"].values()),[.04,.04])

    matched = np.zeros((8,len(LAGS)+2))
    one_bad_lag = matched.copy()
    one_bad_lag[:,-3] = .08
    margins = np.full(matched.shape[1],.05)
    assert equivalence(matched,margins)["passed"]
    assert not equivalence(one_bad_lag,margins)["passed"]
    return dict(retention_accuracy=positive["retention"],ambiguous_accuracy=positive["ambiguous"],
                late_signal_removed_accuracy=erased["retention"],
                matched_source_nmse=scaled["held"],calibration_gains=scaled["gained"],
                planted_source_mismatch_rejected=True,planted_late_lag_mismatch_rejected=True,
                shared_target_nmse=float(a[:,0].mean()),reversed_target_nmse=float(b[:,0].mean()))
