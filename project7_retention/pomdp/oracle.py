"""Exact Bayesian forward filter over a `World` (model.py), and four quantities per declared
hidden variable: bound, predictive value, delay, sensory precision.

Conventions. A path has T+1 states (t = 0..T) and T actions; action t is taken at state t. State
channels observe every state, action channels observe every action, so the filter returns T+1
beliefs. A channel absent from `obs` is switched off: it enters neither the likelihood nor the
predicted observation.

Filter (the recursion of model.py, exact for the model given the sampled observations):
    b_0(s)      ∝ start(s) L_0(s)
    b_{t+1}(s') ∝ L_{t+1}(s') sum_s b_t(s) sum_a pi(a | s) l_t(a) T_a(s, s')
The belief before the observation at t (the predicted belief, normalised) is written pred_t;
pred_0 = start. p_t is the state marginal with no observations: p_0 = start, p_{t+1} = P' p_t,
P = world.policy_matrix(probs).

Reset. "The latent reset to its prior" acts on a belief b with weights w: inside each class c of
`latent.base` (the twin states), the class mass m_c = sum_{s in c} b(s) is redistributed in
proportion to w(s). A class with sum of w = 0 and a class with one member are left unchanged.
Mass never moves between classes, so everything but the latent is kept.

Per latent, per step t:
  bound       posterior probability of the true value (the ideal-observer bound); `maxpost` is
              the maximum over values, the quantity ceiling_exact.py reports.
  Both lags are defined on the split between twin states (the classes of `base`), so an
  observation that only moves mass between classes (it reveals position, not the latent) is no
  event, and the first observation of a path is an event only if it tells twins apart.
  kl          KL(b_t || reset(b_t, w = pred_t)) in nats, summed over the states with b_t > 0.
              reset(b_t, w = pred_t) keeps the class masses of b_t and gives each class the
              split pred_t had, so this is the information the observation at t gave about
              which twin state is true, sum_c m_c KL(b_t(. | c) || pred_t(. | c)), with the
              position information (the class masses) excluded. It is 0, up to rounding, when
              L_t is constant inside every class that carries mass.
  lag_moved   the primary lag: steps since the last observation that moved the filter on the
              latent, kl > kl_eps. `lag_moved` uses the first value of `kl_eps` (0.01 nats);
              `lag_moved_eps[e]` holds the lag for every value e (the sensitivity values 0.001
              and 0.1 are computed by default). The thresholds are fixed before any training.
              A latent that is known from the class masses alone gives no event: a path that
              starts outside every twin class and walks into one can have bound 1 and
              lag_moved -1, and `delays` counts a payoff onset there as n_no_information.
  lag_discriminating
              the secondary lag: steps since the last observation that tells twin states apart
              for an observer that forgot the latent: forgot = reset(pred_t, w = p_t), seen =
              forgot L_t (normalised); the total variation between seen and
              reset(seen, w = p_t) exceeds `tol`. An observation can discriminate without
              moving the filter (the value is already known), so the two lags differ. Every
              lag is -1 before its first event.
  value[k]    predictive value V_k(t), policy conditioning (worth_exact.py, generalised):
              b_r = reset(b_t, w = p_t L_t); b1 and b1_r are the predict step applied to b_t
              and b_r with the action observation at t, each normalised on its own (at t = T, and
              when `obs` holds no action channel, the step is P' b);
              d1 = b1 - b1_r; O is the (N, D) stack of `mean()` of the predicted channels
              present in `obs`. V_k = (1 / (D k)) sum_{i<k} || (P'^i d1)' O ||^2: the squared
              difference between the two predictive means of the next k observations, averaged
              over k and D. For squared-error loss this is the excess loss of the predictor
              that uses the reset belief. It uses the model, not the path, so it is defined
              where t + k > T. With no predicted channel present (D = 0) the value is 0.
  next_payoff smallest u >= t with value[1][u] > eps, or -1 if there is none in the path.

Peak memory (stated before launch). Beliefs are processed `chunk` paths at a time: chunk x N x 8
bytes per array, about 12 live copies (pred, L, b, b1, forgot, seen, the reset weights and its
four temporaries, the reset belief). chunk = 500, N = 3,000: 12 MB per array, about 145 MB. The
KL step holds 8 copies (pred, L, b, b1, the reset belief, the ratio, its log, the product), below
that peak. The propagated observation tables P^i O hold max(ks) x N x D x 8 bytes:
20 x 3,000 x 147 x 8 = 71 MB. The result holds n x (T+1) x (K + 6 + len(kl_eps) + len(ks)) x 8
bytes per latent (true, bound, maxpost, kl, lag_discriminating, next_payoff, one lag_moved per
kl_eps, one value per k): n = 2,000, T = 200, K = 3, three kl_eps, three ks: 48 MB. The caller
holds `obs`; a 147-pixel view for 2,000 x 201 steps is 473 MB as float64, so callers with large n
pass paths in batches. `precision` states its own peak.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

KL_EPS = (0.01, 0.001, 0.1)    # nats: the primary threshold of lag_moved, then the sensitivity values


def _onehot(y, K):
    return sp.csr_matrix((np.ones(len(y)), (np.arange(len(y)), y)), shape=(len(y), K))


def _tables(lat) -> dict:
    """Sparse indicators of one latent: YT (K, N) of the label, CT (classes, N) of `base`."""
    _, cls, count = np.unique(lat.base, return_inverse=True, return_counts=True)
    cls = cls.ravel()
    return dict(label=lat.label.astype(np.int64), YT=_onehot(lat.label, lat.K).T.tocsr(),
                CT=_onehot(cls, len(count)).T.tocsr(), cls=cls, multi=count[cls] > 1)


def _tv(p, q):
    return 0.5 * np.abs(p - q).sum(1)


def _kl(b, q):
    """Row-wise KL(b || q) in nats over the states with b > 0. For q = reset(b, .), q > 0 where
    b > 0; a state whose q underflowed to 0 is left out (its term is below 1e-300)."""
    ok = (b > 0) & (q > 0)
    return (b * np.log(np.divide(b, q, out=np.ones(b.shape), where=ok))).sum(1)


def _reset(b, tab, w):
    """Reset operator of the module docstring. b (n, N); w (N,) or (n, N). The split w / W_c is
    formed before it multiplies the class mass, so a class whose weight sits on one state
    returns that state's mass bit for bit."""
    w = np.atleast_2d(w)
    cls = tab['cls']
    Wc = (tab['CT'] @ w.T).T[:, cls]
    ok = (Wc > 0) & tab['multi']
    frac = np.divide(w, Wc, out=np.zeros(Wc.shape), where=ok)
    return np.where(ok, (tab['CT'] @ b.T).T[:, cls] * frac, b)


def _predict(TT, PT, probs, b, la):
    """Row-wise predict step, normalised: sum_a (b pi(a | .) l(a)) T_a, with la the (n, A)
    action-channel likelihood, or P' b when la is None."""
    if la is None:
        return (PT @ b.T).T
    out = np.zeros(b.shape)
    for a, Ta in enumerate(TT):
        out += (Ta @ (b * probs[:, a] * la[:, a:a + 1]).T).T
    out /= out.sum(1, keepdims=True)
    return out


def _likelihood(chans, obs, sl, t, shape):
    L = None
    for c in chans:
        lik = c.likelihood(obs[c.name][sl, t])
        L = lik if L is None else L * lik
    return np.ones(shape) if L is None else L


def _next_payoff(pay):
    out = np.empty(pay.shape, np.int64)
    nxt = np.full(len(pay), -1, np.int64)
    for t in range(pay.shape[1] - 1, -1, -1):
        nxt = np.where(pay[:, t], t, nxt)
        out[:, t] = nxt
    return out


def run(world, probs, states, obs, latents=None, ks=(1, 5, 20), chunk=500, tol=1e-9,
        eps=1e-12, kl_eps=KL_EPS) -> dict:
    """Filter n paths and return, per latent name, a dict of arrays over (path, step):

        true (int), post (n, T+1, K), bound, maxpost, kl, lag_moved (int),
        lag_moved_eps {e: (n, T+1) int}, lag_discriminating (int), value {k: (n, T+1)},
        next_payoff (int), and kl_eps, the (len(kl_eps),) thresholds

    as the module docstring defines them. probs: (N, A) or (A,) action probabilities pi(a | s).
    states: (n, T+1) true states, used for `true` and for the check that the filter keeps mass
    on the true state. obs: channel name -> array, as `World.observe` returns. `ks` must hold 1
    (next_payoff is defined on value[1]). kl_eps: thresholds of lag_moved in nats; the first is
    the primary one, and `lag_moved` is the same array as `lag_moved_eps[kl_eps[0]]`. `tol` is
    the total-variation tolerance of lag_discriminating."""
    kl_eps = tuple(float(e) for e in np.atleast_1d(kl_eps))
    if not kl_eps or min(kl_eps) <= 0 or len(set(kl_eps)) != len(kl_eps):
        raise ValueError('kl_eps must hold distinct positive thresholds')
    thr = np.array(kl_eps)[:, None]
    states = np.asarray(states)
    n, T = states.shape[0], states.shape[1] - 1
    N, A = world.N, world.A
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, A)))
    if probs.min() < 0 or np.abs(probs.sum(1) - 1).max() > 1e-9:
        raise ValueError('probs must be action probabilities: every row >= 0 and summing to 1')
    names = list(world.latents) if latents is None else list(latents)
    ks = tuple(int(k) for k in ks)
    if 1 not in ks:
        raise ValueError('ks must hold 1')
    unknown = set(obs) - set(world.channels) - set(world.action_channels)
    if unknown:
        raise ValueError(f'obs holds channels the world does not declare: {sorted(unknown)}')
    chans = [world.channels[c] for c in sorted(world.channels) if c in obs]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    for c, steps in [(c, T + 1) for c in chans] + [(c, T) for c in achans]:
        if obs[c.name].shape[:2] != (n, steps):
            raise ValueError(f'obs[{c.name!r}] must be (n, {steps}, ...), got {obs[c.name].shape}')

    P = world.policy_matrix(probs)
    PT = P.T.tocsr()
    TT = [Ta.T.tocsr() for Ta in world.transition]
    p = np.empty((T + 1, N))
    p[0] = world.start
    for t in range(T):
        p[t + 1] = PT @ p[t]
    G = [np.hstack([c.mean() for c in chans if c.predicted] + [np.zeros((N, 0))])]
    D = G[0].shape[1]
    for _ in range(max(ks) - 1 if D else 0):
        G.append(P @ G[-1])

    tabs = {name: _tables(world.latents[name]) for name in names}
    res = {}
    for name in names:
        K = world.latents[name].K
        moved = {e: np.empty((n, T + 1), np.int64) for e in kl_eps}
        res[name] = dict(true=tabs[name]['label'][states], post=np.empty((n, T + 1, K)),
                         bound=np.empty((n, T + 1)), maxpost=np.empty((n, T + 1)),
                         kl=np.empty((n, T + 1)), lag_moved=moved[kl_eps[0]], lag_moved_eps=moved,
                         lag_discriminating=np.empty((n, T + 1), np.int64),
                         value={k: np.zeros((n, T + 1)) for k in ks}, kl_eps=np.array(kl_eps))

    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        S = states[sl]
        m = len(S)
        rows = np.arange(m)
        # row 0: lag_discriminating; row 1 + i: lag_moved at kl_eps[i]
        last = {name: np.full((1 + len(kl_eps), m), -1, np.int64) for name in names}
        pred = np.broadcast_to(world.start, (m, N))
        for t in range(T + 1):
            L = _likelihood(chans, obs, sl, t, (m, N))
            b = pred * L
            z = b.sum(1)
            if np.any(z <= 0) or np.any(b[rows, S[:, t]] <= 0):
                raise AssertionError(f'filter lost the true state at t={t}')
            b /= z[:, None]
            la = _likelihood(achans, obs, sl, t, (m, A)) if t < T and achans else None
            b1 = _predict(TT, PT, probs, b, la)
            for name in names:
                tab, r = tabs[name], res[name]
                post = (tab['YT'] @ b.T).T
                r['post'][sl, t] = post
                r['bound'][sl, t] = post[rows, tab['label'][S[:, t]]]
                r['maxpost'][sl, t] = post.max(1)
                kl = _kl(b, _reset(b, tab, pred))
                r['kl'][sl, t] = kl
                forgot = _reset(pred, tab, p[t])
                seen = forgot * L
                seen /= seen.sum(1, keepdims=True)
                event = np.vstack([_tv(seen, _reset(seen, tab, p[t])) > tol, kl > thr])
                last[name] = np.where(event, t, last[name])
                lag = np.where(last[name] >= 0, t - last[name], -1)
                r['lag_discriminating'][sl, t] = lag[0]
                for e, row in zip(kl_eps, lag[1:]):
                    r['lag_moved_eps'][e][sl, t] = row
                br = _reset(b, tab, p[t] * L)
                act = np.flatnonzero((br != b).any(1))
                if D and act.size:
                    d1 = b1[act] - _predict(TT, PT, probs, br[act], None if la is None else la[act])
                    keep = (d1 != 0).any(1)
                    d1, act = sp.csr_matrix(d1[keep]), act[keep]
                    acc = np.zeros(len(act))
                    for i, Gi in enumerate(G):
                        acc += ((d1 @ Gi) ** 2).sum(1)
                        if i + 1 in ks:
                            r['value'][i + 1][lo + act, t] = acc / (D * (i + 1))
                    del d1
                del forgot, seen, br
            pred = b1
            del L, b
        del pred, b1
    for r in res.values():
        r['next_payoff'] = _next_payoff(r['value'][1] > eps)
    return res


def lag_key(lag_eps) -> str:
    """Name of the lag_moved at one kl_eps in `delay_table` and in the CSV columns of
    pomdp_quantities.py: 0.001 -> 'moved_eps0.001'."""
    return f'moved_eps{float(lag_eps):g}'


def _lag(r, which, lag_eps):
    """The lag array of one latent's result: 'discriminating', or 'moved' at `lag_eps` (None:
    the primary kl_eps, `lag_moved`)."""
    if which == 'discriminating' and lag_eps is None:
        return r['lag_discriminating']
    if which != 'moved':
        raise ValueError(f"which = {which!r}, lag_eps = {lag_eps!r}: the lag is 'discriminating' "
                         "(it takes no lag_eps) or 'moved'")
    if lag_eps is None:
        return r['lag_moved']
    if float(lag_eps) not in r['lag_moved_eps']:
        raise ValueError(f'lag_moved was not computed at kl_eps = {lag_eps}; computed: '
                         f'{sorted(r["lag_moved_eps"])}')
    return r['lag_moved_eps'][float(lag_eps)]


def _onsets(r, payoff_k, eps):
    """Bool (n, T+1): the payoff onsets of `delays`."""
    if payoff_k == 1:
        pay = r['next_payoff'] == np.arange(r['next_payoff'].shape[1])
    else:
        pay = r['value'][payoff_k] > eps
    onset = pay.copy()
    onset[:, 1:] &= ~pay[:, :-1]
    return onset


def delays(result, name, which='discriminating', payoff_k=1, eps=1e-12, lag_from=None,
           lag_eps=None) -> dict:
    """One delay per payoff onset. A payoff onset is a step u with value[payoff_k][u] > eps whose
    previous step has no payoff (or u = 0). Its delay is the lag at u: 'discriminating' or
    'moved', of the latent `lag_from` (default `name`). which='moved' takes the lag at the
    primary kl_eps, or at `lag_eps`, one of the kl_eps of `run`. An onset with lag -1 has no
    information behind it and is excluded. payoff_k = 1 reads `next_payoff` (the eps of `run`);
    another k needs value[k] in the result.

    The `room` of the rooms worlds pays only after more than one step (its 1-step value is 0), so
    it needs payoff_k > 1 for onsets, and it has no lag event at all: its twins have equal views,
    and the views that tell the rooms apart are seen from the arm, outside the room classes. Its
    lag comes from `side` (lag_from='side'), whose classes add the door, arm and junction cell.

    Returns delays (the kept lags), n_onsets (all onsets), n_no_information (the excluded)."""
    onset = _onsets(result[name], payoff_k, eps)
    lag = _lag(result[name if lag_from is None else lag_from], which, lag_eps)[onset]
    return dict(delays=lag[lag >= 0], n_onsets=int(onset.sum()),
                n_no_information=int((lag < 0).sum()))


def delay_table(result, name, payoff_k=1, eps=1e-12, lag_from=None) -> dict:
    """`delays` under every lag of the result: 'discriminating' (secondary), 'moved' (primary
    kl_eps) and lag_key(e) for every kl_eps e of `run`, the primary one included. Per lag:
    median, mean, p90 (90th percentile, numpy linear interpolation; the three are nan with no
    delay), n (the delays kept), n_onsets, n_no_information. Every count comes from the arrays."""
    src = result[name if lag_from is None else lag_from]
    lags = [('discriminating', None), ('moved', None)] + [(lag_key(e), e) for e in src['lag_moved_eps']]
    out = {}
    for key, e in lags:
        d = delays(result, name, 'discriminating' if key == 'discriminating' else 'moved',
                   payoff_k, eps, lag_from, e)
        x = d['delays']
        out[key] = dict(median=float(np.median(x)) if x.size else float('nan'),
                        mean=float(x.mean()) if x.size else float('nan'),
                        p90=float(np.percentile(x, 90)) if x.size else float('nan'),
                        n=int(x.size), n_onsets=d['n_onsets'], n_no_information=d['n_no_information'])
    return out


def lag_disagreement(result, name, payoff_k=1, eps=1e-12, lag_from=None, lag_eps=None) -> dict:
    """The primary delay (lag_moved, at the primary kl_eps or at `lag_eps`) against the secondary
    one (lag_discriminating) at the payoff onsets of `delays`. n_both: the onsets where both
    delays exist; n_differ and frac_differ = n_differ / n_both: where the two differ;
    median_difference: the median of primary - secondary over the n_both onsets (nan with
    none). n_primary_only, n_secondary_only and n_neither count the other onsets, so the four
    counts sum to n_onsets."""
    onset = _onsets(result[name], payoff_k, eps)
    src = result[name if lag_from is None else lag_from]
    prim, sec = _lag(src, 'moved', lag_eps)[onset], src['lag_discriminating'][onset]
    both = (prim >= 0) & (sec >= 0)
    diff = (prim - sec)[both]
    n_both, n_differ = int(both.sum()), int((diff != 0).sum())
    return dict(n_onsets=int(onset.sum()), n_both=n_both, n_differ=n_differ,
                frac_differ=n_differ / n_both if n_both else float('nan'),
                median_difference=float(np.median(diff)) if n_both else float('nan'),
                n_primary_only=int(((prim >= 0) & (sec < 0)).sum()),
                n_secondary_only=int(((prim < 0) & (sec >= 0)).sum()),
                n_neither=int(((prim < 0) & (sec < 0)).sum()))


def first_payoff_after(result, name, events, until=None, which='discriminating',
                       lag_eps=None) -> dict:
    """Delay of the first payoff after each event, so a re-sighting of a payoff view is not a
    new onset. events: bool (n, T+1). For an event at (path i, step t), u = next_payoff[i, t],
    the smallest u >= t with value[1] > eps. The event has no payoff when u = -1, or when
    `until` (bool (n, T+1)) is set at a step in (t, u]. Otherwise its wait is u - t and its
    delay is the lag at u ('discriminating', or 'moved' at the primary kl_eps or at `lag_eps`,
    as in `delays`); a lag of -1 has no information behind it and is excluded.

    Returns delays (the kept lags), waits (aligned with delays), n_events, n_no_payoff,
    n_no_information."""
    r = result[name]
    i, t = np.nonzero(events)
    u = r['next_payoff'][i, t]
    ok = u >= 0
    if until is not None:
        c = np.cumsum(until, axis=1)
        ok &= c[i, np.where(ok, u, t)] == c[i, t]
    lag = _lag(r, which, lag_eps)[i[ok], u[ok]]
    return dict(delays=lag[lag >= 0], waits=(u - t)[ok][lag >= 0], n_events=int(len(i)),
                n_no_payoff=int((~ok).sum()), n_no_information=int((lag < 0).sum()))


def _twin_pairs(base, chunk):
    """All pairs of states in one `base` class, as (s0, s1) index arrays of at most `chunk`."""
    order = np.argsort(base, kind='stable')
    for g in np.split(order, np.flatnonzero(np.diff(base[order])) + 1):
        i, j = np.triu_indices(len(g), 1)
        for lo in range(0, len(i), chunk):
            yield g[i[lo:lo + chunk]], g[j[lo:lo + chunk]]


def precision(world, name, chunk=20_000) -> dict:
    """Sensory precision: per state channel, d' of one observation between twin states, that is
    all pairs of states in one `base` class (their labels differ, the registry enforces it).

    Returns channel -> n_pairs, frac_positive (d' > 0), median_positive (over pairs with
    d' > 0), max. A deterministic channel that separates a pair has d' = inf.

    Peak memory. `dprime` sees `chunk` pairs at a time: for a table channel three chunk x D x 8
    byte arrays (20,000 x 147 x 8 = 24 MB each, 71 MB). The pair indices of one class of m
    states are held together, m (m - 1) / 2 x 16 bytes (m = 750: 4.5 MB; m = 3,000: 72 MB). The
    exact median keeps every d', 8 bytes per pair and channel (`position` at N = 3,000: 1.12
    million pairs, 9 MB per channel)."""
    names = sorted(world.channels)
    parts = {cname: [np.zeros(0)] for cname in names}
    for s0, s1 in _twin_pairs(world.latents[name].base, chunk):
        for cname in names:
            parts[cname].append(np.asarray(world.channels[cname].dprime(s0, s1), float))
    out = {}
    for cname in names:
        d = np.concatenate(parts[cname])
        pos = d[d > 0]
        out[cname] = dict(n_pairs=int(d.size),
                          frac_positive=float(pos.size / d.size) if d.size else float('nan'),
                          median_positive=float(np.median(pos)) if pos.size else float('nan'),
                          max=float(d.max()) if d.size else float('nan'))
    return out


def summary(world, result, name, payoff_k=1, payoff_ks=(), lag_from=None) -> dict:
    """The four quantities for one latent. Every mean states its n, the number of (path, step)
    entries counted from the array; every delay statistic states its counts.

      bound, value, precision   as before.
      kl_eps            primary (the threshold of lag_moved) and all, the thresholds of `run`.
      delay             `delay_table` with the payoff onset on value[payoff_k] and the latent's
                        own lags: one entry per lag ('discriminating', 'moved', lag_key(e)).
      lag_disagreement  `lag_disagreement` for the same onsets and lags.
      delay_payoff_k<k> for every k in payoff_ks: `delay_table` with the onset on value[k] and
                        the lags of `lag_from` (default: the latent's own), plus the entry
                        'lag_disagreement' for those onsets and lags. lag_from applies to
                        these entries only."""
    r = result[name]
    kl_eps = [float(e) for e in r['kl_eps']]
    out = dict(latent=name, bound=dict(mean=float(r['bound'].mean()), n=int(r['bound'].size)),
               value={k: dict(mean=float(v.mean()), n=int(v.size)) for k, v in r['value'].items()},
               kl_eps=dict(primary=kl_eps[0], all=kl_eps), delay=delay_table(result, name, payoff_k),
               lag_disagreement=lag_disagreement(result, name, payoff_k),
               precision=precision(world, name))
    for k in payoff_ks:
        out[f'delay_payoff_k{k}'] = dict(
            delay_table(result, name, k, lag_from=lag_from),
            lag_disagreement=lag_disagreement(result, name, k, lag_from=lag_from))
    return out


def flatten(result) -> dict:
    """The arrays of a `run` result under flat keys: '<latent>.<field>', '<latent>.value.<k>',
    '<latent>.lag_moved_eps.<e>' with e as in `lag_key` ('0.001')."""
    flat = {}
    for name, r in result.items():
        for field, v in r.items():
            if field == 'value':
                flat.update({f'{name}.value.{k}': a for k, a in v.items()})
            elif field == 'lag_moved_eps':
                flat.update({f'{name}.lag_moved_eps.{e:g}': a for e, a in v.items()})
            else:
                flat[f'{name}.{field}'] = v
    return flat


def digest(flat) -> str:
    """sha256 over the flat arrays in sorted key order: key, dtype, shape, bytes."""
    h = hashlib.sha256()
    for key in sorted(flat):
        a = np.ascontiguousarray(flat[key])
        h.update(key.encode()); h.update(a.dtype.str.encode()); h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save(path, result, world, meta) -> None:
    """Write `<path>.npz` (the flat arrays) and `<path>.json` (world.spec_hash(), world.params,
    meta, sha256 of the arrays). Refuses to overwrite: an existing file of either name raises
    FileExistsError and nothing is written."""
    npz, manifest = Path(f'{path}.npz'), Path(f'{path}.json')
    for f in (npz, manifest):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    flat = flatten(result)
    npz.parent.mkdir(parents=True, exist_ok=True)
    with open(npz, 'xb') as f:
        np.savez_compressed(f, **flat)
    with open(manifest, 'x') as f:
        json.dump(dict(spec_hash=world.spec_hash(), params=world.params, meta=meta,
                       sha256=digest(flat), arrays=sorted(flat)), f, indent=1, sort_keys=True,
                  default=str)
