"""Identity strength as a function of time since entry, one estimator for rats, planted spikes and networks.

Unit of data: a visit v to compartment c(v). Counts K[v, b, s, n] and dwell D[v, b, s] (s) for time-since-entry bin b,
local state s = (position bin, running-direction quadrant), cell n.
Model of cell n:  rate = g_n(direction) * lam_n,c(position);  mu_n = its compartment-free map.
Identity regressor (visit held out of every map):  l = log(lam_c / mu).  Strength alpha_b: the one-parameter fit of
rate ~ scale_{n,b} * g * mu * exp(alpha_b * l), the scale of each cell in each bin profiled out, so a change of firing rate
with time since entry (or of speed, or of attention) does not enter. alpha = 1: the maps learned on other visits predict
this visit's differences in full; alpha = 0: none of the identity signal in those maps is present.
A slow gain of each cell over the session (Gaussian in time, sd 120 s, the visit itself left out) is an offset.
Position and direction are matched across bins: zone = depth from the door x inbound/outbound; only zones with MIN_ZONE_S
of dwell in every bin count, and every bin gets the same zone weights (the smallest dwell over bins).
The identity maps come from all time bins (primary readout 'all') or from the first two bins only ('early': how much of the
identity signal present just after entry is still there later).
Null: compartment labels permuted over visits within the session, everything recomputed.

Peak memory: one session, 150 visits x 5 bins x 168 states x 45 cells x 4 B = 227 MB for K (float32); maps
150 x 42 x 45 x 8 B = 2 MB each. Bounded by MAX_CELLS = 60. Under 0.8 GB.
"""
from __future__ import annotations

import numpy as np

MIN_ZONE_S = 1.0       # s of dwell a zone needs in every bin of a session
KAPPA = 1.0            # s of pseudo-dwell that pulls lam_c toward mu
RATE_FLOOR = 0.02      # Hz


def smooth_matrix(nu, nv, sigma=0.7):
    """Row-normalised not: plain Gaussian weights between position bins (applied to counts and dwell alike)."""
    u, v = np.meshgrid(np.arange(nu), np.arange(nv), indexing='ij')
    p = np.c_[u.ravel(), v.ravel()].astype(float)
    d2 = ((p[:, None] - p[None]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2)) * (d2 <= (3 * sigma) ** 2)


def zone_weights(D, zone, n_zone, min_s=MIN_ZONE_S):
    """Weight per (bin, state): every kept zone gets the same total dwell in every bin."""
    Dz = np.zeros((D.shape[1], n_zone))
    for z in range(n_zone):
        Dz[:, z] = D[:, :, zone == z].sum((0, 2))
    keep = (Dz >= min_s).all(0)
    tgt = np.where(keep, Dz.min(0), 0.0)
    wz = np.where(Dz > 0, tgt[None] / np.maximum(Dz, 1e-12), 0.0)
    return wz[:, zone], keep, Dz


class Session:
    """K (V,B,S,N), D (V,B,S), label (V,), pos_of (S,) position bin of a state, dir_of (S,), zone (S,), Sm (P,P)."""

    def __init__(self, K, D, label, pos_of, dir_of, zone, Sm, n_comp, n_dir, direction=True, unmatched=False, train_bins=None, visit_time=None, gain_sd=120.0):
        self.K, self.D, self.label = K, D, np.asarray(label)
        self.pos_of, self.dir_of, self.zone, self.Sm = pos_of, dir_of, zone, Sm
        self.C, self.nd = n_comp, n_dir
        V, B, S, N = K.shape
        self.P = Sm.shape[0]
        self.w, self.keep, self.Dz = zone_weights(D, zone, zone.max() + 1)
        if unmatched:
            self.w = np.ones_like(self.w)
        Kx = K.sum(1).astype(float); Dx = D.sum(1)                            # (V,S,N), (V,S)
        self.g = self._direction_gain(Kx.sum(0), Dx.sum(0)) if direction else np.ones((self.nd, N))
        if train_bins is not None:                                            # maps from these time bins only (secondary readout)
            Kx = K[:, list(train_bins)].sum(1).astype(float); Dx = D[:, list(train_bins)].sum(1)
        gs = self.g[dir_of]                                                   # (S,N)
        self.G = np.ones((V, N)) if visit_time is None else self._slow_gain(K.sum(1).astype(float), D.sum(1), gs, np.asarray(visit_time, float), gain_sd)
        onehot = np.zeros((self.P, S)); onehot[pos_of, np.arange(S)] = 1
        self.kp = np.einsum('ps,vsn->vpn', onehot, Kx)                        # counts per visit and position
        self.dp = np.stack([onehot @ (Dx[v][:, None] * gs) * self.G[v] for v in range(V)])   # gain-corrected dwell
        self.kp = np.einsum('pq,vqn->vpn', Sm, self.kp); self.dp = np.einsum('pq,vqn->vpn', Sm, self.dp)
        # test-side arrays, weighted: counts and g-corrected dwell per visit, bin, position
        self.tk = np.zeros((V, B, self.P, N)); self.td = np.zeros((V, B, self.P, N))
        for s in range(S):
            self.tk[:, :, pos_of[s]] += self.w[None, :, s, None] * K[:, :, s]
            self.td[:, :, pos_of[s]] += self.w[None, :, s, None] * D[:, :, s, None] * gs[s] * self.G[:, None]

    def _direction_gain(self, k, d):
        N = k.shape[1]
        g = np.ones((self.nd, N))
        for _ in range(3):
            kp = np.zeros((self.P, N)); dp = np.zeros((self.P, N))
            np.add.at(kp, self.pos_of, k); np.add.at(dp, self.pos_of, d[:, None] * g[self.dir_of])
            lam = (self.Sm @ kp) / np.maximum(self.Sm @ dp, 1e-9)
            ex = d[:, None] * lam[self.pos_of]
            for q in range(self.nd):
                m = self.dir_of == q
                g[q] = (k[m].sum(0) + 2.0) / (ex[m].sum(0) + 2.0)
            occ = np.array([d[self.dir_of == q].sum() for q in range(self.nd)])
            g /= np.maximum((occ[:, None] * g).sum(0) / occ.sum(), 1e-9)
        return g

    def _slow_gain(self, k, d, gs, t, sd):
        """Per visit and cell: counts over expectation in the surrounding visits (Gaussian in time, the visit itself left out,
        every compartment together), so that slow drift of a cell's rate over the session is an offset and not identity."""
        kp = np.zeros((self.P, k.shape[2])); dp = np.zeros_like(kp)
        np.add.at(kp, self.pos_of, k.sum(0)); np.add.at(dp, self.pos_of, d.sum(0)[:, None] * gs)
        lam = (self.Sm @ kp) / np.maximum(self.Sm @ dp, 1e-9)
        e = np.einsum('vs,sn->vn', d, gs * lam[self.pos_of]); n = k.sum(1)
        W = np.exp(-(t[:, None] - t[None]) ** 2 / (2 * sd ** 2)); np.fill_diagonal(W, 0.0)
        return (W @ n + 2.0) / (W @ e + 2.0)

    def regressors(self, label):
        """l (V,P,N) = log(lam_c / mu) and mu (V,P,N) with the visit left out of every map."""
        V = len(label)
        KC = np.stack([self.kp[label == c].sum(0) for c in range(self.C)])
        DC = np.stack([self.dp[label == c].sum(0) for c in range(self.C)])
        kc = KC[label] - self.kp; dc = DC[label] - self.dp
        # mu: mean over compartments of rates, each compartment weighted by its dwell (held-out visit removed)
        kt = KC.sum(0)[None] - self.kp; dt = DC.sum(0)[None] - self.dp
        mu = (kt + RATE_FLOOR * KAPPA) / (dt + KAPPA)
        lam = (kc + KAPPA * mu) / (dc + KAPPA)
        return np.log(lam / mu), mu

    def all_rates(self, label, v):
        """Rates (C,P,N) of every compartment with visit v left out."""
        KC = np.stack([self.kp[(label == c)].sum(0) for c in range(self.C)])
        DC = np.stack([self.dp[(label == c)].sum(0) for c in range(self.C)])
        KC[label[v]] -= self.kp[v]; DC[label[v]] -= self.dp[v]
        mu = (KC.sum(0) + RATE_FLOOR * KAPPA) / (DC.sum(0) + KAPPA)
        return (KC + KAPPA * mu) / (DC + KAPPA), mu

    def stats(self, label=None, cells=None):
        """Per bin: the sufficient arrays of the profiled likelihood."""
        label = self.label if label is None else label
        l, mu = self.regressors(label)
        return l, mu


def loglik_terms(sess, label, alphas):
    """Weighted profiled log likelihood of every bin on a grid of alpha: (B, len(alphas), N)."""
    l, mu = sess.regressors(label)
    V, B, P, N = sess.tk.shape
    out = np.zeros((B, len(alphas), N))
    for b in range(B):
        k, d = sess.tk[:, b], sess.td[:, b]
        n = k.sum((0, 1))
        kl = (k * l).sum((0, 1))
        base = d * mu
        for i, a in enumerate(alphas):
            z = (base * np.exp(a * l)).sum((0, 1))
            out[b, i] = a * kl - np.where(n > 0, n * np.log(np.maximum(z, 1e-12)), 0.0)
    return out


ALPHAS = np.round(np.arange(-1.5, 3.0001, 0.05), 3)


def peak(ll, alphas=ALPHAS):
    """Maximum of a log-likelihood row on the grid, parabolic refinement. NaN if flat."""
    i = int(np.argmax(ll))
    if np.ptp(ll) < 1e-9:
        return np.nan
    if i in (0, len(ll) - 1):
        return float(alphas[i])
    y0, y1, y2 = ll[i - 1:i + 2]
    den = y0 - 2 * y1 + y2
    return float(alphas[i] + (0.5 * (y0 - y2) / den if den < 0 else 0) * (alphas[1] - alphas[0]))


def alpha_curve(ll_list):
    """alpha per bin from the summed log likelihoods of several sessions (each B x G)."""
    L = np.sum(ll_list, 0)
    return np.array([peak(L[b]) for b in range(L.shape[0])])


def permuted(label, rng):
    return label[rng.permutation(len(label))]


def decode(sess, label, win, n_win, spikes, Dws_state, Dws_win, Dws_t, win_bin, win_visit, win_w, rng):
    """Compartment decoding of time windows with the position and direction of every sample known. spikes: (window, state,
    cell) arrays; (Dws_win, Dws_state, Dws_t): dwell triplets. Returns weighted accuracy and mean posterior of the true
    compartment per window bin, plus the per-window arrays."""
    V = len(label)
    LL = np.zeros((n_win, sess.C))
    sw, ss, sc = spikes
    gs = sess.g[sess.dir_of]
    order_v = win_visit[sw]
    dv = win_visit[Dws_win]
    for v in np.unique(win_visit):
        lam, _ = sess.all_rates(label, v)                      # C,P,N
        loglam = np.log(lam)
        m = order_v == v
        for c in range(sess.C):
            np.add.at(LL[:, c], sw[m], loglam[c][sess.pos_of[ss[m]], sc[m]])
        m = dv == v
        st = Dws_state[m]
        tot = np.einsum('csn,sn->cs', lam[:, sess.pos_of[st]], gs[st] * sess.G[v]) * Dws_t[m][None]
        for c in range(sess.C):
            np.add.at(LL[:, c], Dws_win[m], -tot[c])
    LL -= LL.max(1, keepdims=True)
    post = np.exp(LL); post /= post.sum(1, keepdims=True)
    tie = post + rng.random(post.shape) * 1e-9
    ok = (tie.argmax(1) == label[win_visit]).astype(float)
    pt = post[np.arange(n_win), label[win_visit]]
    B = win_bin.max() + 1
    acc = np.array([np.average(ok[win_bin == b], weights=win_w[win_bin == b]) if win_w[win_bin == b].sum() > 0 else np.nan for b in range(B)])
    pm = np.array([np.average(pt[win_bin == b], weights=win_w[win_bin == b]) if win_w[win_bin == b].sum() > 0 else np.nan for b in range(B)])
    return acc, pm, ok, pt
