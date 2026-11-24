#!/usr/bin/env python3
"""Analysis A of EXPERIMENT_LEDGER.md section 39: which directions of the ideal observer's belief a network keeps. CPU only, exploratory.

Target. q_t (5 horizons x D columns): the ideal observer's rollout prediction under the network's conditioning (latch.oracle_predictions_O:
views up to t, speed bits of actions t..t+4, headings of states t+1..t+5). q^(w)_t: the same rollout from the belief of an observer
that has only the last w+1 observations and the actions between them, with the prior marginal p_{t-w} before them. q^(w) is the exact
conditional expectation of q_t given that window and the future conditioning (the random walk's actions do not depend on the state,
and the windows are nested), so no regression is fitted and the residual r^(w) = q - q^(w) is uncorrelated with every function of the window.
Memory part: r^(0) (current observation and action removed). Also r^(1) and r^(3).

Output modes: eigenvectors u_i of E[r r'] (flattened, unweighted), path split MODE. Variance s2_i = E[(r.u_i)^2]. Value under column
weights w: lambda_i = u_i' W E[r r'] u_i-type loss decrease of adding (r.u_i) u_i = s2_i * u_i' W u_i (exact, because u_i is an eigenvector), / 5D.
With W = 1, lambda_i is s2_i / 5D: value and variance are the same number, so A1 with variance held fixed is undefined for an
unweighted loss in this basis (arms original). Belief modes: eigenvectors v_i of E[db db'] (db = b - b^(0), N states), c_i = db.v_i,
variance E[c_i^2], output direction d_i = E[c_i r] / E[c_i^2], lambda_i = E[c_i^2] |d_i|^2_W / 5D; there variance and value differ.

Gain (path split GAIN): g_i = <p_i, r_i> / <r_i, r_i>, p = network rollout minus q^(w), r = ideal residual, on mode i. A memoryless
network has E g = 0 exactly, the ideal observer 1. Captured loss: 1 - <(p_i - r_i)^2> / <r_i^2>.
Age of mode i: f_i(k) = E[((q^(k) - q^(0)).u_i)^2] / E[(r.u_i)^2]; age50 = first k (interpolated) with f >= 0.5.
Decode: mode i's policy-averaged coefficient z_i = ((b - b^(0)) G_a).u_i (a function of the history only) from h_t by ridge and by a one-layer MLP,
fitted on split DEC, R2 on split GAIN.

Peak memory: modes, one chunk of 20 paths: beliefs and L 20 x 200 x N x 8 B (N <= 2,100: 67 MB each), rows 3,900 x N x 8 (66 MB) x about 6,
q 3,900 x 750 x 8 (23 MB) x 8, covariances 6 x 4.5 MB, belief covariance N^2 x 8 (35 MB): bound 1.5 GB. net: h of DEC and GAIN
anchors 2 x 39,000 x 500 x 4 B (156 MB), chunk states 40 MB, torch 350 MB, MLP batches: bound 1.5 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

T1, K_H, T_READ = 200, 5, 195
SPLITS = dict(MODE=(20000, 600), GAIN=(21000, 400), DEC=(22000, 400))      # held-out stream indices, disjoint from latch's 0..9399
WINDOWS = (0, 1, 3)
AGES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
AGE_PATHS = 120
M_KEEP, STRIDE = 60, 2


# ================================================================ statistics (pure functions; tests/project7_retention/test_belief_modes.py)
def _rank(x):
    from scipy.stats import rankdata
    return rankdata(np.asarray(x, float))


def partial_spearman(x, y, Z=()):
    """Spearman correlation of x and y with the ranks of every covariate in Z regressed out. NaN if x or y has no rank variance
    left (below 1e-9 of its own), for example when x is a monotone function of a covariate."""
    n = len(x)
    A = np.column_stack([np.ones(n)] + [_rank(z) for z in Z])
    out = []
    for v in (x, y):
        r = _rank(v)
        tot = ((r - r.mean()) ** 2).sum()
        e = r - A @ np.linalg.lstsq(A, r, rcond=None)[0]
        if tot == 0 or (e ** 2).sum() < 1e-9 * tot:
            return np.nan
        out.append(e)
    return float(out[0] @ out[1] / np.sqrt((out[0] @ out[0]) * (out[1] @ out[1])))


def mode_value(s2, U, w, width=None):
    """lambda_i = s2_i u_i' W u_i / (5 D) for modes U (5 D, M) and column weights w (D,)."""
    D = len(w)
    W = np.tile(np.asarray(w, float), U.shape[0] // D)
    return s2 * (U ** 2 * W[:, None]).sum(0) / U.shape[0]


def cue_share(U, D, cue):
    """Share of each mode's squared loading on the cue columns (bool mask over D)."""
    return (U.reshape(-1, D, U.shape[1])[:, cue] ** 2).sum((0, 1))


def gain(num, den):
    return num.sum(0) / den.sum(0)


def visible_gain(vx, vy, vxx, vxy, n):
    """Control: slope of the network's mode coefficient on the input-visible part q^(w).u (centred); 1 = ideal. n anchors."""
    vx, vy, vxx, vxy = (v.sum(0) for v in (vx, vy, vxx, vxy))
    return (vxy - vx * vy / n) / (vxx - vx ** 2 / n)


def age50(ks, f):
    """First k (linear interpolation; f(0) = 0) where f >= 0.5; inf if not reached."""
    k, v = np.r_[0, ks], np.r_[0.0, f]
    i = np.flatnonzero(v >= 0.5)
    if not len(i):
        return np.inf
    i = i[0]
    return float(k[i - 1] + (0.5 - v[i - 1]) / (v[i] - v[i - 1]) * (k[i] - k[i - 1]))


# ---------------------------------------------------------------- the four predictions, one network (or one pair) at a time
def a1_stat(g, lam, s2, age, ok):
    """A1: partial Spearman of gain and value given variance and age (NaN when value is a monotone function of variance)."""
    return partial_spearman(g[ok], lam[ok], (s2[ok], age[ok]))


def a1_variance(g, s2, age, ok):
    """Ordering by variance given age (the same number as ordering by value under an unweighted loss)."""
    return partial_spearman(g[ok], s2[ok], (age[ok],))


def a2_stat(g_arm, g_ref, lam_arm, s2, age, ok, partial=True):
    """A2: Spearman of gain change and log value change (arm minus reference, reference unweighted) across modes."""
    Z = (s2[ok], age[ok]) if partial else ()
    return partial_spearman((g_arm - g_ref)[ok], np.log(lam_arm / s2)[ok], Z)


def a2_contrast(g_arm, g_ref, share, ok, hi=0.2, lo=0.05):
    """A2 contrast: mean gain change of cue modes (share >= hi) minus that of the other modes (share < lo). Needed because the rank
    statistic has little power against a hard cut-off that moves few modes (stage realplanted)."""
    d = g_arm - g_ref
    return float(d[ok & (share >= hi)].mean() - d[ok & (share < lo)].mean())


def a3_stat(g_arm, g_ref, share, s2, ok, max_share=0.05):
    """A3: mean gain change of the modes with cue share < max_share: plain mean, variance-weighted mean, count."""
    m = ok & (share < max_share)
    d = (g_arm - g_ref)[m]
    return dict(mean=float(d.mean()), var_weighted=float((d * s2[m]).sum() / s2[m].sum()), n=int(m.sum()))


def a4_stat(g, r2, lam, ok, tau_d, tau_g):
    """A4: among decodable modes (r2 >= tau_d) the fraction with gain <= tau_g in the lower and upper half of value."""
    d = ok & (r2 >= tau_d)
    if d.sum() < 6:
        return dict(n=int(d.sum()), low=np.nan, high=np.nan, diff=np.nan)
    med = np.median(lam[d])
    lo, hi = d & (lam <= med), d & (lam > med)
    a, b = float((g[lo] <= tau_g).mean()), float((g[hi] <= tau_g).mean())
    return dict(n=int(d.sum()), low=a, high=b, diff=a - b)


def t_interval(v):
    from scipy import stats
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return dict(n=n, mean=float(v.mean()) if n else np.nan, lo=np.nan, hi=np.nan)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h))


# ================================================================ oracle pieces
def predict(TT, PT, probs, b, la):
    from project7_retention.pomdp import oracle
    return oracle._predict(TT, PT, probs, b, la)


def full_filter(TT, PT, probs, start, Lt, la):
    """b (n, T, N) from likelihoods Lt (n, T, N) and action likelihoods la (n, T - 1, A)."""
    n, T, N = Lt.shape
    b = np.empty((n, T, N))
    pred = np.broadcast_to(start, (n, N))
    for t in range(T):
        bt = pred * Lt[:, t]
        b[:, t] = bt / bt.sum(1, keepdims=True)
        if t < T - 1:
            pred = predict(TT, PT, probs, b[:, t], la[:, t])
    return b


def window_beliefs(TT, PT, probs, start, Lt, la, kmax):
    """Yields (k, B) for k = 0..kmax: B (n, T, N), B[:, t] = the belief given the observations t-k..t and the actions between,
    prior p_{t-k} (for t < k: the full filter)."""
    n, T, N = Lt.shape
    p = np.empty((T, N)); p[0] = start
    for t in range(T - 1):
        p[t + 1] = PT @ p[t]
    B = p[None] * Lt
    B = B / B.sum(2, keepdims=True)
    yield 0, B
    for k in range(1, kmax + 1):
        q = predict(TT, PT, probs, B[:, :-1].reshape(-1, N), la.reshape(-1, la.shape[2])).reshape(n, T - 1, N) * Lt[:, 1:]
        B = np.concatenate([B[:, :1], q / q.sum(2, keepdims=True)], 1)
        yield k, B


def roll(TT, PT, probs, O, B0, la, hdl, rp, rt, horizon=K_H):
    """Ideal rollout (rows, horizon * D) from beliefs B0 (rows, N) at (path rp, time rt): latch.oracle_predictions_O's roll."""
    q, out = B0, []
    for j in range(1, horizon + 1):
        q = predict(TT, PT, probs, q, la[rp, rt + j - 1])
        if hdl is not None:
            q = q * hdl[rp, rt + j]
            q = q / q.sum(1, keepdims=True)
        out.append(q @ O)
    return np.concatenate(out, 1)


def linear_map(PT, TT, probs, C, O, horizon=K_H):
    """Policy-averaged rollout: list over the current speed bit s of (N, horizon * D) maps G_s with E[rollout | b_t, s_t] = b G_s
    (valid when later actions are independent of the state, the random walk)."""
    out = []
    for s in range(C.shape[1]):
        M = 0.0
        for a, Ta in enumerate(TT):
            M = M + Ta.T.multiply((probs[:, a] * C[a, s])[:, None])
        M = M.tocsr()
        row = np.asarray(M.sum(1)).ravel()
        blocks, Oj = [], O
        for j in range(horizon):
            blocks.append((M @ Oj) / row[:, None])
            Oj = PT.T @ Oj
        out.append(np.concatenate(blocks, 1))
    return out


def world_of(tag):
    from project7_retention.analysis.interp import interp
    return interp.world_of(tag)


class Ctx:
    def __init__(self, tag):
        from project7_retention.analysis.weights import latch as lt
        from project7_retention.policies import RandomWalk
        self.lt = lt
        self.tw, self.w, self.latent, self.lay, self.exp = world_of(tag)
        W = self.w
        self.N = W.N
        self.probs = np.ascontiguousarray(np.broadcast_to(np.asarray(RandomWalk().p[:W.A], float), (W.N, W.A)))
        self.PT = W.policy_matrix(self.probs).T.tocsr()
        self.TT = [Ta.T.tocsr() for Ta in W.transition]
        self.O = lt.predicted_O(W, self.lay)
        self.gains = np.concatenate([np.full(c.width, float(getattr(c, 'gain', 1.0))) for c in self.lay.obs])
        self.cue = np.concatenate([np.full(c.width, c.kind != 'u8') for c in self.lay.obs])
        self.D = self.O.shape[1]

    def chunk(self, lo, m):
        st, obs, xo, xa = self.lt.inputs(self.w, self.lay, lo, m)
        S = st[:, :T1].astype(np.int64)
        W = self.w
        chans = [W.channels[c] for c in sorted(W.channels) if c in obs]
        Lt = np.stack([np.prod([c.likelihood(obs[c.name][:, t]) for c in chans], axis=0) for t in range(T1)], 1)
        la = np.stack([W.action_channels['speed'].likelihood(obs['speed'][:, t]) for t in range(T1 - 1)], 1)
        hd = W.channels.get('hd')
        hdl = np.stack([hd.likelihood(obs['hd'][:, t]) for t in range(T1)], 1) if hd is not None else None
        return S, obs, xo, xa, Lt, la, hdl

    def roll(self, B, la, hdl, rp, rt):
        return roll(self.TT, self.PT, self.probs, self.O, B, la, hdl, rp, rt)

    def filt(self, Lt, la):
        return full_filter(self.TT, self.PT, self.probs, self.w.start, Lt, la)

    def windows(self, Lt, la, kmax):
        return window_beliefs(self.TT, self.PT, self.probs, self.w.start, Lt, la, kmax)


def _meta(a, t0, **kw):
    from project7_retention import provenance
    from project7_retention.analysis.weights import jacobian_retention as jr
    return dict(seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                script_sha256=jr._sha(__file__), manifest=provenance.manifest(vars(a)), **kw)


def _save(fz, fj, arrays, doc):
    from project7_retention.analysis.weights import jacobian_retention as jr
    with open(fz, 'xb') as f:
        np.savez_compressed(f, **arrays)
    with open(fj, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)


# ================================================================ stage modes
def stage_modes(a):
    out = Path(a.out)
    fz, fj = out / f'modes_{a.tag}.npz', out / f'modes_{a.tag}.json'
    if fz.exists() or fj.exists():
        raise FileExistsError(fz)
    t0 = time.time()
    c = Ctx(a.tag)
    P = K_H * c.D
    lo0, n = SPLITS['MODE']
    n = a.n_paths or n
    C = {w: np.zeros((2, P, P)) for w in WINDOWS}
    Cb, X, nb = np.zeros((c.N, c.N)), np.zeros((c.N, P)), 0
    cnt = np.zeros(2)
    gate = None
    rt = np.tile(np.arange(T_READ), a.chunk); rp = np.repeat(np.arange(a.chunk), T_READ)
    for i, lo in enumerate(range(lo0, lo0 + n, a.chunk)):
        S, obs, xo, xa, Lt, la, hdl = c.chunk(lo, a.chunk)
        b = c.filt(Lt, la)
        B = b[:, :T_READ].reshape(-1, c.N)
        q = c.roll(B, la, hdl, rp, rt)
        if gate is None:                                    # the reused oracle on two paths
            L = c.w.latents[c.latent]
            perm = c.lt.class_shift(L.label.astype(np.int64), L.base.astype(np.int64))
            o2 = {k: v[:2] for k, v in obs.items()}
            qref, _, _ = c.lt.oracle_predictions_O(c.w, c.probs[0], S[:2], o2, perm, c.O, c.latent)
            gate = float(np.abs(q[:2 * T_READ].reshape(2, T_READ, -1) - qref.reshape(2, T_READ, -1)).max())
            if gate > 1e-9:
                raise SystemExit(f'q differs from latch.oracle_predictions_O by {gate}')
        for k, Bk in c.windows(Lt, la, max(WINDOWS)):
            if k not in WINDOWS:
                continue
            Bk = Bk[:, :T_READ].reshape(-1, c.N)
            r = q - c.roll(Bk, la, hdl, rp, rt)
            C[k][i % 2] += r.T @ r
            if k == 0:
                db = B - Bk
                Cb += db.T @ db; X += db.T @ r; nb += len(db)
        cnt[i % 2] += len(q)
    arr, info = {}, {}
    for w in WINDOWS:
        Call = C[w].sum(0) / cnt.sum()
        ev, U = np.linalg.eigh(Call)
        o = np.argsort(ev)[::-1][:M_KEEP]
        arr[f'U{w}'], arr[f's2_{w}'] = U[:, o], ev[o]
        half = [C[w][h] / max(cnt[h], 1) for h in (0, 1)]
        evA, UA = np.linalg.eigh(half[0]); oA = np.argsort(evA)[::-1][:M_KEEP]
        arr[f's2_{w}_halfA'] = evA[oA]
        arr[f's2_{w}_AonB'] = np.einsum('pi,pq,qi->i', UA[:, oA], half[1], UA[:, oA])      # modes of half A, variance on half B
        arr[f'diag{w}'] = np.diag(Call)
        info[f'w{w}'] = dict(total=float(np.trace(Call)), cue=float(np.diag(Call)[np.tile(c.cue, K_H)].sum()),
                             vision=float(np.diag(Call)[~np.tile(c.cue, K_H)].sum()), cum=np.cumsum(ev[o]) / np.trace(Call))
    ev, V = np.linalg.eigh(Cb / nb)
    o = np.argsort(ev)[::-1][:M_KEEP]
    arr['Vb'], arr['sb2'], arr['sb2_total'] = V[:, o], ev[o], ev.sum()
    arr['db'] = (V[:, o].T @ (X / nb)) / ev[o][:, None]                  # (Mb, P)
    # ages of U0's modes and of the belief modes (coefficient variance explained by window k)
    U = arr['U0']
    Mu, Mb = U.shape[1], arr['Vb'].shape[1]                  # 35 output modes in cue_delay (5 x 7 columns)
    E0, Ek, F0, Fk = np.zeros(Mu), np.zeros((len(AGES), Mu)), np.zeros(Mb), np.zeros((len(AGES), Mb))
    for lo in range(lo0, lo0 + min(AGE_PATHS, n), a.chunk):
        S, obs, xo, xa, Lt, la, hdl = c.chunk(lo, a.chunk)
        B = c.filt(Lt, la)[:, :T_READ].reshape(-1, c.N)
        q0U = None
        for k, Bk in c.windows(Lt, la, max(AGES)):
            if k and k not in AGES:
                continue
            Bk = Bk[:, :T_READ].reshape(-1, c.N)
            qU = c.roll(Bk, la, hdl, rp, rt) @ U
            if k == 0:
                q0U, Bk0 = qU, Bk
                E0 += ((c.roll(B, la, hdl, rp, rt) @ U - q0U) ** 2).sum(0)
                F0 += (((B - Bk0) @ arr['Vb']) ** 2).sum(0)
            else:
                j = AGES.index(k)
                Ek[j] += ((qU - q0U) ** 2).sum(0)
                Fk[j] += (((Bk - Bk0) @ arr['Vb']) ** 2).sum(0)
    arr['age_f'], arr['age_fb'] = Ek / E0, Fk / F0
    arr['ages'] = np.array(AGES)
    arr['age50'] = np.array([age50(AGES, arr['age_f'][:, i]) for i in range(Mu)])
    arr['age50_b'] = np.array([age50(AGES, arr['age_fb'][:, i]) for i in range(Mb)])
    arr['cue'], arr['gains'] = c.cue, c.gains
    _save(fz, fj, arr, _meta(a, t0, tag=a.tag, n_paths=n, n_anchors=cnt.sum(), q_gate_max_abs=gate, spec_hash=c.w.spec_hash(), **info))
    print(json.dumps(dict(tag=a.tag, gate=gate, **{k: {x: (v if not hasattr(v, '__len__') else np.round(np.asarray(v)[[0, 4, 9, 19, 34, -1]], 4).tolist()) for x, v in d.items()} for k, d in info.items()}), default=float), flush=True)


# ================================================================ stage targets (splits GAIN, DEC)
def stage_targets(a):
    out = Path(a.out)
    fz, fj = out / f'targets_{a.tag}.npz', out / f'targets_{a.tag}.json'
    if fz.exists() or fj.exists():
        raise FileExistsError(fz)
    t0 = time.time()
    c = Ctx(a.tag)
    mo = dict(np.load(out / f'modes_{a.tag}.npz'))
    G = linear_map(c.PT, c.TT, c.probs, np.asarray(c.w.action_channels['speed'].C, float), c.O)
    GU = [g @ mo['U0'] for g in G]
    ts = np.arange(0, T_READ, STRIDE)
    rt = np.tile(ts, a.chunk); rp = np.repeat(np.arange(a.chunk), len(ts))
    arr, Z = {}, {}
    for sp in ('GAIN', 'DEC'):
        lo0, n = SPLITS[sp]
        acc = {}
        def put(k, v): acc.setdefault(k, []).append(np.asarray(v, np.float32))
        for lo in range(lo0, lo0 + n, a.chunk):
            S, obs, xo, xa, Lt, la, hdl = c.chunk(lo, a.chunk)
            B = c.filt(Lt, la)[:, ts].reshape(-1, c.N)
            wb = {k: Bk[:, ts].reshape(-1, c.N) for k, Bk in c.windows(Lt, la, max(WINDOWS)) if k in WINDOWS}
            s = np.asarray(xa[:, ts, 0]).reshape(-1)
            z = np.where((s > 0.5)[:, None], (B - wb[0]) @ GU[1], (B - wb[0]) @ GU[0])
            put('z', z)
            if sp == 'GAIN':
                q = c.roll(B, la, hdl, rp, rt)
                put('S', S[:, ts].reshape(-1))
                for w in WINDOWS:
                    qw = c.roll(wb[w], la, hdl, rp, rt)
                    put(f'a{w}', (q - qw) @ mo[f'U{w}']); put(f'base{w}', qw @ mo[f'U{w}'])
                    if w == 0:
                        put('c', (B - wb[0]) @ mo['Vb']); put('ab', (q - qw) @ mo['db'].T); put('baseb', qw @ mo['db'].T)
                y = np.concatenate([xo[rp, rt + j] / c.gains for j in range(1, K_H + 1)], 1)
                e = ((q - y) ** 2).reshape(len(q), K_H, c.D)
                put('err_io', np.stack([e[..., ~c.cue].sum((1, 2)), e[..., c.cue].sum((1, 2))], 1))
        for k, v in acc.items():
            arr[f'{sp}_{k}'] = np.concatenate(v)
    g = arr['GAIN_a0']
    _save(fz, fj, arr, _meta(a, t0, tag=a.tag, n_gain=len(g), n_dec=len(arr['DEC_z']),
                             z_vs_a_corr=[float(np.corrcoef(g[:, i], arr['GAIN_z'][:, i])[0, 1]) for i in range(g.shape[1])],
                             z_on_a_slope=[float((arr['GAIN_z'][:, i] * g[:, i]).sum() / (arr['GAIN_z'][:, i] ** 2).sum()) for i in range(g.shape[1])]))
    print('targets', a.tag, len(g), round(time.time() - t0), flush=True)


# ================================================================ stage ext: window-3 belief modes, ages of U1 and U3, window-3 decode targets
def stage_ext(a):
    out = Path(a.out)
    fz, fj = out / f'ext_{a.tag}.npz', out / f'ext_{a.tag}.json'
    if fz.exists() or fj.exists():
        raise FileExistsError(fz)
    t0 = time.time()
    c = Ctx(a.tag)
    mo = dict(np.load(out / f'modes_{a.tag}.npz'))
    lo0, n = SPLITS['MODE']
    rt = np.tile(np.arange(T_READ), a.chunk); rp = np.repeat(np.arange(a.chunk), T_READ)
    Cb, X, nb = np.zeros((c.N, c.N)), np.zeros((c.N, K_H * c.D)), 0
    for lo in range(lo0, lo0 + n, a.chunk):
        S, obs, xo, xa, Lt, la, hdl = c.chunk(lo, a.chunk)
        B = c.filt(Lt, la)[:, :T_READ].reshape(-1, c.N)
        for k, Bk in c.windows(Lt, la, 3):
            pass
        B3 = Bk[:, :T_READ].reshape(-1, c.N)
        r = c.roll(B, la, hdl, rp, rt) - c.roll(B3, la, hdl, rp, rt)
        db = B - B3
        Cb += db.T @ db; X += db.T @ r; nb += len(db)
    ev, V = np.linalg.eigh(Cb / nb)
    o = np.argsort(ev)[::-1][:M_KEEP]
    arr = dict(Vb3=V[:, o], sb2_3=ev[o], db3=(V[:, o].T @ (X / nb)) / ev[o][:, None])
    E = {k: 0.0 for k in ('1', '3', 'b3')}
    F = {k: np.zeros((len(AGES), v)) for k, v in (('1', mo['U1'].shape[1]), ('3', mo['U3'].shape[1]), ('b3', len(o)))}
    for lo in range(lo0, lo0 + AGE_PATHS, a.chunk):
        S, obs, xo, xa, Lt, la, hdl = c.chunk(lo, a.chunk)
        B = c.filt(Lt, la)[:, :T_READ].reshape(-1, c.N)
        q = c.roll(B, la, hdl, rp, rt)
        ref = {}
        for k, Bk in c.windows(Lt, la, max(AGES)):
            if k not in AGES and k != 1:
                continue
            Bk = Bk[:, :T_READ].reshape(-1, c.N)
            qk = c.roll(Bk, la, hdl, rp, rt)
            for w in ('1', '3'):
                U = mo[f'U{w}']
                if k == int(w):
                    ref[w] = qk @ U
                    E[w] = E[w] + ((q @ U - ref[w]) ** 2).sum(0)
                elif k > int(w):
                    F[w][AGES.index(k)] += ((qk @ U - ref[w]) ** 2).sum(0)
            if k == 3:
                ref['b3'] = Bk
                E['b3'] = E['b3'] + (((B - Bk) @ arr['Vb3']) ** 2).sum(0)
            elif k > 3:
                F['b3'][AGES.index(k)] += (((Bk - ref['b3']) @ arr['Vb3']) ** 2).sum(0)
    for w in F:
        f_ = F[w] / np.maximum(E[w], 1e-300)
        arr[f'age_f_{w}'] = f_
        arr[f'age50_{w}'] = np.array([age50(AGES, f_[:, i]) for i in range(f_.shape[1])])
    G = linear_map(c.PT, c.TT, c.probs, np.asarray(c.w.action_channels['speed'].C, float), c.O)
    GU = [g @ mo['U3'] for g in G]
    ts = np.arange(0, T_READ, STRIDE)
    rt = np.tile(ts, a.chunk); rp = np.repeat(np.arange(a.chunk), len(ts))
    acc = {}
    for sp in ('GAIN', 'DEC'):
        lo0, n = SPLITS[sp]
        for lo in range(lo0, lo0 + n, a.chunk):
            S, obs, xo, xa, Lt, la, hdl = c.chunk(lo, a.chunk)
            B = c.filt(Lt, la)[:, ts].reshape(-1, c.N)
            for k, Bk in c.windows(Lt, la, 3):
                pass
            B3 = Bk[:, ts].reshape(-1, c.N)
            s = np.asarray(xa[:, ts, 0]).reshape(-1)
            acc.setdefault(f'{sp}_z3', []).append(np.where((s > 0.5)[:, None], (B - B3) @ GU[1], (B - B3) @ GU[0]).astype(np.float32))
            if sp == 'GAIN':
                q, q3 = c.roll(B, la, hdl, rp, rt), c.roll(B3, la, hdl, rp, rt)
                for k_, v in (('GAIN_c3', (B - B3) @ arr['Vb3']), ('GAIN_ab3', (q - q3) @ arr['db3'].T), ('GAIN_baseb3', q3 @ arr['db3'].T)):
                    acc.setdefault(k_, []).append(v.astype(np.float32))
    arr |= {k: np.concatenate(v) for k, v in acc.items()}
    tot = np.load(out / f'modes_{a.tag}.npz')['diag3'].sum()
    lam = arr['sb2_3'] * (arr['db3'] ** 2).sum(1)
    _save(fz, fj, arr, _meta(a, t0, tag=a.tag, belief_total=float(ev.sum()), belief_modes_share=float(ev[o].sum() / ev.sum()),
                             value_share_of_r3=float(lam.sum() / tot)))
    print('ext', a.tag, round(time.time() - t0), flush=True)


# ================================================================ stage net
def decode(hf, zf, ht, zt, seed, epochs=12):
    """R2 per mode (ridge, MLP): fit on (hf, zf), test on (ht, zt). Features standardised on the fit set; ridge penalty from a 4-value
    grid on a held-out fifth of the fit set."""
    import torch
    mu, sd = hf.mean(0), hf.std(0) + 1e-6
    A, Bt = (hf - mu) / sd, (ht - mu) / sd
    zm, zs = zf.mean(0), zf.std(0) + 1e-12
    Y, Yt = (zf - zm) / zs, (zt - zm) / zs
    n = len(A); cut = int(0.8 * n)
    def r2(P, Y_):
        return 1 - ((P - Y_) ** 2).sum(0) / ((Y_ - Y_.mean(0)) ** 2).sum(0)
    XtX, XtY = A[:cut].T @ A[:cut], A[:cut].T @ Y[:cut]
    best = max((1e0, 1e1, 1e2, 1e3), key=lambda l: r2(A[cut:] @ np.linalg.solve(XtX + l * np.eye(A.shape[1]), XtY), Y[cut:]).mean())
    Wd = np.linalg.solve(A.T @ A + best * np.eye(A.shape[1]), A.T @ Y)
    ridge = r2(Bt @ Wd, Yt)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 384), torch.nn.ReLU(), torch.nn.Linear(384, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    At, Ytr = torch.from_numpy(A.astype(np.float32)), torch.from_numpy(Y.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    best_v, best_P = -np.inf, None
    for ep in range(epochs):
        pm = torch.randperm(cut, generator=g)
        for i in range(0, cut, 256):
            ix = pm[i:i + 256]
            loss = ((net(At[ix]) - Ytr[ix]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = float(r2(net(At[cut:]).numpy(), Y[cut:]).mean())
            if v > best_v:
                best_v, best_P = v, net(torch.from_numpy(Bt.astype(np.float32))).numpy()
    return ridge, r2(best_P, Yt)


def load_core(a, c):
    if a.checkpoint.startswith('planted_T'):
        from project7_retention.analysis.weights import m6_ideal, planted_hold as ph
        T = float(a.checkpoint.split('_T')[1])
        cls = m6_ideal.NoisyOracleCore if a.tag.startswith('matched_') else ph.OracleCore
        return cls(c.w, c.lay, c.latent, ph.eps_of_half_life(T)), 9000, 0.0
    from project7_retention.analysis.interp import interp
    return interp.load_core(a.tag, a.checkpoint)


def stage_net(a):
    import torch
    from project7_retention.analysis import causal_geometry as cg
    torch.set_num_threads(4)
    out = Path(a.out)
    fz, fj = out / a.nets / f'{a.name}.npz', out / a.nets / f'{a.name}.json'
    if fz.exists() or fj.exists():
        raise FileExistsError(fz)
    fz.parent.mkdir(exist_ok=True)
    t0 = time.time()
    c = Ctx(a.tag)
    mo, tg = dict(np.load(out / f'modes_{a.tag}.npz')), dict(np.load(out / f'targets_{a.tag}.npz'))
    ex = dict(np.load(out / f'ext_{a.tag}.npz'))
    core, seed, init_sigma = load_core(a, c)
    planted = a.checkpoint.startswith('planted_T')
    H = core.rnn.cell.hidden_size
    step, readout = cg.prnn_functions(core)
    gen = torch.Generator().manual_seed(int(seed) + 7)
    ts = np.arange(0, T_READ, STRIDE)
    nt = len(ts)
    P = K_H * c.D
    ginv = np.tile(1.0 / c.gains, K_H)
    modes = {'0': (mo['U0'], tg['GAIN_a0'], tg['GAIN_base0']), '1': (mo['U1'], tg['GAIN_a1'], tg['GAIN_base1']),
             '3': (mo['U3'], tg['GAIN_a3'], tg['GAIN_base3'])}
    n_g = SPLITS['GAIN'][1]
    S_ = {f'{k}{w}': np.zeros((n_g, modes[w][0].shape[1])) for k in ('num', 'den', 'sq') for w in modes}
    bel = {'b': (tg['GAIN_c'], mo['db'], tg['GAIN_baseb'], tg['GAIN_ab']), 'b3': (ex['GAIN_c3'], ex['db3'], ex['GAIN_baseb3'], ex['GAIN_ab3'])}
    S_ |= {f'{k}{w}': np.zeros((n_g, len(v[1]))) for k in ('num', 'den') for w, v in bel.items()}
    S_ |= {f'{k}{w}': np.zeros((n_g, modes[w][0].shape[1])) for k in ('vx', 'vy', 'vxx', 'vxy') for w in ('0', '3')}   # visible part: base = q^(w).U
    err = np.zeros((n_g, 2))
    hs = {}
    rollout_check = None
    for sp in ('DEC', 'GAIN'):
        lo0, n = SPLITS[sp]
        hl = []
        for lo in range(lo0, lo0 + n, a.chunk):
            st, obs, xo, xa = c.lt.inputs(c.w, c.lay, lo, a.chunk)
            h0 = torch.rand(a.chunk, H, generator=gen) * init_sigma
            with torch.no_grad():
                Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
            if not planted:
                hl.append(Hc[:, ts].reshape(-1, H).float().numpy())
            if sp == 'DEC':
                continue
            for i in range(a.chunk):
                seq = torch.from_numpy(np.stack([xa[i, t:t + K_H + 1] for t in ts]))
                with torch.no_grad():
                    p_t = cg.rollout(step, readout, Hc[i, ts], seq, c.lay.obs_dim)
                    if rollout_check is None:
                        ref = core._rollout_from_anchors(Hc[i:i + 1], torch.from_numpy(xa[i:i + 1]), torch.from_numpy(ts))[:, 1:][0]
                        rollout_check = float((p_t - ref.permute(1, 0, 2)).abs().max())
                        if rollout_check > 1e-5:
                            raise SystemExit(f'rollout differs: {rollout_check}')
                p = p_t.double().numpy().reshape(nt, P) * ginv
                j = lo - lo0 + i
                sl = slice(j * nt, (j + 1) * nt)
                for k, (U, A_, base) in modes.items():
                    r = p @ U - base[sl]
                    S_['num' + k][j], S_['den' + k][j], S_['sq' + k][j] = (r * A_[sl]).sum(0), (A_[sl].astype(float) ** 2).sum(0), (r ** 2).sum(0)
                    if k in ('0', '3'):
                        bs, pu = base[sl].astype(float), p @ U
                        S_['vx' + k][j], S_['vy' + k][j], S_['vxx' + k][j], S_['vxy' + k][j] = bs.sum(0), pu.sum(0), (bs ** 2).sum(0), (bs * pu).sum(0)
                for k, (cf, d_, base, ab) in bel.items():
                    cc = cf[sl].astype(float)
                    S_['num' + k][j], S_['den' + k][j] = (cc * (p @ d_.T - base[sl])).sum(0), (cc * ab[sl]).sum(0)
                y = np.concatenate([xo[i, ts + h] / c.gains for h in range(1, K_H + 1)], 1)
                e = ((p - y) ** 2).reshape(nt, K_H, c.D)
                err[j] = e[..., ~c.cue].sum(), e[..., c.cue].sum()
            del Hc
        if not planted:
            hs[sp] = np.concatenate(hl)
    arr = dict(S_, err=err)
    if not planted:
        n0 = tg['DEC_z'].shape[1]
        ri, ml = decode(hs['DEC'], np.concatenate([tg['DEC_z'], ex['DEC_z3']], 1), hs['GAIN'], np.concatenate([tg['GAIN_z'], ex['GAIN_z3']], 1), int(seed))
        arr |= dict(r2_ridge0=ri[:n0], r2_mlp0=ml[:n0], r2_ridge3=ri[n0:], r2_mlp3=ml[n0:])
    import hashlib
    sha = None if planted else hashlib.sha256(open(a.checkpoint, 'rb').read()).hexdigest()
    _save(fz, fj, arr, _meta(a, t0, tag=a.tag, name=a.name, seed=int(seed), checkpoint=a.checkpoint, checkpoint_sha256=sha, arm_e=a.arm_e,
                             rollout_check=rollout_check))
    g = gain(S_['num0'], S_['den0'])
    print(a.name, 'gain0', np.round(g[:12], 3), 'rss', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), 's', round(time.time() - t0), flush=True)


# ================================================================ stage weights
def stage_weights(a):
    """Column weights of each arm in the unscaled basis: orig 1; L the training code's loss_norm_weights; E gain^2."""
    from project7_retention.analysis.weights import effective_value as ev
    out = Path(a.out)
    f = out / 'weights.json'
    doc = {}
    R = Path('~/symm/results/project7').expanduser()
    for tag, d in ev.L_DIRS.items():
        cfg = json.loads((R / d / 'seed_20' / 'config.json').read_text())
        tw, w, latent, lay, exp = world_of(tag)
        if lay.describe() != cfg['layout']:
            raise SystemExit('layout differs')
        doc[f'L:{tag}'] = ev.v3y_weights(tw, lay, int(cfg['path_len'])).tolist()
    e = json.loads((R / 'gpu_mirror_61781421/runs/Y3_loss_arms_E/Y3/7ebe1f8cd18019c2/seed_20/config.json').read_text())
    doc['E:y3_wall_n1_r1'] = np.concatenate([np.full(x['width'], float(x.get('gain', 1.0)) ** 2) for x in e['layout']['obs']]).tolist()
    with open(f, 'x') as fh:
        json.dump(doc, fh)
    print({k: np.unique(np.round(v, 4)).tolist() for k, v in doc.items()})


# ================================================================ scoring pieces
def basis(out, tag, w, weights=None):
    """Modes of one world: dict(s2, lam(arm) function inputs, share, age, ok). w in '0', '1', '3' (output modes of residual w) or 'b'."""
    mo = dict(np.load(Path(out) / f'modes_{tag}.npz'))
    D = len(mo['cue'])
    ex = dict(np.load(Path(out) / f'ext_{tag}.npz')) if w in ('1', '3', 'b3') else {}
    if w in ('b', 'b3'):
        db_, s2_, age_ = (mo['db'], mo['sb2'], mo['age50_b']) if w == 'b' else (ex['db3'], ex['sb2_3'], ex['age50_b3'])
        d = db_.reshape(len(db_), K_H, D)
        e = (d ** 2).sum(1)                                        # (Mb, D) output energy per column
        s2, tot = s2_, e.sum(1)
        lam = lambda cw: s2 * (e * cw).sum(1) / (K_H * D)          # noqa: E731
        share = e[:, mo['cue']].sum(1) / np.maximum(tot, 1e-300)
        lam1 = lam(np.ones(D))
        return dict(s2=s2, lam=lam, share=share, age=age_, ok=lam1 >= LAM_MIN_B * lam1.max(), D=D, cue=mo['cue'])
    U, s2 = mo[f'U{w}'], mo[f's2_{w}']
    lam = lambda cw: mode_value(s2, U, cw)                          # noqa: E731
    age = mo['age50'] if w == '0' else ex[f'age50_{w}']
    return dict(s2=s2, lam=lam, share=cue_share(U, D, mo['cue']), age=age, ok=s2 >= S2_MIN * s2.sum(), D=D, cue=mo['cue'], U=U)


S2_MIN, LAM_MIN_B = 1e-4, 1e-3


def arm_weights(out, arm, tag, D):
    if arm in ('L', 'E'):
        return np.asarray(json.loads((Path(out) / 'weights.json').read_text())[f'{arm}:{tag}'], float)
    return np.ones(D)


def stage_realplanted(a):
    """Planted filters on the worlds' own modes (targets file; no network): top-m by each arm's value, top-m by variance, random m, every
    mode plus isotropic noise, shrinkage by variance (gain s2 / (s2 + n2), the optimum under fixed noise), fixed capacity across arms
    and no limit across arms."""
    out = Path(a.out)
    f = out / f'realplanted_{a.tag}.json'
    if f.exists():
        raise FileExistsError(f)
    b = basis(out, a.tag, '0')
    A = np.load(out / f'targets_{a.tag}.npz')['GAIN_a0'].astype(float)
    M, ok, s2, age = len(b['s2']), b['ok'], b['s2'], b['age']
    res = dict(n_modes_ok=int(ok.sum()), n_anchors=len(A))
    rng = np.random.default_rng(39)
    den = (A ** 2).sum(0)
    def top(x, m):
        k = np.zeros(M); k[np.argsort(np.where(ok, x, -1))[::-1][:m]] = 1
        return k
    from functools import partial
    def rep(fn, n=200):
        v = np.array([fn() for _ in range(n)], float)
        return [float(np.nanmean(v)), float(np.nanstd(v))]
    nz = lambda: 0.01 * rng.standard_normal(M)                       # noise of a gain estimate (2 half-splits differ by about 0.01)  # noqa: E731
    for arm in ('L', 'E') if 'wall' in a.tag else ('L',):
        lam = b['lam'](arm_weights(out, arm, a.tag, b['D'])); lam0 = s2 / (5 * b['D'])
        one = partial(a1_stat, lam=lam, s2=s2, age=age, ok=ok)
        r = {}
        for m in (5, 15, 30):
            r[f'a1_top{m}_by_value'] = rep(lambda: one(top(lam, m) + nz()))
            r[f'a1_top{m}_by_variance'] = rep(lambda: one(top(s2, m) + nz()))
            r[f'a1_random{m}'] = rep(lambda: one(rng.permutation(top(lam, m))))
            L_, O_ = top(lam, m), top(lam0, m)
            r[f'cap{m}'] = dict(swaps=int(((L_ > 0) & (O_ == 0)).sum()),
                                a2=rep(lambda: a2_stat(L_ + nz(), O_ + nz(), lam * 5 * b['D'], s2, age, ok)),
                                a2_contrast=rep(lambda: a2_contrast(L_ + nz(), O_ + nz(), b['share'], ok)),
                                a3=rep(lambda: a3_stat(L_ + nz(), O_ + nz(), b['share'], s2, ok)['mean']))
        n2 = np.median(lam0[ok])
        shv, shL, sh0 = s2 / (s2 + np.median(s2[ok])), lam / (lam + n2), lam0 / (lam0 + n2)
        pairs = dict(no_limit_value_shrinkage=(shL, sh0), same_filter=(sh0, sh0),
                     shared_budget_shrinkage=(lam / (lam + n2 * lam[ok].sum() / lam0[ok].sum()), sh0),
                     random_change=None)
        r['a1_variance_shrinkage'], r['a1_value_shrinkage'] = rep(lambda: one(shv + nz())), rep(lambda: one(shL + nz()))
        for s_ in (0.02, 0.1):
            r[f'a1_all_kept_noise{s_}'] = rep(lambda: one(1 + s_ * (rng.standard_normal(A.shape[1]) / np.sqrt(den))), 200)
        r['a1_memoryless'] = rep(lambda: one(rng.standard_normal(M) / np.sqrt(den)))
        for k, pr in pairs.items():
            def two():
                if pr is None:                                     # arm change unrelated to the weights: gain changes in random modes
                    return sh0 + 0.3 * rng.permutation(top(lam, 12)) + nz(), sh0 + nz()
                return pr[0] + nz(), pr[1] + nz()
            r[k] = dict(a2=rep(lambda: a2_stat(*two(), lam * 5 * b['D'], s2, age, ok)), a2_contrast=rep(lambda: a2_contrast(*two(), b['share'], ok)),
                        a3=rep(lambda: a3_stat(*two(), b['share'], s2, ok)['mean']))
        res[arm] = r
    with open(f, 'x') as fh:
        json.dump(res, fh, indent=1)
    print(a.tag, json.dumps(res, indent=0))


# ================================================================ stage score
def _resid_ranks(x, Z):
    n = len(x)
    A = np.column_stack([np.ones(n)] + [_rank(z) for z in Z])
    Q = np.linalg.qr(A)[0]
    r = _rank(x)
    return r - Q @ (Q.T @ r), Q


def mode_null(G, x, Z, n_perm=5000, seed=39):
    """Seed-mean partial Spearman of each row of G (seeds, modes) with x given Z, its per-seed values, and the Freedman-Lane null: the
    rank residuals of every seed are permuted over modes by one common permutation (the modes are shared by the seeds), re-residualised
    and correlated again. One-sided p = (1 + #null >= obs) / (1 + n_perm)."""
    ex, Q = _resid_ranks(x, Z)
    r0 = _rank(x)
    if (ex ** 2).sum() < 1e-9 * ((r0 - r0.mean()) ** 2).sum():
        return dict(per_seed=[np.nan] * len(G), mean=np.nan, p=np.nan, null_sd=np.nan)
    E = np.stack([_resid_ranks(g, Z)[0] for g in G])
    cor = lambda e: (e @ ex) / np.sqrt((e ** 2).sum(-1) * (ex @ ex))          # noqa: E731
    obs = cor(E)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        e = E[:, rng.permutation(E.shape[1])]
        e = e - (e @ Q) @ Q.T
        null[i] = cor(e).mean()
    return dict(per_seed=obs.tolist(), mean=float(obs.mean()), p=float((1 + (null >= obs.mean()).sum()) / (1 + n_perm)),
                null_sd=float(null.std()))


def verdict(iv, p, alpha=0.05):
    """held: seed interval above 0 and mode-null p < alpha; failed: interval not above 0; else not beyond the mode null."""
    if not np.isfinite(iv['mean']):
        return 'untestable'
    if iv['lo'] > 0 and p < alpha:
        return 'held'
    return 'seed interval above 0, inside the mode null' if iv['lo'] > 0 else 'failed'


def a2_power(dg, dl, kslope, n_sim=300, seed=40):
    """Power of the non-cue A2 test: the observed seed-by-mode gain changes with their mode order permuted (common permutation, so the
    noise and its sharing over seeds are kept) plus kslope * dl, tested as in the score (mode null p < 0.05 and seed interval above 0)."""
    rng = np.random.default_rng(seed)
    hit = 0
    for i in range(n_sim):
        G = dg[:, rng.permutation(dg.shape[1])] + kslope * dl
        r = mode_null(G, dl, (), n_perm=300, seed=int(rng.integers(1 << 30)))
        hit += verdict(t_interval(r['per_seed']), r['p']) == 'held'
    return hit / n_sim


def load_nets(out, nets, pattern, seeds, window_keys, tag):
    """{seed: npz dict}; a missing network is listed, never skipped silently."""
    got, missing = {}, []
    for s in seeds:
        f = Path(out) / nets / pattern.format(s=s)
        if f.exists():
            got[s] = dict(np.load(f))
        else:
            missing.append(f.name)
    return got, missing


def stage_score(a):
    out = Path(a.out)
    fo = out / f'score_{a.name}.json'
    if fo.exists():
        raise FileExistsError(fo)
    fz = json.loads((out / 'frozen.json').read_text()) if a.frozen else None
    if fz:
        import hashlib
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if fz['script_sha256'] != sha:
            raise SystemExit('belief_modes.py differs from the frozen hash')
    seeds = [int(x) for x in a.seeds.split(',')]
    worlds = dict(y3_wall_n1_r1=('orig', 'L', 'E'), y3_odour_n1_r1=('orig', 'L'))
    for t in (a.ref_worlds.split(',') if a.ref_worlds else []):
        worlds[t] = ('orig',)
    res = dict(seeds=seeds, missing=[], worlds={})
    for tag, arms in worlds.items():
        sd = [int(x) for x in a.a3_seeds.split(',')] if tag.startswith('cue_delay') and a.a3_seeds else seeds
        Z = {}
        for arm in arms:
            for st in (80000, 0):
                g, miss = load_nets(out, a.nets, f'{arm}_{tag}_s{{s}}_c{st}.npz', sd, None, tag)
                Z[arm, st] = g
                res['missing'] += miss
        W = {}
        for v in ('3', '1', '0'):
            b = basis(out, tag, v)
            ok = b['ok']
            rel = {k: (np.stack([gain(z['num' + v], z['den' + v]) for z in d.values()]) if d else None) for k, d in Z.items()}
            r = dict(n_modes=int(ok.sum()), n_cue=int((ok & (b['share'] >= .2)).sum()), n_noncue=int((ok & (b['share'] < .05)).sum()),
                     n_mixed_noncue=int((ok & (b['share'] < .2)).sum()))
            g0 = rel['orig', 80000]
            ga = {}
            for arm in arms:
                for st in (80000, 0):
                    if rel[arm, st] is None:
                        continue
                    G = rel[arm, st]
                    vz = mode_null(G[:, ok], b['s2'][ok], (b['age'][ok],))
                    ga[f'{arm}_c{st}'] = dict(n=len(G), seed_mean_gain_varw=float(((G * b['s2'])[:, ok].sum(1) / b['s2'][ok].sum()).mean()),
                                              a1_variance_order=vz | dict(interval=t_interval(vz['per_seed'])))
            r['orderings'] = ga
            for arm in arms[1:]:
                lam = b['lam'](arm_weights(out, arm, tag, b['D']))
                lam0 = b['lam'](np.ones(b['D']))
                dl = np.log(lam / lam0)
                q = {}
                for st in (80000, 0):
                    G, O = rel[arm, st], rel['orig', st]
                    if G is None or O is None:
                        continue
                    n1, n2 = mode_null(G[:, ok], lam[ok], (b['s2'][ok], b['age'][ok])), mode_null(O[:, ok], lam[ok], (b['s2'][ok], b['age'][ok]))
                    common = [s for s in sd if s in Z[arm, st] and s in Z['orig', st]]
                    ia = [list(Z[arm, st]).index(s) for s in common]; io = [list(Z['orig', st]).index(s) for s in common]
                    dg = G[ia] - O[io]
                    d1 = np.array(n1['per_seed'])[ia] - np.array(n2['per_seed'])[io]
                    nc = ok & (b['share'] < .2)
                    a2n = mode_null(dg[:, nc], dl[nc], ())
                    a2f = mode_null(dg[:, ok], dl[ok], ())
                    a2p = mode_null(dg[:, ok], dl[ok], (b['s2'][ok], b['age'][ok]))
                    ncs = ok & (b['share'] < .05)
                    cu = ok & (b['share'] >= .2)
                    k = float(dg[:, cu].mean() / dl[cu].mean()) if cu.any() else np.nan
                    a3 = dg[:, ncs].mean(1)
                    a3w = (dg * b['s2'])[:, ncs].sum(1) / b['s2'][ncs].sum()
                    from scipy import stats
                    mm = dg[:, ncs].mean(0)
                    vis = {}
                    if v in ('0', '3'):
                        n_ = len(Z['orig', st][sd[0]]['vx' + v]) * len(range(0, T_READ, STRIDE)) if common else 0
                        vg = lambda z: visible_gain(z['vx' + v], z['vy' + v], z['vxx' + v], z['vxy' + v], n_)     # noqa: E731
                        dv = np.stack([vg(Z[arm, st][s]) - vg(Z['orig', st][s]) for s in common])
                        vis = dict(visible_gain_change_noncue=t_interval(dv[:, ncs].mean(1)), memory_minus_visible_change=t_interval(a3 - dv[:, ncs].mean(1)),
                                   visible_gain_orig_noncue=float(np.mean([vg(Z['orig', st][s])[ncs].mean() for s in common])))
                    err = np.stack([(Z[arm, st][s]['err'] - Z['orig', st][s]['err']).sum(0) / Z['orig', st][s]['err'].sum(0) for s in common])
                    q[f'c{st}'] = dict(
                        seeds=common,
                        a1=dict(arm=n1 | dict(interval=t_interval(n1['per_seed']), verdict=verdict(t_interval(n1['per_seed']), n1['p'])),
                                placebo_orig_same_weights=n2 | dict(interval=t_interval(n2['per_seed'])), difference=t_interval(d1)),
                        a2_noncue=a2n | dict(n_modes=int(nc.sum()), interval=t_interval(a2n['per_seed']), verdict=verdict(t_interval(a2n['per_seed']), a2n['p']),
                                             dlog_range=[float(dl[nc].min()), float(dl[nc].max())],
                                             dlog_sd=float(dl[nc].std()), k_from_cue=k),
                        a2_all_plain=a2f | dict(interval=t_interval(a2f['per_seed']), verdict=verdict(t_interval(a2f['per_seed']), a2f['p'])),
                        a2_all_partial=a2p | dict(interval=t_interval(a2p['per_seed']), verdict=verdict(t_interval(a2p['per_seed']), a2p['p'])),
                        a2_contrast_restates_arm_rho=t_interval([a2_contrast(x, np.zeros_like(x), b['share'], ok) for x in dg]),
                        cue_change=t_interval(dg[:, cu].mean(1)) if cu.any() else None,
                        a3=dict(per_seed=dict(zip(common, a3.tolist())), seed=t_interval(a3), var_weighted=t_interval(a3w),
                                modes=dict(n=int(ncs.sum()), mean=float(mm.mean()), se=float(mm.std(ddof=1) / len(mm) ** .5),
                                           frac_down=float((mm < 0).mean()), sign_p=float(stats.binomtest(int((mm < 0).sum()), len(mm), .5).pvalue))),
                        vision_cue_err_relative_change=err.mean(0).tolist(), **vis)
                    if st == 80000 and a.power:
                        q[f'c{st}']['a2_noncue']['power'] = a2_power(dg[:, nc], dl[nc], k)
                r[arm] = q
            # A4 and decoding
            if v in ('0', '3'):
                d4 = {}
                for (arm, st), d in Z.items():
                    if not d:
                        continue
                    lam = b['lam'](arm_weights(out, arm, tag, b['D']))
                    G = rel[arm, st]
                    R = np.stack([z['r2_mlp' + v] for z in d.values()])
                    Rr = np.stack([z['r2_ridge' + v] for z in d.values()])
                    per = [a4_stat(G[i], R[i], lam, ok, a.tau_d, a.tau_g) for i in range(len(G))]
                    diffs = [p['diff'] for p in per]
                    rng = np.random.default_rng(41)
                    nl = []
                    for _ in range(1000):
                        pm = np.arange(len(ok)); idx = np.flatnonzero(ok); pm[idx] = rng.permutation(idx)
                        nl.append(np.nanmean([a4_stat(G[i][pm], R[i][pm], lam, ok, a.tau_d, a.tau_g)['diff'] for i in range(len(G))]))
                    nl = np.array(nl)
                    obs = np.nanmean(diffs)
                    d4[f'{arm}_c{st}'] = dict(n_decodable=[p['n'] for p in per], diff=t_interval(diffs), verdict=verdict(t_interval(diffs), float((1 + (nl >= obs).sum()) / 1001) if np.isfinite(obs) else np.nan),
                                              low=float(np.nanmean([p['low'] for p in per])), high=float(np.nanmean([p['high'] for p in per])),
                                              mode_null_p=float((1 + (nl >= obs).sum()) / 1001) if np.isfinite(obs) else np.nan, r2_mlp_median=float(np.median(R[:, ok])),
                                              r2_ridge_median=float(np.median(Rr[:, ok])))
                r['a4'] = d4
            W[v] = r
        # belief-mode basis (A1 in unweighted arms)
        for v in ('b3', 'b'):
            b = basis(out, tag, v)
            ok = b['ok']
            lam = b['lam'](np.ones(b['D']))
            r = dict(n_modes=int(ok.sum()), rank_corr_lambda_variance=partial_spearman(lam[ok], b['s2'][ok]))
            for (arm, st), d in Z.items():
                if d:
                    G = np.stack([gain(z['num' + v], z['den' + v]) for z in d.values()])[:, ok]
                    lam_a = b['lam'](arm_weights(out, arm, tag, b['D']))
                    m = mode_null(G, lam_a[ok], (b['s2'][ok], b['age'][ok]))
                    r[f'{arm}_c{st}'] = m | dict(interval=t_interval(m['per_seed']), verdict=verdict(t_interval(m['per_seed']), m['p']),
                                                 gain_median=float(np.median(G)))
            W[v] = r
        res['worlds'][tag] = W
    from project7_retention.analysis.weights import jacobian_retention as jr
    res['script_sha256'] = jr._sha(__file__)
    with open(fo, 'x') as fh:
        json.dump(jr._jsonable(res), fh, indent=1)
    print('scored', fo, 'missing', res['missing'], flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('modes', 'targets', 'net', 'weights', 'realplanted', 'ext', 'score'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    ap.add_argument('--name')
    ap.add_argument('--nets', default='nets2')
    ap.add_argument('--seeds', default='20,21,22')
    ap.add_argument('--a3-seeds', default='')
    ap.add_argument('--ref-worlds', default='')
    ap.add_argument('--frozen', action='store_true')
    ap.add_argument('--power', action='store_true')
    ap.add_argument('--tau-d', type=float, default=0.5)
    ap.add_argument('--tau-g', type=float, default=0.5)
    ap.add_argument('--arm-e', action='store_true')
    ap.add_argument('--chunk', type=int, default=20)
    ap.add_argument('--n-paths', type=int, default=0)
    a = ap.parse_args(argv)
    if a.stage == 'net':
        from project7_retention.analysis.weights import arm_latch as al
        al.patch(a.arm_e)
    dict(modes=stage_modes, targets=stage_targets, net=stage_net, weights=stage_weights, realplanted=stage_realplanted, ext=stage_ext, score=stage_score)[a.stage](a)


if __name__ == '__main__':
    main()
