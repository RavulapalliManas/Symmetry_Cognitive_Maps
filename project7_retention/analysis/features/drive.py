#!/usr/bin/env python3
"""F2 (EXPERIMENT_LEDGER.md section 40): modality drive per unit, the variance of the hidden state that a channel's reading
explains beyond the world state.

Identification. A reading at step t - l minus its expectation given the state at that step (the exact emission table),
e_{t-l}, is independent of the whole state path and of every other channel, so its regression on the hidden state is a
causal effect and is orthogonal to every function of the state path. A channel whose reading is a function of the state
(noise share 0) has e = 0 and is reported as not identifiable, as are the action channels.

  drive (regression)   y = h_t - E[h | s_t], the state means from the training half of the paths (pose means where a state
        has fewer than MIN_VISITS training visits); X = (e_t, ..., e_{t-LAGS}) of one channel; ridge fit on one half of
        the paths, R2 on the other, both directions averaged. Denominator: the unit's total variance on the test half.
        drive_all: lags 0..10 jointly; drive_mem: lags 1..10 jointly; drive_lag[l]: one lag alone. Null: e permuted
        among the steps with the same state (within-state shuffle over all paths), N_SHUF times, same estimator.
        Reported drive = raw minus the mean of the shuffles (the shuffle mean removes the small cross-validation bias).
        Population value = sum of explained variance over units / sum of total variance; median_units = median over
        active units of the per-unit value; frac_driven = fraction of active units above the pooled 95th percentile of
        the shuffles and above MIN_DRIVE.
  drive (resampling)   the channel's reading is drawn again at every step from its emission distribution, the state path,
        the other channels and the initial state unchanged: exact_all = 0.5 E|h - h'|^2 / Var(h), the total variance
        share of the channel's noise at all lags, nonlinear and state-dependent effects included. exact_lag[l]: the
        redraw at one step in every ANCHOR steps only, read l steps later (the later anchors add variance from more than
        ANCHOR - LAGS steps back). Same denominator.

Partition labels (planted check and report): unique_channel = drive_all (a function of e); unique_state = R2(S, C) - R2(C),
C = the raw readings at lags 0..10 (the state means removed from C for the joint fit). channel: unique_channel above
the shuffle 95th percentile and MIN_DRIVE; state: unique_state above MIN_STATE.

Alternative read-outs not removed by this design: (i) the reading enters h through a path that is not "map" (for example
reconstruction of the current reading at lag 0; the loss contains the prediction of the current observation, horizon 0,
from h_t): drive_mem excludes lag 0; (ii) the total variance of h (the denominator) changes with training.

Peak memory (stated before launch): hidden 320 paths x 195 x 500 x 4 B = 125 MB; two residualised copies 250 MB; state means N x 500 x 8 B (N <= 20,000,
80 MB); ridge normal equations of 11 x w columns (w <= 147: 1617^2 x 8 B = 21 MB) x 4; torch 0.4 GB. Under 1.6 GB."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.features import common as C  # noqa: E402

LAGS = 10
T_MIN = 10
MIN_VISITS = 5
MIN_DRIVE = 0.002
MIN_STATE = 0.02
PCT = 95.0
N_SHUF = 20
N_SHUF_WIDE = 5           # for channels with more than WIDE columns (the 147 view values)
WIDE = 64
RIDGE = 1e-4
ANCHOR = 25
ACTIVE = 1e-8
SETTINGS = {'default': (320, 200), 'S2': (60, 1000), 'M6': (60, 1000)}     # (paths, path length)


# ---------------------------------------------------------------- regression core (also used by the planted checks)
def lagged_matrix(e, n_lags):
    """(n, T - n_lags, (n_lags + 1) w): rows t = n_lags .. T - 1, columns e_t, e_{t-1}, ..., e_{t-n_lags}."""
    n, T, w = e.shape
    return np.concatenate([e[:, n_lags - l:T - l] for l in range(n_lags + 1)], -1)


def state_means(S, H, pose, half, min_visits=MIN_VISITS):
    """(n_pose_states means) per state from the rows of `half`; states with fewer than min_visits use their pose mean.
    S (m,) state ids, H (m, U). Returns (N, U) float32 of the states present, and the mask of states with their own mean."""
    N = pose.shape[0]
    pid = np.unique(pose, axis=0, return_inverse=True)[1].ravel()
    cnt = np.bincount(S[half], minlength=N)
    ix = np.flatnonzero(half)
    G = sp.csr_matrix((np.ones(len(ix), np.float64), (S[ix], np.arange(len(ix)))), shape=(N, len(ix)))
    sums = np.asarray(G @ H[ix])
    P = int(pid.max()) + 1
    psum, pcnt = np.zeros((P, H.shape[1])), np.zeros(P)
    np.add.at(psum, pid, sums)
    np.add.at(pcnt, pid, cnt)
    out = np.where(cnt[:, None] >= min_visits, sums / np.maximum(cnt, 1)[:, None], psum[pid] / np.maximum(pcnt[pid], 1)[:, None])
    ok = pcnt[pid] > 0
    return out, ok, cnt >= min_visits


def _solve(XX, XY, lam):
    A = XX + lam * np.trace(XX) / max(len(XX), 1) * np.eye(len(XX))
    return np.linalg.solve(A, XY)


def explained(Xtr, Ytr, Xte, Yte, cols_list, lam=RIDGE):
    """Per column set: (U,) reduction of the test sum of squares, SSE(0) - SSE(X b), b the ridge fit on the training rows.
    X, Y float32; the normal equations are float64 for X'X and float32 products (cast) for X'Y."""
    XX, XXt = (Xtr.astype(np.float64).T @ Xtr.astype(np.float64)), (Xte.astype(np.float64).T @ Xte.astype(np.float64))
    XY, XYt = (Xtr.T @ Ytr).astype(np.float64), (Xte.T @ Yte).astype(np.float64)
    out = []
    for cols in cols_list:
        if not len(cols):
            out.append(np.zeros(Ytr.shape[1]))
            continue
        b = _solve(XX[np.ix_(cols, cols)], XY[cols], lam)
        out.append(2 * np.einsum('ij,ij->j', b, XYt[cols]) - np.einsum('ij,ij->j', b, XXt[np.ix_(cols, cols)] @ b))
    return out


class Drive:
    """Regression drive of one channel. H (n, T_read, U) float32, st (n, T_read) states, e (n, T_read, w) residual readings."""

    def __init__(self, H, st, pose, n_paths):
        self.n, self.Tr, self.U = H.shape
        self.H, self.st, self.pose = H, st, pose
        self.rows = slice(LAGS, None)
        self.hp = np.repeat(np.arange(self.n) % 2 == 0, self.Tr - LAGS)
        self.S = st[:, LAGS:].ravel()
        self.tot = [None, None]
        self.Y = [None, None]
        self._prep()

    def _prep(self):
        Yall = self.H[:, LAGS:].reshape(-1, self.U)
        self.fallback = []
        for d, half in enumerate((self.hp, ~self.hp)):
            M, ok, own = state_means(self.S, Yall, self.pose, half)
            self.Y[d] = (Yall - M[self.S]).astype(np.float32)
            te = ~half
            mu = Yall[te].mean(0)
            tot = ((Yall[te] - mu) ** 2).sum(0, dtype=np.float64)
            self.tot[d] = np.where(tot > ACTIVE * max(tot.max(), 1e-300), tot, np.inf)      # dead units: share 0
            self.fallback.append(float(np.mean(~own[self.S][te])))
            self.ok_rows = ok[self.S]
            del M
        self.r2_state = [np.where(np.isfinite(self.tot[d]), 1 - (self.Y[d][~h] ** 2).sum(0) / self.tot[d], 0.0) for d, h in enumerate((self.hp, ~self.hp))]

    def regress(self, e, raw=False):
        """(drive_all, drive_mem, drive_lag (LAGS + 1, U), explained as SSE / total, each averaged over the two directions)."""
        w = e.shape[-1]
        X = lagged_matrix(e, LAGS).reshape(-1, w * (LAGS + 1))
        sets = [np.arange(w * (LAGS + 1)), np.arange(w, w * (LAGS + 1))] + [np.arange(l * w, (l + 1) * w) for l in range(LAGS + 1)]
        keep = X.std(0) > 1e-9
        sets = [s[keep[s]] for s in sets]
        acc = np.zeros((len(sets), self.U))
        for d, half in enumerate((self.hp, ~self.hp)):
            tr, te = half, ~half
            ex = explained(X[tr], self.Y[d][tr], X[te], self.Y[d][te], sets)
            acc += np.array(ex) / np.maximum(self.tot[d], 1e-300) / 2
        return acc

    def shuffled(self, e, rng):
        """e permuted among the steps of equal state (over all paths and steps)."""
        s = self.st.ravel()
        idx = np.arange(len(s))
        o = np.lexsort((rng.random(len(s)), s))
        src = np.empty(len(s), int)
        # order groups: positions sorted by state; a random order inside each state
        base = np.argsort(s, kind='stable')
        src[base] = o
        return e.reshape(len(s), -1)[src].reshape(e.shape)

    def unique_state(self, r):
        """unique state share given the readings: R2(S, C) - R2(C), C = raw readings at lags 0..10 with the state means
        (fitted on the training half) removed for the joint fit. r (n, T_read, w) raw readings."""
        w = r.shape[-1]
        X = lagged_matrix(r, LAGS).reshape(-1, w * (LAGS + 1))
        keep = X.std(0) > 1e-9
        X = X[:, keep].astype(np.float32)
        Yall = self.H[:, LAGS:].reshape(-1, self.U)
        out = np.zeros(self.U)
        for d, half in enumerate((self.hp, ~self.hp)):
            tr, te = half, ~half
            mux, muy = X[tr].mean(0), Yall[tr].mean(0)
            rc = explained(X[tr] - mux, Yall[tr] - muy, X[te] - mux, Yall[te] - muy, [np.arange(X.shape[1])])[0] / np.maximum(self.tot[d], 1e-300)
            M, ok, own = state_means(self.S, X, self.pose, half)
            Xr = (X - M[self.S]).astype(np.float32)
            exj = explained(Xr[tr], self.Y[d][tr], Xr[te], self.Y[d][te], [np.arange(X.shape[1])])[0]
            rsc = self.r2_state[d] + exj / np.maximum(self.tot[d], 1e-300)
            out += (rsc - rc) / 2
        return out

    def drive(self, e, raw=None, n_shuf=N_SHUF, seed=0):
        obs = self.regress(e)
        rng = np.random.default_rng(seed)
        null = np.array([self.regress(self.shuffled(e, rng)) for _ in range(n_shuf)])          # (S, sets, U)
        thr_pooled = np.nanpercentile(null[:, 0], PCT)                                          # pooled over units and shuffles
        val = obs - null.mean(0)
        f = [np.where(np.isfinite(x), x, 0.0) for x in self.tot]
        tt = np.mean([x / x.sum() for x in f], 0)                                               # unit weights
        res = dict(unit_all=val[0], unit_mem=val[1], unit_lag=val[2:], raw_all=obs[0], thr=float(thr_pooled), weight=tt, null_mean=null.mean(0)[0])
        if raw is not None:
            res['unique_state'] = self.unique_state(raw)
        return res


def summarise(res, active):
    w = np.where(active, res['weight'], 0.0)
    w = w / w.sum()
    pop = lambda v: float((w * v).sum())  # noqa: E731
    d = res['unit_all']
    driven = active & (res['raw_all'] > res['thr']) & (d > MIN_DRIVE)
    out = dict(drive_all=pop(d), drive_mem=pop(res['unit_mem']), drive_lag=[pop(x) for x in res['unit_lag']],
               median_units=float(np.median(d[active])), frac_driven=float(driven[active].mean()), thr=res['thr'], n_units=int(active.sum()))
    if 'unique_state' in res:
        us = res['unique_state']
        out |= dict(unique_state=pop(us), frac_state=float((us > MIN_STATE)[active].mean()),
                    frac_both=float(((us > MIN_STATE) & driven)[active].mean()), frac_channel_only=float((driven & ~(us > MIN_STATE))[active].mean()))
    return out


# ---------------------------------------------------------------- one network
def inputs_of(cfg, exp, n_paths=None):
    n, T = SETTINGS.get(exp, SETTINGS['default'])
    return C.Inputs(cfg, C.world_of(cfg), n_paths or n, T)


def redrawn(I, lo, b, channel, only_anchor=False):
    """The batch's inputs with the reading of `channel` drawn again (second noise stream), every step or the anchor steps."""
    x, act = I.encode(lo, b)
    x2, _ = I.encode(lo, b, seed=I.bridge.HELDOUT_STREAM + C.RESAMPLE_OFFSET)
    sl = I.slices[channel]
    at = np.ones(I.T + 1, bool)
    if only_anchor:
        at[:] = False
        at[20::ANCHOR] = True
    x[:, at, sl] = x2[:, at, sl]
    return x, act


def hidden(core, I):
    """(n, read, U) hidden states float32 and the observations (n, read, D)."""
    H, X = None, np.empty((I.n, I.read, I.obs_dim), np.float32)
    for lo, b in I.batches():
        x, act = I.encode(lo, b)
        h = C.forward(core, x[:, :I.T], act, b)[:, :I.read].numpy()
        if H is None:
            H = np.empty((I.n, I.read, h.shape[-1]), np.float32)
        H[lo:lo + len(h)], X[lo:lo + len(h)] = h, x[:, :I.read]
    return H, X


def resampling(core, I, H, channel):
    """(exact_all, exact_lag) sums of 0.5 (h' - h)^2 per unit, streamed batch by batch: the total redraw (steps >= T_MIN) and
    the anchor redraw at lags 0..LAGS."""
    U = H.shape[-1]
    tot, n_tot, lag, n_lag = np.zeros(U), 0, np.zeros((LAGS + 1, U)), np.zeros(LAGS + 1)
    at = np.arange(20, I.T + 1, ANCHOR)
    for lo, b in I.batches():
        ref = H[lo:lo + C.BATCH]
        x, act = redrawn(I, lo, b, channel)
        d = C.forward(core, x[:, :I.T], act, b)[:, :I.read].numpy() - ref
        tot += 0.5 * (d[:, T_MIN:] ** 2).sum((0, 1), dtype=np.float64)
        n_tot += d.shape[0] * (d.shape[1] - T_MIN)
        x, act = redrawn(I, lo, b, channel, True)
        d = C.forward(core, x[:, :I.T], act, b)[:, :I.read].numpy() - ref
        for l in range(LAGS + 1):
            t = at + l
            t = t[t < I.read]
            lag[l] += 0.5 * (d[:, t] ** 2).sum((0, 1), dtype=np.float64)
            n_lag[l] += d.shape[0] * len(t)
    return tot / n_tot, lag / n_lag[:, None]


def network(rd, exp, step, n_paths=None, n_shuf=N_SHUF):
    t0 = time.time()
    core, cfg = C.load(rd, step)
    if step == '0':
        C.check_step0(rd)
    I = inputs_of(cfg, exp, n_paths)
    idn = I.identifiability()
    if any(v['identifiable'] and v['width'] > WIDE for v in idn.values()) and I.n > WIDE_PATHS:
        I = inputs_of(cfg, exp, WIDE_PATHS)
        idn = I.identifiability()
    H, X = hidden(core, I)
    st = I.st[:, :I.read]
    n_units = H.shape[-1]
    var = np.zeros(n_units)
    mu = H[:, T_MIN:].mean((0, 1), dtype=np.float64)
    for lo in range(0, I.n, C.BATCH):
        var += ((H[lo:lo + C.BATCH, T_MIN:] - mu) ** 2).sum((0, 1), dtype=np.float64)
    var /= I.n * (I.read - T_MIN)
    active = var > ACTIVE * max(var.max(), 1e-30)
    W = core.rnn.cell.weight_ih.detach().numpy()
    row = dict(dir=str(rd), exp=exp, world=cfg['world'], seed=int(cfg['seed']), step=step, config_hash=cfg.get('config_hash'),
               spec_hash=cfg['spec_hash'], policy=cfg.get('policy', 'random_walk'), state_hash=C.state_hash(core), n_paths=I.n, T=I.T, read=I.read,
               n_steps=int((I.read - LAGS) * I.n), n_units=int(n_units), n_active=int(active.sum()), total_var=float(var.sum()),
               channels=idn, gains=I.gain, predicted=I.predicted, drive={},
               w_in_rms={k: float(np.sqrt((W[:, s] ** 2).mean())) for k, s in I.slices.items()})
    D = Drive(H, st, I.w.pose, I.n)
    row |= dict(fallback_frac=D.fallback, state_r2=float((np.mean(D.r2_state, 0) * var)[active].sum() / var[active].sum()))
    units, sums = {}, {}
    for name, info in idn.items():
        if not info['identifiable'] or name not in I.slices:
            continue
        col = next(c for c in I.lay.obs if c.name == name)
        e = np.concatenate([I.residual(name, X[lo:lo + C.BATCH], st[lo:lo + C.BATCH]) for lo, _ in I.batches()])
        raw = X[..., I.slices[name]]
        if col.kind == 'onehot':
            e, raw = e[..., :-1], raw[..., :-1]
        res = D.drive(e.astype(np.float32), raw if e.shape[-1] <= 6 else None, N_SHUF_WIDE if e.shape[-1] > WIDE else n_shuf, seed=int(cfg['seed']))
        sums[name] = summarise(res, active)
        units[name] = dict(drive_all=res['unit_all'], drive_mem=res['unit_mem'], raw_all=res['raw_all'],
                           unique_state=res.get('unique_state', np.full(n_units, np.nan)))
        del e, raw
    del D, X
    for name, s in sums.items():
        tot, lag = resampling(core, I, H, name)
        s['exact_all'] = float(tot[active].sum() / var[active].sum())
        s['exact_lag'] = [float(x[active].sum() / var[active].sum()) for x in lag]
        units[name]['exact_all'] = tot / np.where(active, var, np.inf)
    row['drive'] = sums
    units = {f'{k}__{j}': v.astype(np.float32) for k, d in units.items() for j, v in d.items()} | dict(var=var.astype(np.float32), active=active)
    row |= dict(seconds=round(time.time() - t0, 1), peak_rss_mb=C.rss_mb())
    return row, units


# ---------------------------------------------------------------- jobs
WIDE_PATHS = 100          # held-out paths when a stochastic channel has more than WIDE columns (memory)


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rows', required=True, help='JSON file: a list of inventory rows')
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', default='0/1', help='i/n: take rows i, i + n, ...')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--n-paths', type=int, default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    i, n = map(int, a.part.split('/'))
    rows = json.loads(Path(a.rows).read_text())[i::n]
    out = Path(a.out)
    for r in rows:
        for step in ('final', '0'):
            f = out / f'{C.name_of(r, step)}.json'
            if f.exists():
                continue
            row, u = network(r['dir'], r['exp'], step, a.n_paths)
            row |= dict(arm=r['arm'])
            C.save_json(f, row)
            np.savez_compressed(out / f'{C.name_of(r, step)}.units.npz', **u)
            print(C.utc(), f.name, row['seconds'], 's', round(row['peak_rss_mb']), 'MB', {k: (round(v['drive_all'], 4), round(v['exact_all'], 4)) for k, v in row['drive'].items()}, flush=True)


if __name__ == '__main__':
    main()
