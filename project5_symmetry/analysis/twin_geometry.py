#!/usr/bin/env python3
"""Twin geometry: how far apart the two room sheets are at matched position and heading, by lag.

Question. In neural state space, how far apart are the states for the two rooms at the same
room-local position x and heading h, as a function of the lag since the last room-informative
input? S below needs no field detection and no decoder. Beside it, on the same states: nonlinear
room decoders (k-NN, a one-hidden-layer MLP), the linear decoder, and the exact ideal observer.

Definitions.
  Twin key. A room-interior state (row, col, h) has the key (local i, local j, relative heading).
      label_rooms gives (i, j), with room B pulled back through the compartment group; the
      relative heading is h in room A and gh(h) in room B (gh: identity for translation, h + 2
      for rotation; an involution). setup_mode checks on every room state that the state and its
      twin stage2_retention.pair(...) share a key and lie in opposite rooms.
  Lag. stage2_retention's definition, reused: a step is informative if the twin cell is not
      passable, the rendered views differ, or the heading one-hot differs (render_table, checked
      here against the ceiling_exact world table); lag = steps since the last informative step,
      -1 if none yet on the path (lags).
  Eligible set (the sheet set). stage2's: room-interior, silent, lag >= 0, from up to --max-paths
      dataset paths in stage2's order (randperm, network seed), stopping at --max-elig states.
      Rotation has no silent room state (the heading input always differs between twins), so for
      rotation the eligible set is every room-interior state, all at lag 0.
  Pre set. Room-interior states with lag = -1 (no informative input yet on the path): a random 2%
      sample, at most --pre-quota. Bin 'pre': a negative control (the ideal observer is at chance).
  Bins. stage2_retention.BINS (0 .. 10, 11-15, 16-20, 21-30, 31-50, 51-100, >= 101), plus 'pre'.

Measures, per network and lag bin.
  S   normalized twin separation. For a state t of trajectory p in room r with key k:
          m_own = mean of the eligible states in (r, k), trajectory p left out;
          m_oth = mean of the eligible states in (1 - r, k), trajectory p left out;
          S_t = (|h_t - m_oth| - |h_t - m_own|) / s,
      s = pooled within-(room, key) RMS spread of the eligible states (in-sample group means).
      S_t is NaN if either left-out group has < MIN_N = 5 states. S(bin) = mean of S_t.
      S = 0: the sheets are glued; S > 0: h_t lies nearer its own room's sheet.
      S_se: SE of S(bin) clustered by trajectory. S_null_mean, S_null_sd: S(bin) over --n-perm
      trajectory-level room-label flips (each trajectory's labels swapped with probability 1/2;
      glued sheets leave the distribution of S unchanged under the flip). The null includes the
      noise of the sheet means, which S_se does not.
      Selftest run 1 (selftest/, code twin_geometry_run1.py): S recovers 0.33 to 0.51 of the chosen
      half-life. The sheet means pool all lags, so S_t scales with its key's own sheet separation,
      and the keys that short-lag states occupy have larger separations (composition). S is kept
      for comparison; S_proj is the measure.
  S_proj  projected twin separation. With the same left-out means, u_t = (m_own - m_oth) /
      |m_own - m_oth| (own room positive) and S_proj_t = (h_t - (m_own + m_oth) / 2) . u_t / s_u,
      s_u = pooled within-(room, key) SD along each key's in-sample twin direction (eligible
      states, in-sample group means). With a separation a_t along the key's true direction,
      S_proj_t ~ (a_t / 2) cos(error of u_key) / s_u: no factor of the key's own separation. Same
      SE, null and NaN rule as S.
  knn_acc, mlp_acc, linear_acc: room decoders on the hidden state: 15-NN distance-weighted
      (stage2's knn), MLPClassifier (128 hidden units, early stopping), LogisticRegression
      (stage2's logit). GroupKFold(5) by trajectory, StandardScaler per fold. Training: eligible
      states only, balanced between rooms within each twin key (stage2's `balanced`, the key in
      place of the cell). Scoring: a key-balanced subset of each bin (stage2's `score`). Neither
      position nor heading carries room information in training or scoring. Decoder states: the
      eligible states, a random --bin-quota per bin, and the pre set. *_se: clustered by trajectory.
  ideal_acc: the exact forward filter (field_class.observer: ceiling_exact's tables and update),
      pair posterior B(t) = P(x_t | H_t) / (P(x_t | H_t) + P(g.x_t | H_t)) summed over heading;
      accuracy of the choice B > 0.5 (ties count 0.5), over every state of the bin.

Half-lives, per network (lag bins >= 0 with >= MIN_BIN_N = 50 states), for S and S_proj.
  S_half_life: S(lag) = S_inf + (S_0 - S_inf) 2^(-lag / T) fitted to the bin means, the model
      averaged over each bin's own lag histogram (no bias from wide bins). T in steps.
      S_fit_status 'ok' if the covariance is finite and T lies inside the fitted lag range.
  S_half_lag: model-free, stage2's half_lag on S / S(first bin): the lag at which S first falls
      below half its value in the shortest-lag bin. S_proj_half_life, S_proj_half_lag: the same.
  {linear,knn,mlp}_half_lag: stage2's half_lag on rho = (acc - 0.5) / (ideal_acc - 0.5) (stage2
      put a memoryless-code floor F where this puts 0.5; key-balanced scoring makes 0.5 chance).

Peak memory (per process, stated before launch). n = max_elig + one chunk (100 paths x 195) +
pre_quota = 120,000 + 19,500 + 3,000 = 142,500 states. Hidden states n x 500 x 4 B = 285 MB, held
twice while the per-path lists are joined (570 MB transient); per-(trajectory, group) sums at most
n x 500 x 4 B = 285 MB; S gathers ROW_CHUNK x 500 x 8 B x 9 = 180 MB; decoder states
<= (17 x 3,000 + 3,000) x 500 x 4 B = 108 MB plus float32 fold copies 108 MB; k-NN blocks capped
by sklearn working_memory = 256 MB; one forward chunk 100 x 200 x 500 x 4 B = 40 MB; filter
beliefs 100 x N x 8 B < 2 MB; torch + sklearn about 400 MB. Bound: 1.7 GB. The selftest builds a
synthetic H of the same size: same bound.

usage: twin_geometry.py --selftest --out-dir DIR
       twin_geometry.py --checkpoint CKPT --out-prefix DIR/networks/TAG
       twin_geometry.py --summarize --out-dir DIR --stage2-csv FILE
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import field_class as fc  # noqa: E402
from project5_symmetry.analysis import stage2_retention as s2  # noqa: E402
from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402
from project5_symmetry.environments import compartment_arenas as ca  # noqa: E402

ROOMS = fc.ROOMS
NKEY = ca.SIZE * ca.SIZE * 4                 # local cell x relative heading
G = 2 * NKEY                                 # (room, key) groups
PRE = (-1, -1)
ALL_BINS = (PRE,) + s2.BINS
MIN_N, MIN_BIN_N = 5, 50
PRE_P = 0.02
CHUNK, ROW_CHUNK = 100, 5000
K_SELFTEST = 5                               # rollout length k of every j3_comp checkpoint
CODES = ('knn', 'mlp', 'linear')
SELF_D, SIG_TRAJ = 500, 0.5


# ---------------------------------------------------------------- keys, lags, setup
def partner(grp):
    """(room, key) group -> the other room's group with the same key."""
    return (grp + NKEY) % G


def twin_keys(pos, heading, mode):
    """(room, key) per state; pos (n, 2) MiniGrid (col, row). key = -1 outside the rooms."""
    room, loc = label_rooms(np.asarray(pos), mode)
    _, gh = ca.group(mode)
    h = np.asarray(heading).astype(np.int64)
    key = (loc[:, 0] * ca.SIZE + loc[:, 1]) * 4 + np.where(room == 1, gh(h), h)
    return room, np.where(room >= 0, key, -1)


def setup_mode(mode):
    """World tables, the informative table (row, col, heading) and whether silent room states exist.
    Checks: the heading shift of the twin, twins share a key, render_table agrees with the world."""
    S_ = fc.setup(mode)
    if S_['heading_shift'] != [{'translation': 0, 'rotation': 2}[mode]]:
        raise AssertionError(f'{mode}: heading shift {S_["heading_shift"]}')
    _, gh = ca.group(mode)
    if not np.array_equal(gh(gh(np.arange(4))), np.arange(4)):
        raise AssertionError('heading map is not an involution')
    _, informative = s2.render_table(mode, 0.0)
    world = S_['world']
    st = np.array(world['states'])                                   # (col, row, heading)
    room, key = twin_keys(st[:, :2], st[:, 2], mode)
    tab = np.ones((ca.ARENA, ca.ARENA, 4), bool)                      # not passable -> informative
    n_silent = 0
    for i, (c, r, h) in enumerate(world['states']):
        q = s2.pair(mode, r, c, h)
        j = world['index'].get((q[1], q[0], q[2]))
        inf_world = j is None or world['obs_id'][i] != world['obs_id'][j] or q[2] != h
        if informative[(r, c, h)] != inf_world:
            raise AssertionError(f'{mode} {(r, c, h)}: render_table and world table disagree')
        tab[r, c, h] = informative[(r, c, h)]
        if room[i] >= 0:
            if j is None or room[j] != 1 - room[i] or key[j] != key[i]:
                raise AssertionError(f'{mode} {(r, c, h)}: twin does not share the key')
            n_silent += not informative[(r, c, h)]
    return S_, tab, n_silent > 0


def bin_label(lo, hi):
    return 'pre' if lo < 0 else (str(lo) if lo == hi else f'{lo}+' if hi >= 10 ** 6 else f'{lo}-{hi}')


def load_path(ds, j):
    """One dataset path in field_class.load_paths' format."""
    obs, act, pos, hd = ds[j]
    T = act.shape[0]
    return dict(idx=j, obs=obs.numpy()[:T], act=act.numpy(), pos=pos.numpy()[:T].astype(np.int64),
                heading=hd.numpy()[:T].astype(np.int64))


@torch.no_grad()
def collect(model, ds, mode, S_, tab, silent_mode, seed, max_paths, max_elig, pre_quota):
    """Eligible and pre states. Path order and hidden-state init as stage2_retention.collect (randperm
    with the network seed, torch.manual_seed(seed), one batched main-trajectory forward per chunk of
    100 paths). model None: metadata only (selftest). Returns H (n, 500) float32 or (n, 0), the
    per-state arrays (room, key, lag, tid, B, sheet) and counts."""
    rng = np.random.default_rng(seed + 101)
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:max_paths]
    torch.manual_seed(seed)
    k = model.k if model is not None else K_SELFTEST
    fields = ('H', 'room', 'key', 'lag', 'tid', 'B')
    out = {s: {f: [] for f in fields} for s in ('elig', 'pre')}
    n_elig = n_paths = 0
    for i in range(0, len(order), CHUNK):
        paths = [load_path(ds, int(j)) for j in order[i:i + CHUNK]]
        T = paths[0]['act'].shape[0]
        L = T - k
        _, B = fc.observer(S_, paths, 'full')                         # (n * T, 1), views checked
        B = B[:, 0].reshape(len(paths), T)[:, :L]
        if model is not None:
            O = torch.from_numpy(np.stack([p['obs'] for p in paths]))
            A = torch.from_numpy(np.stack([p['act'] for p in paths]))
            Hb = model._forward_main_trajectory(O, A)[:, :L].numpy()
        for n, p in enumerate(paths):
            pos, hd = p['pos'], p['heading']
            inf = tab[pos[:, 1], pos[:, 0], hd]
            lag = s2.lags(inf)[:L]
            room, key = twin_keys(pos[:L], hd[:L], mode)
            el = (room >= 0) & (lag >= 0)
            if silent_mode:
                el &= ~inf[:L]
            pr = (room >= 0) & (lag < 0) & (rng.random(L) < PRE_P)
            if np.isnan(B[n][room >= 0]).any():
                raise AssertionError(f'path {p["idx"]}: a room state has no pair posterior')
            for s, m in (('elig', el), ('pre', pr)):
                o = out[s]
                o['H'].append(Hb[n][m] if model is not None else np.zeros((int(m.sum()), 0), np.float32))
                o['room'].append(room[m]); o['key'].append(key[m]); o['lag'].append(lag[m])
                o['tid'].append(np.full(int(m.sum()), p['idx'])); o['B'].append(B[n][m])
            n_elig += int(el.sum())
        n_paths += len(paths)
        if n_elig >= max_elig:
            break
    pre = {f: np.concatenate(v) for f, v in out['pre'].items()}
    n_pre_all = len(pre['room'])
    if n_pre_all > pre_quota:
        keep = np.sort(rng.choice(n_pre_all, pre_quota, replace=False))
        pre = {f: v[keep] for f, v in pre.items()}
    H = np.concatenate(out['elig']['H'] + [pre['H']])
    del out['elig']['H']
    d = {f: np.concatenate(out['elig'][f] + [pre[f]]) for f in fields if f != 'H'}
    d['sheet'] = np.r_[np.ones(n_elig, bool), np.zeros(len(pre['room']), bool)]
    return H, d, dict(n_paths_read=n_paths, n_elig=n_elig, n_pre=len(pre['room']), n_pre_sampled_from=n_pre_all)


# ---------------------------------------------------------------- twin separation S
def prepare_sums(H, room, key, tid, sheet):
    """Per-(trajectory, group) sums PS (float32) and counts PN over the sheet states, and for every
    state the pair index of its own trajectory in its own group (own) and in the twin group (oth)."""
    grp = room.astype(np.int64) * NKEY + key
    ix = np.flatnonzero(sheet)
    pk = tid[ix].astype(np.int64) * G + grp[ix]
    upk, inv = np.unique(pk, return_inverse=True)
    srt = np.argsort(inv, kind='stable')
    ixs = ix[srt]
    starts = np.searchsorted(inv[srt], np.arange(len(upk)))
    ends = np.r_[starts[1:], len(ixs)]
    PS = np.empty((len(upk), H.shape[1]), np.float32)
    p0 = 0
    while p0 < len(upk):
        p1 = max(p0 + 1, int(np.searchsorted(ends, starts[p0] + ROW_CHUNK, side='right')))
        s0, s1 = starts[p0], ends[p1 - 1]
        PS[p0:p1] = np.add.reduceat(H[ixs[s0:s1]].astype(np.float64), starts[p0:p1] - s0, axis=0)
        p0 = p1
    SS = sum(float((H[ix[c:c + ROW_CHUNK]].astype(np.float64) ** 2).sum()) for c in range(0, len(ix), ROW_CHUNK))

    def lookup(q):
        j = np.minimum(np.searchsorted(upk, q), len(upk) - 1)
        return np.where(upk[j] == q, j, -1)
    t64 = tid.astype(np.int64)
    utid = np.unique(tid)
    return dict(grp=grp, PS=PS, PN=(ends - starts).astype(np.float64), pair_grp=upk % G,
                own=lookup(t64 * G + grp), oth=lookup(t64 * G + partner(grp)), SS=SS, utid=utid,
                state_u=np.searchsorted(utid, tid), pair_u=np.searchsorted(utid, upk // G), sheet=sheet)


def twin_S(H, P, flips=None, lto=True):
    """S_t and S_proj_t for every state, the pooled within-group RMS spread s and the pooled
    within-group SD s_u along each key's in-sample twin direction. flips (len(P['utid']),) bool:
    swap the room labels of those trajectories (null). lto False: in-sample means (no left-out
    trajectory; the state itself is in its own mean)."""
    pg, gs = P['pair_grp'], P['grp']
    if flips is not None:
        pg = np.where(flips[P['pair_u']], partner(pg), pg)
        gs = np.where(flips[P['state_u']], partner(gs), gs)
    Sum = np.zeros((G, H.shape[1]))
    for b in range(0, len(pg), 20_000):
        m = len(pg[b:b + 20_000])
        A = sp.csr_matrix((np.ones(m), (pg[b:b + 20_000], np.arange(m))), shape=(G, m))
        Sum += A @ P['PS'][b:b + 20_000].astype(np.float64)
    N = np.bincount(pg, weights=P['PN'], minlength=G)
    nz = N > 0
    rms = float(np.sqrt((P['SS'] - ((Sum[nz] ** 2).sum(1) / N[nz]).sum()) / N.sum()))
    mg = Sum / np.maximum(N, 1)[:, None]                              # in-sample group means
    du = np.vstack([mg[:NKEY] - mg[NKEY:]] * 2)                       # per group: its key's twin vector
    nu = np.linalg.norm(du, axis=1)
    Ug = du / np.where(nu > 0, nu, 1.0)[:, None]
    ok_u = (np.minimum(N[:NKEY], N[NKEY:]) >= MIN_N) & (nu[:NKEY] > 0)
    ok_u = np.r_[ok_u, ok_u]
    S, Sp = np.full(len(gs), np.nan), np.full(len(gs), np.nan)
    ss_u, n_u = 0.0, 0
    for c in range(0, len(gs), ROW_CHUNK):
        sl = slice(c, c + ROW_CHUNK)
        h = H[sl].astype(np.float64)
        ms, okk = [], []
        for g, pr in ((gs[sl], P['own'][sl]), (partner(gs[sl]), P['oth'][sl])):
            s, n = Sum[g], N[g].copy()
            if lto:
                has = pr >= 0
                s[has] -= P['PS'][pr[has]]
                n[has] -= P['PN'][pr[has]]
            ok = n >= MIN_N
            ms.append(s / np.where(ok, n, 1.0)[:, None])
            okk.append(ok)
        d_own = np.sqrt(((h - ms[0]) ** 2).sum(1))
        d_oth = np.sqrt(((h - ms[1]) ** 2).sum(1))
        ok = okk[0] & okk[1]
        S[sl] = np.where(ok, (d_oth - d_own) / rms, np.nan)
        diff = ms[0] - ms[1]
        nd = np.linalg.norm(diff, axis=1)
        proj = ((h - 0.5 * (ms[0] + ms[1])) * diff).sum(1) / np.where(nd > 0, nd, 1.0)
        Sp[sl] = np.where(ok & (nd > 0), proj, np.nan)
        g = gs[sl]
        sh = P['sheet'][sl] & ok_u[g]
        ss_u += float(((((h[sh] - mg[g[sh]]) * Ug[g[sh]]).sum(1)) ** 2).sum())
        n_u += int(sh.sum())
        del h, ms, diff
    sd_u = float(np.sqrt(ss_u / n_u)) if n_u else np.nan
    return S, Sp / sd_u, rms, sd_u


def cluster_se(v, cl):
    """SE of mean(v) clustered by cl (CR1-style: C / (C - 1) small-sample factor)."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan
    _, inv = np.unique(cl, return_inverse=True)
    C = inv.max() + 1
    if C < 2:
        return np.nan
    r = np.bincount(inv, weights=v - v.mean(), minlength=C)
    return float(np.sqrt(C / (C - 1) * (r ** 2).sum()) / len(v))


def fit_half_life(hists, y, prefix='S'):
    """S(lag) = S_inf + (S_0 - S_inf) 2^(-lag / T) fitted to bin means y, each bin's prediction the
    model averaged over its lag histogram hists[b] = (lags, counts). Unweighted least squares.
    Keys are prefixed with `prefix` (S_half_life, S_proj_half_life, ...)."""
    out = fit_exp2(hists, y)
    return {f'{prefix}_{k}': v for k, v in out.items()}


def fit_exp2(hists, y):
    y = np.asarray(y, float)
    nan = {'inf': np.nan, '0': np.nan, 'half_life': np.nan, 'fit_rmse': np.nan}
    if len(y) < 4:
        return nan | dict(fit_status='insufficient')

    def f(xb, s_inf, s0, logT):
        T = np.exp(logT)
        return np.array([(c * (s_inf + (s0 - s_inf) * 2.0 ** (-v / T))).sum() / c.sum()
                         for v, c in (hists[int(i)] for i in xb)])
    x = np.arange(len(y), dtype=float)
    try:
        p, cov = curve_fit(f, x, y, p0=(y[-1], y[0], np.log(10.0)),
                           bounds=([-np.inf, -np.inf, np.log(0.05)], [np.inf, np.inf, np.log(1e4)]),
                           maxfev=20000)
    except (RuntimeError, ValueError):
        return nan | dict(fit_status='fit_failed')
    T = float(np.exp(p[2]))
    lmin = min(float(v.min()) for v, _ in hists)
    lmax = max(float(v.max()) for v, _ in hists)
    st = 'ok' if np.isfinite(cov).all() and lmin < T < lmax else 'unidentified'
    return {'inf': float(p[0]), '0': float(p[1]), 'half_life': T,
            'fit_rmse': float(np.sqrt(np.mean((f(x, *p) - y) ** 2))), 'fit_status': st}


# ---------------------------------------------------------------- decoders
def decode(X, room, key, tid, train_ok, seed):
    """Held-out-trajectory predictions of every code (GroupKFold(5)); training on train_ok states,
    rooms balanced within each twin key."""
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    makers = dict(knn=s2.knn, linear=s2.logit,
                  mlp=lambda: MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-4, early_stopping=True,
                                            max_iter=200, random_state=seed))
    rng = np.random.default_rng(seed)
    pred = {c: np.full(len(room), -1) for c in CODES}
    for tr, te in GroupKFold(n_splits=5).split(X, groups=tid):
        tr = tr[train_ok[tr]]
        tr = tr[s2.balanced(room[tr], key[tr], rng)]
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        for c in CODES:
            pred[c][te] = makers[c]().fit(Xtr, room[tr]).predict(Xte)
        del Xtr, Xte
    return pred


def decoder_subset(lag, sheet, quota, rng):
    keep = []
    for lo, hi in s2.BINS:
        ix = np.flatnonzero(sheet & (lag >= lo) & (lag <= hi))
        keep.append(np.sort(rng.choice(ix, quota, replace=False)) if len(ix) > quota else ix)
    return np.sort(np.concatenate(keep + [np.flatnonzero(~sheet)]))


def score_with_se(pred, room, key, tid, lag, sel, rng):
    acc, n, ix = s2.score(pred, room, key, sel, rng)
    se = {c: cluster_se((pred[c][ix] == room[ix]).astype(float), tid[ix]) if n else np.nan for c in pred}
    return acc, se, n, (float(lag[ix].mean()) if n else np.nan)


def ideal_accuracy(B):
    if not len(B):
        return np.nan
    return float(np.mean(np.where(np.abs(B - 0.5) < 1e-9, 0.5, (B > 0.5).astype(float))))


def half_lags(rows):
    """Model-free half-lags of S and S_proj (relative to the shortest-lag bin) and of each decoder's rho."""
    out = {}
    r = [x for x in rows if x['lo'] >= 0 and x['n_S'] >= MIN_BIN_N]
    out['S_ref_lag'] = r[0]['lag_mean'] if r else np.nan
    for s_key in ('S', 'S_proj'):
        out[f'{s_key}_half_lag'] = (s2.half_lag([x['lag_mean'] for x in r], [x[s_key] / r[0][s_key] for x in r])
                                    if len(r) >= 2 and r[0][s_key] > 0 else np.nan)
    r = [x for x in rows if x['lo'] >= 0 and x['n_dec'] >= MIN_BIN_N]
    for c in CODES:
        rho = [(x[f'{c}_acc'] - 0.5) / (x['ideal_acc'] - 0.5) if x['ideal_acc'] > 0.5 else np.nan for x in r]
        out[f'{c}_half_lag'] = s2.half_lag([x['lag_mean_dec'] for x in r], rho) if len(r) >= 2 else np.nan
    return out


# ---------------------------------------------------------------- one set of states
def analyse(H, d, seed, a, lto_check=False):
    """Bin rows and per-network summary for hidden states H and per-state arrays d."""
    t0 = time.time()
    room, key, lag, tid, sheet = d['room'], d['key'], d['lag'], d['tid'], d['sheet']
    P = prepare_sums(H, room, key, tid, sheet)
    S, Sp, rms, sd_u = twin_S(H, P)
    masks = [(lo, hi, (lag >= lo) & (lag <= hi)) for lo, hi in ALL_BINS]
    prng = np.random.default_rng(seed + 31)
    null = {c: np.full((a.n_perm, len(masks) + 1), np.nan) for c in ('S', 'S_proj')}
    mean_or_nan = (lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
    for k in range(a.n_perm):
        Sk, Spk, _, _ = twin_S(H, P, prng.random(len(P['utid'])) < 0.5)
        for c, x in (('S', Sk), ('S_proj', Spk)):
            null[c][k] = [mean_or_nan(x[m]) for *_, m in masks] + [mean_or_nan(x[sheet])]
        del Sk, Spk
    t_s = time.time() - t0
    dec = decoder_subset(lag, sheet, a.bin_quota, np.random.default_rng(seed + 41))
    rd, kd, td, ld = room[dec], key[dec], tid[dec], lag[dec]
    pred = decode(H[dec], rd, kd, td, sheet[dec], seed)
    srng = np.random.default_rng(seed + 11)
    def stats(c, x, v, nl):
        return {c: float(x[v].mean()) if v.any() else np.nan, f'{c}_se': cluster_se(x[v], tid[v]),
                f'{c}_null_mean': float(np.nanmean(nl)) if np.isfinite(nl).any() else np.nan,
                f'{c}_null_sd': float(np.nanstd(nl, ddof=1)) if np.isfinite(nl).sum() > 1 else np.nan}
    rows, hists = [], []
    for b, (lo, hi, m) in enumerate(masks):
        v = m & np.isfinite(S) & np.isfinite(Sp)
        acc, se, ndec, lmd = score_with_se(pred, rd, kd, td, ld, m[dec], srng)
        rows.append(dict(lag_bin=bin_label(lo, hi), lo=lo, hi=hi,
                         lag_mean=float(lag[v].mean()) if v.any() else np.nan,
                         n_steps=int(m.sum()), n_S=int(v.sum()), n_traj=int(len(np.unique(tid[m]))),
                         **stats('S_proj', Sp, v, null['S_proj'][:, b]), **stats('S', S, v, null['S'][:, b]),
                         n_dec=ndec, lag_mean_dec=lmd,
                         **{f'{c}_acc': acc[c] for c in CODES}, **{f'{c}_se': se[c] for c in CODES},
                         ideal_acc=ideal_accuracy(d['B'][m])))
        hists.append(np.unique(lag[v], return_counts=True))
    fit_ix = [i for i, x in enumerate(rows) if x['lo'] >= 0 and x['n_S'] >= MIN_BIN_N]
    summ = {}
    for c in ('S_proj', 'S'):
        summ |= fit_half_life([hists[i] for i in fit_ix], [rows[i][c] for i in fit_ix], prefix=c)
    summ['fit_bins'] = len(fit_ix)
    summ |= half_lags(rows)
    v = sheet & np.isfinite(S) & np.isfinite(Sp)
    pacc, pse, pn, _ = score_with_se(pred, rd, kd, td, ld, sheet[dec], srng)
    summ |= dict(rms_spread=rms, sd_u=sd_u, n_S_pooled=int(v.sum()))
    for c, x in (('S_proj', Sp), ('S', S)):
        summ |= {f'{c}_pooled': float(x[v].mean()), f'{c}_pooled_se': cluster_se(x[v], tid[v]),
                 f'{c}_pooled_null_mean': float(np.nanmean(null[c][:, -1])),
                 f'{c}_pooled_null_sd': float(np.nanstd(null[c][:, -1], ddof=1))}
    summ |= dict(n_dec_pooled=pn, **{f'{c}_pooled_acc': pacc[c] for c in CODES},
                 **{f'{c}_pooled_se': pse[c] for c in CODES},
                 n_perm=a.n_perm, t_S_s=round(t_s, 1), t_decode_s=round(time.time() - t0 - t_s, 1))
    if lto_check:
        Sn, Spn, _, _ = twin_S(H, P, lto=False)
        summ['S_pooled_no_lto'] = float(np.nanmean(Sn[sheet]))
        summ['S_proj_pooled_no_lto'] = float(np.nanmean(Spn[sheet]))
    return rows, summ


# ---------------------------------------------------------------- real networks
def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def provenance():
    here = Path(__file__).resolve().parent
    return dict(md5_twin_geometry=md5(__file__), md5_field_class=md5(here / 'field_class.py'),
                md5_stage2_retention=md5(here / 'stage2_retention.py'))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {path} ({len(rows)} rows)', flush=True)


def run_network(a):
    import sklearn
    import project5_symmetry.analysis.spectral_learning as SL
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    t0 = time.time()
    torch.set_num_threads(a.threads)
    sklearn.set_config(working_memory=256)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    mode, seed, step = meta['mode'], int(meta['seed']), ck['step']
    if mode not in ROOMS or meta.get('store') != f'compartment/{mode}' or meta.get('tint') or meta.get('sigma'):
        raise AssertionError(f'{a.checkpoint}: unexpected meta {meta}')
    trained = str(step) != '0'
    S_, tab, silent_mode = setup_mode(mode)
    model = model_from_checkpoint(ck, torch.device('cpu'))
    H, d, cnt = collect(model, SL.LazyTrajectories(fc.dataset_dir(mode)), mode, S_, tab, silent_mode, seed,
                        a.max_paths, a.max_elig, a.pre_quota)
    del model, ck
    ident = dict(network=f'{mode}_s{seed}_{"trained" if trained else "init"}', mode=mode, seed=seed,
                 step=str(step), trained=trained)
    print(f'{ident["network"]}: {cnt}, silent states exist: {silent_mode}, {time.time() - t0:.0f}s', flush=True)
    rows, summ = analyse(H, d, seed, a)
    summ = ident | dict(checkpoint=a.checkpoint, silent_mode=silent_mode) | cnt | summ | dict(
        wall_s=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024) \
        | provenance()
    Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    write_csv(f'{a.out_prefix}_bins.csv', [ident | r for r in rows])
    write_csv(f'{a.out_prefix}_network.csv', [summ])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()}, flush=True)


# ---------------------------------------------------------------- selftest
def selftest(a):
    """Known answers through the full pipeline, on the real translation trajectories (seed 20 order:
    real lags, keys, rooms, trajectory ids and ideal-observer posteriors) with synthetic H:
        h_t = mu_key + sign_room (amp_t / 2) u_key + c_traj + eps_t,
    mu_key ~ N(0, 1)^D, u_key a random unit vector, c_traj ~ N(0, 0.5^2)^D per trajectory (the
    left-out trajectory must absorb it), eps ~ N(0, 1)^D, D = 500, R = sqrt(D (1 + 0.5^2)) = 25.
    Cases (amp on lag >= 0 states; pre states 0 except 'separated'; u per key unless 'shared'):
        glued                 amp = 0
        separated             amp = 2 R on every state
        decay_T8_a0.5         amp = 0.5 R 2^(-lag / 8)
        decay_T20_a0.5        amp = 0.5 R 2^(-lag / 20)
        decay_T20_a2          amp = 2 R 2^(-lag / 20)   (large separation: recorded, not gated)
        decay_T20_a0.5_shared amp = 0.5 R 2^(-lag / 20), one direction u for every key (run 2)
    Gates (run-1 bars, applied to S_proj from run 2 on): glued pooled |S_proj| <= 3 null sd and
    every bin (n_S >= 50) |S_proj| <= 4 null sd; glued decoders pooled |acc - 0.5| <= 3 se;
    separated k-NN and MLP >= 0.99 in every bin with n_dec >= 50, S_proj min / max over lag bins
    >= 0.9 and S_proj_half_lag infinite; decay a0.5 cases (per key and shared): S_proj_half_life
    within 10 % of T with fit status ok. Recorded, not gated: the run-1 checks on the distance S
    (superseded measure); the separated linear-decoder check, a known limit of the linear readout
    with per-key directions (run 1 failed it at the 0.99 bar; one shared direction gives 1.0;
    ungated by the coordinator's decision, and no linear output supports a claim); in-sample means
    in the glued case; model-free half-lags against first-bin lag + T; decoder half-lags; a = 2."""
    import sklearn
    import project5_symmetry.analysis.spectral_learning as SL
    torch.set_num_threads(a.threads)
    sklearn.set_config(working_memory=256)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mode, seed = 'translation', 20
    S_, tab, silent_mode = setup_mode(mode)
    _, d, cnt = collect(None, SL.LazyTrajectories(fc.dataset_dir(mode)), mode, S_, tab, silent_mode, seed,
                        a.max_paths, a.max_elig, a.pre_quota)
    print(f'selftest states: {cnt}', flush=True)
    n, D = len(d['room']), SELF_D
    rng = np.random.default_rng(2026)
    mu = rng.normal(0, 1, (NKEY, D))
    U = rng.normal(size=(NKEY, D))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    _, tinv = np.unique(d['tid'], return_inverse=True)
    Coff = rng.normal(0, SIG_TRAJ, (tinv.max() + 1, D))
    R = np.sqrt(D * (1 + SIG_TRAJ ** 2))
    sign = np.where(d['room'] == 0, 1.0, -1.0)
    lag = d['lag'].astype(float)
    post = lag >= 0
    U_shared = np.repeat(U[:1], NKEY, 0)
    cases = [('glued', np.zeros(n), None, U), ('separated', np.full(n, 2 * R), None, U),
             ('decay_T8_a0.5', np.where(post, 0.5 * R * 2.0 ** (-lag / 8), 0.0), 8.0, U),
             ('decay_T20_a0.5', np.where(post, 0.5 * R * 2.0 ** (-lag / 20), 0.0), 20.0, U),
             ('decay_T20_a2', np.where(post, 2 * R * 2.0 ** (-lag / 20), 0.0), 20.0, U),
             ('decay_T20_a0.5_shared', np.where(post, 0.5 * R * 2.0 ** (-lag / 20), 0.0), 20.0, U_shared)]
    run1 = {}
    if a.run1_dir:
        with open(Path(a.run1_dir) / 'selftest_checks.csv') as fh:
            run1 = {r['check']: r['value'] for r in csv.DictReader(fh)}
    checks, bins_out, nets_out = [], [], []

    def check(name, value, ok, crit, gate=True):
        checks.append(dict(check=name, value=value, criterion=crit, passed=bool(ok), gate=gate))
        print(('PASS ' if ok else 'FAIL ') + ('' if gate else '[recorded, not gated] ') + f'{name}: {value} ({crit})',
              flush=True)

    H = np.empty((n, D), np.float32)
    for ci, (name, amp, T, Ud) in enumerate(cases):
        nrng = np.random.default_rng(3000 + ci)
        for c in range(0, n, ROW_CHUNK):
            sl = slice(c, c + ROW_CHUNK)
            kk = d['key'][sl]
            H[sl] = (mu[kk] + (sign[sl] * amp[sl] / 2)[:, None] * Ud[kk] + Coff[tinv[sl]]
                     + nrng.normal(0, 1, (len(kk), D)))
        rows, summ = analyse(H, d, seed, a, lto_check=(name == 'glued'))
        bins_out += [dict(case=name) | r for r in rows]
        nets_out.append(dict(case=name, true_half_life=T) | summ)
        lagbins = [r for r in rows if r['lo'] >= 0 and r['n_S'] >= MIN_BIN_N]
        for col in ('S_proj', 'S'):
            print(f'{name}: {col} by bin ' + ', '.join(f'{r["lag_bin"]}:{r[col]:.4f}' for r in rows if r['n_S']),
                  flush=True)
        print(f'{name}: knn by bin ' + ', '.join(f'{r["lag_bin"]}:{r["knn_acc"]:.3f}' for r in rows if r['n_dec']),
              flush=True)
        for col, gate in (('S_proj', True), ('S', False)):        # S: run-1 measure, recorded only
            tag = '' if gate else ' [run-1 distance measure]'
            if name == 'glued':
                z = summ[f'{col}_pooled'] / summ[f'{col}_pooled_null_sd']
                check(f'glued: pooled {col} / null sd{tag}', round(z, 3), abs(z) <= 3, '|z| <= 3', gate)
                zb = [r[col] / r[f'{col}_null_sd'] for r in rows if r['n_S'] >= MIN_BIN_N]
                check(f'glued: max over bins |{col}| / null sd{tag}', round(max(abs(x) for x in zb), 3),
                      max(abs(x) for x in zb) <= 4, '<= 4', gate)
                check(f'glued: pooled {col}, no left-out trajectory (in-sample means) / null sd{tag}',
                      round(summ[f'{col}_pooled_no_lto'] / summ[f'{col}_pooled_null_sd'], 3), True, 'recorded',
                      gate=False)
            elif name == 'separated':
                ratio = min(r[col] for r in lagbins) / max(r[col] for r in lagbins)
                check(f'separated: {col} min / max over lag bins{tag}', round(ratio, 4), ratio >= 0.9, '>= 0.9', gate)
                check(f'separated: {col}_half_lag{tag}', summ[f'{col}_half_lag'], np.isinf(summ[f'{col}_half_lag']),
                      'inf', gate)
            else:
                err = summ[f'{col}_half_life'] / T - 1
                check(f'{name}: {col}_half_life {summ[f"{col}_half_life"]:.3f} vs {T} (status '
                      f'{summ[f"{col}_fit_status"]}, rmse {summ[f"{col}_fit_rmse"]:.2e}, {col}_0 '
                      f'{summ[f"{col}_0"]:.4f}){tag}', round(err, 4),
                      abs(err) <= 0.1 and summ[f'{col}_fit_status'] == 'ok', '|rel err| <= 0.10, status ok',
                      gate=gate and not name.endswith('a2'))
                exp_hl = summ['S_ref_lag'] + T
                check(f'{name}: model-free {col}_half_lag {summ[f"{col}_half_lag"]:.3f} vs first-bin lag + T = '
                      f'{exp_hl:.2f}{tag}', round(summ[f'{col}_half_lag'] / exp_hl - 1, 4), True, 'recorded',
                      gate=False)
        if name == 'glued':
            for c in CODES:
                acc, se = summ[f'{c}_pooled_acc'], summ[f'{c}_pooled_se']
                check(f'glued: {c} pooled accuracy (se {se:.4f}, n {summ["n_dec_pooled"]})', round(acc, 4),
                      abs(acc - 0.5) <= 3 * se, '|acc - 0.5| <= 3 se')
        elif name == 'separated':
            for c in CODES:
                lo_acc = min(r[f'{c}_acc'] for r in rows if r['n_dec'] >= MIN_BIN_N)
                if c == 'linear':
                    v1 = run1.get('separated: linear min bin accuracy', 'not recorded')
                    check('separated: linear min bin accuracy: known limit of the linear readout (per-key '
                          f'directions); run 1: {v1}; run 2: {lo_acc:.4f}', round(lo_acc, 4), lo_acc >= 0.99,
                          'recorded, not gated (run-1 bar >= 0.99)', gate=False)
                else:
                    check(f'separated: {c} min bin accuracy', round(lo_acc, 4), lo_acc >= 0.99, '>= 0.99')
        else:
            check(f'{name}: decoder half-lags knn {summ["knn_half_lag"]:.2f} mlp {summ["mlp_half_lag"]:.2f} '
                  f'linear {summ["linear_half_lag"]:.2f}', 0, True, 'recorded', gate=False)
    write_csv(out / 'selftest_checks.csv', checks)
    write_csv(out / 'selftest_bins.csv', bins_out)
    write_csv(out / 'selftest_networks.csv', [x | provenance() for x in nets_out])
    gated = [c for c in checks if c['gate']]
    n_fail = sum(not c['passed'] for c in gated)
    print(f'{len(gated) - n_fail} / {len(gated)} gated checks passed; peak RSS '
          f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB', flush=True)
    if n_fail:
        raise SystemExit('selftest failed')
    return checks


# ---------------------------------------------------------------- summary
def summarize(a):
    import pandas as pd
    d = Path(a.out_dir)
    bins = pd.concat([pd.read_csv(f) for f in sorted((d / 'networks').glob('*_bins.csv'))], ignore_index=True)
    nets = pd.concat([pd.read_csv(f) for f in sorted((d / 'networks').glob('*_network.csv'))], ignore_index=True)
    bins.to_csv(d / 'twin_geometry_bins.csv', index=False)
    nets.to_csv(d / 'twin_geometry_networks.csv', index=False)
    print(f'wrote {d / "twin_geometry_bins.csv"} ({len(bins)} rows), '
          f'{d / "twin_geometry_networks.csv"} ({len(nets)} rows)', flush=True)
    hl = []
    for (mode, trained), g in nets.groupby(['mode', 'trained']):
        r = dict(mode=mode, trained=trained, n_networks=len(g),
                 n_S_proj_fit_ok=int((g['S_proj_fit_status'] == 'ok').sum()),
                 n_S_fit_ok=int((g['S_fit_status'] == 'ok').sum()))
        for c in ('S_proj_half_life', 'S_proj_half_lag', 'knn_half_lag', 'mlp_half_lag', 'linear_half_lag',
                  'S_half_life', 'S_half_lag', 'S_proj_pooled', 'S_pooled', 'sd_u', 'rms_spread', 'n_elig',
                  'n_paths_read', 'wall_s', 'peak_rss_mb'):
            x = g[c].replace([np.inf, -np.inf], np.nan)
            r |= {f'{c}_n': int(x.notna().sum()), f'{c}_n_inf': int(np.isinf(g[c]).sum()),
                  f'{c}_mean': x.mean(), f'{c}_min': x.min(), f'{c}_max': x.max()}
        hl.append(r)
    s = pd.read_csv(a.stage2_csv)
    s = s[(s['store'] == 'compartment/translation') & (s['tint'] == 0) & (s['step'].astype(str) == '80000')]
    for c in ('half_lag_net_logit', 'half_lag_net_knn'):
        hl.append(dict(mode='translation', trained=True, source=f'stage2 {c} ({a.stage2_csv})', n_networks=len(s),
                       **{f'{c}_mean': s[c].mean(), f'{c}_min': s[c].min(), f'{c}_max': s[c].max()}))
    pd.DataFrame(hl).to_csv(d / 'twin_geometry_halflives.csv', index=False)
    cond = (bins.groupby(['mode', 'trained', 'lo', 'lag_bin'])
            .agg(n_networks=('network', 'nunique'), n_steps=('n_steps', 'sum'), n_dec=('n_dec', 'sum'),
                 S_proj=('S_proj', 'mean'), S_proj_min=('S_proj', 'min'), S_proj_max=('S_proj', 'max'),
                 S_proj_null_sd=('S_proj_null_sd', 'mean'),
                 S=('S', 'mean'), S_min=('S', 'min'), S_max=('S', 'max'), S_null_sd=('S_null_sd', 'mean'),
                 knn_acc=('knn_acc', 'mean'), mlp_acc=('mlp_acc', 'mean'), linear_acc=('linear_acc', 'mean'),
                 ideal_acc=('ideal_acc', 'mean')).reset_index())
    cond.to_csv(d / 'twin_geometry_conditions.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 200):
        print(pd.DataFrame(hl).T.to_string())
        print(cond.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint')
    ap.add_argument('--out-prefix')
    ap.add_argument('--out-dir')
    ap.add_argument('--stage2-csv')
    ap.add_argument('--run1-dir', help='selftest run-1 directory: its linear-decoder value is recorded beside run 2')
    ap.add_argument('--max-paths', type=int, default=5000)
    ap.add_argument('--max-elig', type=int, default=120_000)
    ap.add_argument('--bin-quota', type=int, default=3000)
    ap.add_argument('--pre-quota', type=int, default=3000)
    ap.add_argument('--n-perm', type=int, default=50)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    (selftest if a.selftest else summarize if a.summarize else run_network)(a)


if __name__ == '__main__':
    main()
