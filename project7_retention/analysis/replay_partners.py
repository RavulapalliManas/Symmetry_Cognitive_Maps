#!/usr/bin/env python3
"""P1 (replay between merged places) and P2 (replay and fold onsets), on existing networks.
Predictions: project7_retention/predictions/P1.json and P2.json (written before this ran).

P1, per network:
  offline rollout   run_replay.offline_rollout from wake states, actions from run_replay.random_actions
                    encoded with the network's own head-direction mode (environments.hd_encodings.apply_hd;
                    run_replay.main passes the full encoding to every network, also to ablated ones)
  decoder           k-nearest-neighbour classifier over cells (k = 15) on standardised wake hidden states;
                    a merged code gives a split posterior, and the argmax lands on either partner
  jump              a decoded step longer than JUMP cells; partner jump: it lands within one cell (Chebyshev)
                    of an image of its source under a non-identity element of the arena's symmetry group
  nulls             random targets: the landing cells permuted across the jumps of the same network (N_PERM
                    draws); wake decoder: the same decoder on held-out wake paths (decoder ambiguity)
  aliasing gap      mean distance between wake population vectors at partner cells over the mean distance
                    between all cell pairs (0 merged, about 1 unrelated)
P2, per checkpoint: replay index (run_replay readout: offline continuity on the ridge-decoded path, scaled
  between the shuffle floor and the wake path) and fold index (1 - aliasing gap); onsets as split_time.
  The registered replay index failed its negative control: untrained translated-room networks (checkpoint 0)
  score 0.997 (median, n = 8). The untrained dynamics are smooth: on seed 20 at checkpoint 0, 61% of decoded
  offline steps are shorter than 0.5 cells and 39% are 0.5 to 2 cells, so nearly every step counts as continuous.
  Exploratory columns (not registered): replay_index_moving, the same scaling of the fraction of steps that move
  between 0.5 and JUMP cells, and the coverage of the offline and wake paths. On seed 20 it gives 0.481 at
  checkpoint 0 and 0.852 at 80,000 updates; it is not a validated replacement. Ridge decoding of position also
  averages twin cells in a folded code, so the decoded wake path covers fewer cells than the true path.

Groups: C4 arena (s4): quarter turns (run_phase_decoding.images 'c4'); C2 (s2): half turn; translated rooms:
the room shift of stage2_retention.pair on room cells. Peak memory per network: wake states 20,000 x 500 x 4 B
= 40 MB (fit) plus 4,000 held-out, the kNN index over the fit set, the rollouts 20 x 200 x 500 x 4 B; torch
and sklearn 0.4 GB. Bound: 0.8 GB with the lazy store (TrajectoryDataset caches the whole store, 1.2 GB:
measured 1.78 GB in the first smoke run).
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

JUMP = 2.0
K_NN = 15
N_PERM = 200
ARENA = 18
N_CONF_BINS = 5
N_SHUF_ORDER = 50


# ---------------------------------------------------------------- partners
def partners(pos, group):
    """(n, m, 2) partner cells of every position and an (n, m) validity mask. group: 'c4', 'c2' (the
    SymmetryArena of size ARENA), 'translation' (room shift, room cells only) or None."""
    pos = np.asarray(pos, int)
    if group in ('c2', 'c4'):
        from project5_symmetry.analysis.run_phase_decoding import images
        im = images(pos, group, ARENA)[:, 1:]
        return im, np.ones(im.shape[:2], bool)
    if group == 'translation':
        from project5_symmetry.analysis.run_compartments import label_rooms
        room, _ = label_rooms(pos, 'translation')
        col, row = pos[:, 0], pos[:, 1]
        prow = np.where(row <= 11, row + 13, row - 13)
        return np.stack([col, prow], 1)[:, None, :], (room >= 0)[:, None]
    return np.zeros((len(pos), 0, 2), int), np.zeros((len(pos), 0), bool)


def jump_stats(D, group, rng=None, n_perm=N_PERM, thresh=JUMP):
    """Jumps of a decoded path D (L, 2), the partner jumps among them, and the random-target null (landings
    permuted across the jumps). Returns counts and rates per step."""
    D = np.asarray(D, int)
    d = np.abs(np.diff(D, axis=0)).max(1) if len(D) > 1 else np.zeros(0)
    eu = np.linalg.norm(np.diff(D, axis=0), axis=1) if len(D) > 1 else np.zeros(0)
    jumps = np.flatnonzero(eu > thresh)
    src, dst = D[jumps], D[jumps + 1]
    im, ok = partners(src, group)

    def hits(landing):
        if not len(landing) or im.shape[1] == 0:
            return np.zeros(len(landing), bool)
        near = (np.abs(im - landing[:, None, :]).max(2) <= 1) & ok
        return near.any(1)
    h = hits(dst)
    rng = rng or np.random.default_rng(0)
    null = np.mean([hits(dst[rng.permutation(len(dst))]).sum() for _ in range(n_perm)]) if len(dst) else 0.0
    n = max(len(D) - 1, 1)
    return dict(steps=int(len(D) - 1), jumps=int(len(jumps)), partner_jumps=int(h.sum()),
                null_partner_jumps=float(null), partner_rate=float(h.sum() / n), null_rate=float(null / n),
                jump_rate=float(len(jumps) / n), median_step=float(np.median(eu)) if len(eu) else np.nan)


def aliasing_gap(H, P, group):
    """Mean distance between cell-mean population vectors at partner cells over the mean distance between
    all pairs of occupied cells. NaN without partners."""
    P = np.asarray(P, int)
    keys, inv = np.unique(P, axis=0, return_inverse=True)
    inv = inv.ravel()
    M = np.zeros((len(keys), H.shape[1]))
    np.add.at(M, inv, H)
    M /= np.bincount(inv)[:, None]
    index = {tuple(k): i for i, k in enumerate(keys)}
    im, ok = partners(keys, group)
    dp = []
    for i in range(len(keys)):
        for j in range(im.shape[1]):
            t = tuple(im[i, j])
            if ok[i, j] and t in index:
                dp.append(np.linalg.norm(M[i] - M[index[t]]))
    if not dp:
        return np.nan
    G = M @ M.T
    sq = np.diag(G)[:, None] + np.diag(G)[None, :] - 2 * G
    iu = np.triu_indices(len(keys), 1)
    return float(np.mean(dp) / np.mean(np.sqrt(np.maximum(sq[iu], 0))))


# ---------------------------------------------------------------- P1b and the P2 order index (20 Nov 2026, parent decisions)
def quotient_dist(a, b, group):
    """Chebyshev distance from each cell of b to the nearest image of the matching cell of a (identity
    included): the distance in the quotient by the group."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    d = np.abs(a - b).max(1).astype(float)
    im, ok = partners(a, group)
    if im.shape[1]:
        dp = np.where(ok, np.abs(im - b[:, None, :]).max(2), np.inf)
        d = np.minimum(d, dp.min(1))
    return d


def partner_jump(src, dst, group, thresh=JUMP):
    """jump_stats' rule per step: a step longer than thresh that lands within one cell of a non-identity
    image of its source."""
    src, dst = np.asarray(src, int), np.asarray(dst, int)
    im, ok = partners(src, group)
    if im.shape[1] == 0:
        return np.zeros(len(src), bool)
    near = ((np.abs(im - dst[:, None, :]).max(2) <= 1) & ok).any(1)
    return near & (np.linalg.norm(dst - src, axis=1) > thresh)


def orbit_key(cells, group):
    """One integer per cell, equal for a cell and its images: the smallest row * 1000 + col in its orbit."""
    cells = np.asarray(cells, int)
    k = cells[:, 1] * 1000 + cells[:, 0]
    im, ok = partners(cells, group)
    for j in range(im.shape[1]):
        k = np.where(ok[:, j], np.minimum(k, im[:, j, 1] * 1000 + im[:, j, 0]), k)
    return k


def conditioned_excess(decode, off_paths, wake_paths_, group, n_bins=N_CONF_BINS):
    """P1b. decode(X) -> (cells (n, 2), confidence (n,)), the decoded cell and its largest posterior.
    Each step t -> t+1 of a path falls in a stratum: the orbit of the decoded source cell and the bin of the
    decoder confidence at the landing state (bin edges: quantiles of the wake landing confidences). The wake
    partner-jump rate of each stratum is the decoder-ambiguity expectation; offline steps in strata without
    wake steps are dropped and counted. Returns observed and expected offline partner-jump rates on the kept
    steps, their difference (the excess), and the dropped fraction.
    FAILED VALIDATION (20 Nov 2026): it passes ambiguity alone and detects twin teleports, but a path confined
    to one side of the orbit reads a false excess of +0.07 to +0.18 (seven stratifications tried; the test is
    marked xfail). The p1b_* columns are therefore not interpretable and are not used for any claim."""
    def steps(paths):
        S, J, C = [], [], []
        for X in paths:
            cells, conf = decode(X)
            S.append(orbit_key(cells[:-1], group)); C.append(conf[1:])
            J.append(partner_jump(cells[:-1], cells[1:], group))
        return np.concatenate(S), np.concatenate(J), np.concatenate(C)
    ws, wj, wc = steps(wake_paths_)
    os_, oj, oc = steps(off_paths)
    edges = np.unique(np.quantile(wc, np.linspace(0, 1, n_bins + 1)[1:-1]))
    wkey = ws * 100 + np.searchsorted(edges, wc)
    okey = os_ * 100 + np.searchsorted(edges, oc)
    uk, inv = np.unique(wkey, return_inverse=True)
    rate = np.bincount(inv.ravel(), weights=wj.astype(float)) / np.bincount(inv.ravel())
    pos = np.searchsorted(uk, okey)
    kept = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == okey)
    if not kept.any():
        return dict(p1b_observed=np.nan, p1b_expected=np.nan, p1b_excess=np.nan, p1b_dropped=1.0, p1b_steps=0)
    obs, exp = float(oj[kept].mean()), float(rate[pos[kept]].mean())
    return dict(p1b_observed=obs, p1b_expected=exp, p1b_excess=obs - exp, p1b_dropped=float(1 - kept.mean()),
                p1b_steps=int(kept.sum()))


def ordered_adjacency(D, group, rng, n_shuf=N_SHUF_ORDER):
    """P2 order statistic of a decoded cell path D (L, 2): among the steps that move in the quotient, the
    fraction that move exactly one cell, minus the same fraction for the path shuffled in time. A path that
    does not move reads 0; a path confined to a few neighbouring cells and a path of independent random cells
    read near 0; an ordered walk across the arena reads high.
    Version 2 (20 Nov 2026). Version 1 counted one-cell moves over all steps, stays included; untrained
    translated-room networks (checkpoint 0) read -0.232 on it (median, n = 8), because a path that mostly
    stays moves less often than its shuffled copy. Conditioning on moving steps removes the stays."""
    D = np.asarray(D, int)
    if len(D) < 3:
        return np.nan

    def adj(X):
        q = quotient_dist(X[:-1], X[1:], group)
        mv = q > 0
        return float((q[mv] == 1).mean()) if mv.any() else 0.0
    return adj(D) - float(np.mean([adj(D[rng.permutation(len(D))]) for _ in range(n_shuf)]))


# ---------------------------------------------------------------- P1c: retention along a path (predictions/P1c.json)
P1C_T = 60
P1C_STARTS = (50, 120)
P1C_ELIGIBLE = 0.1


def fit_side_decoder(H, side):
    """Standardiser and class-balanced logistic regression of the side on states H (side < 0 not used)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    m = side >= 0
    sc = StandardScaler().fit(H[m])
    clf = LogisticRegression(max_iter=2000, class_weight='balanced').fit(sc.transform(H[m]), side[m])
    return sc, clf


def balanced_accuracy(y, yhat):
    """Mean recall over the classes present in y; an uninformative predictor scores 1 / n_classes."""
    cls = np.unique(y)
    return float(np.mean([(yhat[y == c] == c).mean() for c in cls])) if len(cls) else np.nan


def fit_drift(rho):
    """lambda >= 0 minimising sum_t (rho(t) - exp(-lambda t))^2, t = 1..len(rho), finite entries only."""
    from scipy.optimize import minimize_scalar
    rho = np.asarray(rho, float)
    t = np.arange(1, len(rho) + 1)
    ok = np.isfinite(rho)
    return float(minimize_scalar(lambda lam: ((rho[ok] - np.exp(-lam * t[ok])) ** 2).sum(),
                                 bounds=(0.0, 5.0), method='bounded').x)


def retention_along_path(sc, clf, open_X, open_side, wake_X, wake_side, n_classes, open_mask=None, min_loops=30):
    """open_X: (n_loops, T, H) open-loop states, step t = 1..T after the start; open_side: (n_loops, T) true side
    (-1 not scored); wake_X, wake_side: the same steps read with true observations. Returns acc_wake, rho (T,)
    and lambda (NaN when the network does not hold side at wake: acc_wake - chance < P1C_ELIGIBLE).
    open_mask (n_loops, T) bool, exploratory P1c-track (designed after P1c): score step t of a loop only where
    the mask is true (the rollout still tracks the path); a step with fewer than min_loops scored loops is NaN."""
    n, T, Hd = open_X.shape
    chance = 1.0 / n_classes
    po = clf.predict(sc.transform(open_X.reshape(-1, Hd))).reshape(n, T)
    pw = clf.predict(sc.transform(wake_X.reshape(-1, Hd))).reshape(n, T)
    m = wake_side >= 0
    acc_wake = balanced_accuracy(wake_side[m], pw[m])
    keep = open_side >= 0 if open_mask is None else (open_side >= 0) & open_mask
    acc_t = np.array([balanced_accuracy(open_side[:, t][keep[:, t]], po[:, t][keep[:, t]])
                      if keep[:, t].sum() >= (1 if open_mask is None else min_loops) else np.nan for t in range(T)])
    rho = (acc_t - chance) / (acc_wake - chance) if acc_wake - chance > 0 else np.full(T, np.nan)
    lam = fit_drift(rho) if acc_wake - chance >= P1C_ELIGIBLE else np.nan
    return dict(p1c_acc_wake=acc_wake, p1c_chance=chance, p1c_lambda=lam,
                p1c_half_life=float(np.log(2) / lam) if np.isfinite(lam) and lam > 0 else np.nan,
                p1c_eligible=bool(acc_wake - chance >= P1C_ELIGIBLE), p1c_rho=rho)


def side_of(pos, group):
    """Side label of each position: the phase in its C2/C4 orbit, or the room (-1 outside the rooms)."""
    if group in ('c2', 'c4'):
        from project5_symmetry.analysis.run_phase_decoding import orbit_and_phase
        return orbit_and_phase(np.asarray(pos, int), group, ARENA)[1], {'c2': 2, 'c4': 4}[group]
    from project5_symmetry.analysis.run_compartments import label_rooms
    return label_rooms(np.asarray(pos, int), 'translation')[0], 2


def p1c_network(model, dataset, group, hd_mode, seed, n_fit_paths=100, n_test_paths=100, T=P1C_T, starts=P1C_STARTS):
    """P1c readouts of one network: retention of the side along real paths in open loop, and the aliasing gap."""
    import torch
    from project5_symmetry.analysis.run_replay import offline_rollout
    from project5_symmetry.environments.hd_encodings import apply_hd
    from sklearn.neighbors import KNeighborsClassifier
    torch.manual_seed(seed)
    Hf, Pf = wake_paths(model, dataset, hd_mode, n_fit_paths, seed)
    H, P = np.concatenate(Hf), np.concatenate(Pf)
    side, n_classes = side_of(P, group)
    sc, clf = fit_side_decoder(H, side)
    keys, lab = np.unique(P, axis=0, return_inverse=True)
    knn = KNeighborsClassifier(n_neighbors=K_NN).fit(sc.transform(H), lab.ravel())
    g = torch.Generator().manual_seed(seed + 1000)
    OX, OS, WX, WS, OP = [], [], [], [], []
    with torch.no_grad():
        for idx in torch.randperm(len(dataset), generator=g)[:n_test_paths]:
            obs, act, pos, _ = dataset[int(idx)]
            a = apply_hd(act, hd_mode)
            _, h, _ = model(obs.unsqueeze(0), a.unsqueeze(0))
            h = h.squeeze(0)
            ps = pos.numpy()[:len(h)].astype(np.int64)
            for s0 in starts:
                if s0 + T >= len(h):
                    continue
                Hr = offline_rollout(model, h[s0], a[s0 + 1:s0 + 1 + T]).numpy()
                OX.append(Hr); WX.append(h[s0 + 1:s0 + 1 + T].numpy())
                sd = side_of(ps[s0 + 1:s0 + 1 + T], group)[0]
                OS.append(sd); WS.append(sd); OP.append(ps[s0 + 1:s0 + 1 + T])
    out = retention_along_path(sc, clf, np.stack(OX), np.stack(OS), np.stack(WX), np.stack(WS), n_classes)
    rho = out.pop('p1c_rho')
    # tracking control: does the open loop stay on the path in the quotient (decoded cell within one cell of the
    # true cell or of one of its look-alikes)? rho_track(t) = track_open(t) / track_wake, lambda as for the side
    OXa, OPa = np.stack(OX), np.stack(OP)
    n, Tt, Hd = OXa.shape

    def track(X):
        D = keys[knn.predict(sc.transform(X.reshape(-1, Hd)))]
        return (quotient_dist(OPa.reshape(-1, 2), D, group) <= 1).reshape(n, Tt)
    to, tw = track(OXa), track(np.stack(WX))
    rho_track = to.mean(0) / tw.mean()
    out |= dict(p1c_track_wake=float(tw.mean()), p1c_lambda_track=fit_drift(rho_track),
                p1c_track_rho_20=float(rho_track[19]), p1c_track_rho_60=float(rho_track[-1]))
    # exploratory P1c-track (designed after P1c): side retention on the steps where the open loop still tracks
    tr = retention_along_path(sc, clf, OXa, np.stack(OS), np.stack(WX), np.stack(WS), n_classes, open_mask=to)
    rt = tr.pop('p1c_rho')
    out |= dict(p1ct_lambda=tr['p1c_lambda'], p1ct_half_life=tr['p1c_half_life'],
                p1ct_last_t=int(np.flatnonzero(np.isfinite(rt))[-1] + 1) if np.isfinite(rt).any() else 0,
                p1ct_rho_10=float(rt[9]), p1ct_rho_20=float(rt[19]), p1ct_rho_40=float(rt[39]))
    out |= {f'p1c_rho_{t}': float(rho[t - 1]) for t in (1, 5, 10, 20, 40, 60) if t <= len(rho)}
    out |= dict(aliasing_gap=aliasing_gap(H, P, group), p1c_n_loops=len(OX))
    return out


# ---------------------------------------------------------------- rollouts (also used by P3, Part 4 workstream)
def initial_state(core, seed):
    """(1, H) initial hidden state drawn as pRNN_th draws it (uniform on [0, hidden_init_sigma]), from a seeded
    generator instead of torch's global one."""
    import torch
    g = torch.Generator().manual_seed(int(seed))
    return torch.rand(1, core.rnn.cell.hidden_size, generator=g) * core.rnn.hidden_init_sigma


def window_states(core, obs, act, seed):
    """(T, H) hidden states of a wake window: obs (T, n_obs) float as the network reads it (u8 vision / 255),
    act (T, n_act). h[t] is the state after reading obs[t], act[t] (run_replay.manual_rollout, the model's own
    recurrence; the test checks it against pRNN_th._forward_main_trajectory)."""
    import torch
    from project5_symmetry.analysis.run_replay import manual_rollout
    obs, act = torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(act, dtype=torch.float32)
    return manual_rollout(core, obs, act, initial_state(core, seed))[:, 0, :]


def rollout(core, h_start, acts, pred_cols=None, hold=None, fixed=None, return_inputs=False):
    """Offline rollout from h_start (H,) or (1, H) under the actions acts (n, n_act); no environment.
    The observation input at each step is: the network's own prediction sigmoid(h W_out^T) on pred_cols (None:
    every column, which is run_replay.offline_rollout exactly); fixed[c] on each column c of the dict `fixed`
    (held for the whole rollout); hold (n_obs,), the last real observation, on every other column.
    Returns (n, H) hidden states, and the (n, n_obs) observation inputs when return_inputs."""
    import torch
    from project5_symmetry.analysis.run_replay import _cell_params, _layernorm
    W_ih, W_hh, bias, W_out = _cell_params(core)
    n_obs = W_out.shape[0]
    h = torch.as_tensor(h_start, dtype=torch.float32).reshape(1, -1)
    acts = torch.as_tensor(acts, dtype=torch.float32)
    base = torch.zeros(n_obs) if hold is None else torch.as_tensor(hold, dtype=torch.float32).clone()
    pm = torch.ones(n_obs, dtype=torch.bool) if pred_cols is None else torch.zeros(n_obs, dtype=torch.bool)
    if pred_cols is not None:
        pm[torch.as_tensor(pred_cols, dtype=torch.long)] = True
    fc = torch.as_tensor(sorted(fixed or {}), dtype=torch.long)
    fv = torch.as_tensor([fixed[int(c)] for c in fc], dtype=torch.float32) if len(fc) else None
    if len(fc) and pm[fc].any():
        raise ValueError('a column is both predicted and fixed')
    if hold is None and pred_cols is not None and len(fc) + int(pm.sum()) < n_obs:
        raise ValueError('columns neither predicted nor fixed need hold')
    out, ins = [], []
    with torch.no_grad():
        for t in range(acts.shape[0]):
            o = torch.where(pm, torch.sigmoid(h @ W_out.t())[0], base)
            if fv is not None:
                o[fc] = fv
            x = torch.cat([o[None], acts[t:t + 1]], dim=-1)
            h = torch.relu(_layernorm(x @ W_ih.t() + h @ W_hh.t()) + bias)
            out.append(h[0]); ins.append(o)
    H = torch.stack(out).numpy()
    return (H, torch.stack(ins).numpy()) if return_inputs else H


# ---------------------------------------------------------------- networks
def moving_stats(P, lo=0.5, hi=JUMP):
    """Fraction of steps of a decoded path that move between lo and hi cells (a continuous move, not a stay
    and not a jump), and the fraction of arena cells visited."""
    d = np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1)
    cells = {(int(round(x)), int(round(y))) for x, y in P}
    return dict(move_cont=float(((d > lo) & (d <= hi)).mean()), coverage=len(cells) / ARENA ** 2)


def group_of(cond, mode=None):
    return {'s4': 'c4', 's2': 'c2', 's1': None}.get(cond, 'translation' if mode == 'translation' else None)


def wake_paths(model, dataset, hd_mode, n_paths, seed):
    """Hidden states and positions of n_paths stored paths (one array per path), in a seeded order."""
    import torch
    from project5_symmetry.environments.hd_encodings import apply_hd
    g = torch.Generator().manual_seed(seed)
    Hs, Ps = [], []
    with torch.no_grad():
        for idx in torch.randperm(len(dataset), generator=g)[:n_paths]:
            obs, act, pos, _ = dataset[int(idx)]
            _, h, _ = model(obs.unsqueeze(0), apply_hd(act, hd_mode).unsqueeze(0))
            h = h.squeeze(0).numpy()
            Hs.append(h); Ps.append(pos.numpy()[:len(h)].astype(np.int64))
    return Hs, Ps


def score_network(model, dataset, group, hd_mode, seed, n_fit_paths=100, n_test_paths=20, n_roll=20, roll_len=200,
                  raw_actions=False, return_paths=False):
    """P1 and P2 readouts of one network. raw_actions: drive the rollouts with the one-hot compass whatever
    the network's head-direction signal, as run_replay.main and run_sequenceness.main do (fold-paper audit)."""
    import torch
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from project5_symmetry.analysis.run_replay import offline_rollout, path_stats, random_actions
    from project5_symmetry.environments.hd_encodings import apply_hd
    torch.manual_seed(seed)          # the model draws its initial hidden state from torch's global generator
    Hf, Pf = wake_paths(model, dataset, hd_mode, n_fit_paths, seed)
    Ht, Pt = wake_paths(model, dataset, hd_mode, n_test_paths, seed + 1000)
    H, P = np.concatenate(Hf), np.concatenate(Pf)
    sc = StandardScaler().fit(H)
    keys, lab = np.unique(P, axis=0, return_inverse=True)
    knn = KNeighborsClassifier(n_neighbors=K_NN).fit(sc.transform(H), lab.ravel())
    ridge = Ridge(alpha=1.0).fit(sc.transform(H), P.astype(float))
    rng = np.random.default_rng(seed)
    from project5_symmetry.analysis.run_sequenceness import sequenceness
    rng2 = np.random.default_rng(seed + 7)       # new readouts draw here, so the registered ones keep their draws
    off, wake, roll_cont, roll_move = [], [], [], []
    off_X, order_off, cov_off, seq_off, off_D, wake_D = [], [], [], [], [], []
    for r in range(n_roll):
        h0 = torch.from_numpy(H[rng.integers(len(H))]).float()
        acts = random_actions(roll_len, rng)
        acts = acts if raw_actions else apply_hd(acts, hd_mode)
        Hr = offline_rollout(model, h0, acts).numpy()
        X = sc.transform(Hr)
        off_X.append(X)
        D = keys[knn.predict(X)]
        off_D.append(D)
        off.append(jump_stats(D, group, rng))
        order_off.append(ordered_adjacency(D, group, rng2))
        Pr = ridge.predict(X)
        cov_off.append(path_stats(Pr, ARENA)['coverage'])
        seq_off.append(sequenceness(Pr, seed=r)[:3:2])
        roll_cont.append(path_stats(Pr, ARENA)['continuity'])
        roll_move.append(moving_stats(Pr))
    wake_X = [sc.transform(h) for h in Ht]
    order_wake = []
    for X in wake_X:
        D = keys[knn.predict(X)]
        wake_D.append(D)
        wake.append(jump_stats(D, group, rng))
        order_wake.append(ordered_adjacency(D, group, rng2))

    def decode(X):
        pr = knn.predict_proba(X)
        return keys[pr.argmax(1)], pr.max(1)
    p1b = conditioned_excess(decode, off_X, wake_X, group)
    cov_wake = [path_stats(p[:roll_len].astype(float), ARENA)['coverage'] for p in Pt]
    seq_wake = [sequenceness(p[:roll_len].astype(float), seed=i)[0] for i, p in enumerate(Pt)]
    true_wake = path_stats(Pt[0].astype(float), ARENA)['continuity']
    shuf_path = P[rng.permutation(len(P))[:roll_len]].astype(float)
    shuf = path_stats(shuf_path, ARENA)['continuity']
    wake_move, shuf_move = moving_stats(ridge.predict(sc.transform(Ht[0]))), moving_stats(shuf_path)

    def pool(rows, k):
        return float(sum(r[k] for r in rows) / max(sum(r['steps'] for r in rows), 1))
    out = dict(off_partner_rate=pool(off, 'partner_jumps'), off_null_rate=pool(off, 'null_partner_jumps'),
               off_jump_rate=pool(off, 'jumps'), wake_partner_rate=pool(wake, 'partner_jumps'),
               wake_null_rate=pool(wake, 'null_partner_jumps'), wake_jump_rate=pool(wake, 'jumps'),
               aliasing_gap=aliasing_gap(H, P, group), off_continuity=float(np.mean(roll_cont)),
               wake_continuity=true_wake, shuffle_continuity=shuf,
               n_off_steps=int(sum(r['steps'] for r in off)), n_wake_steps=int(sum(r['steps'] for r in wake)))
    out['excess_partner_rate'] = out['off_partner_rate'] - out['wake_partner_rate']
    den = out['wake_continuity'] - out['shuffle_continuity']
    out['replay_index'] = (out['off_continuity'] - out['shuffle_continuity']) / den if den > 0 else np.nan
    out['fold_index'] = 1 - out['aliasing_gap'] if np.isfinite(out['aliasing_gap']) else np.nan
    # exploratory, not registered: the registered continuity scores a path that never moves as 1
    out |= dict(off_move_cont=float(np.mean([m['move_cont'] for m in roll_move])),
                off_coverage=float(np.mean([m['coverage'] for m in roll_move])),
                wake_move_cont=wake_move['move_cont'], wake_coverage=wake_move['coverage'],
                shuffle_move_cont=shuf_move['move_cont'])
    den = out['wake_move_cont'] - out['shuffle_move_cont']
    out['replay_index_moving'] = (out['off_move_cont'] - out['shuffle_move_cont']) / den if den > 0 else np.nan
    # P1b (decoder-ambiguity-conditioned excess) and the P2 order index (20 Nov 2026)
    out |= p1b | dict(order_off=float(np.nanmean(order_off)), order_wake=float(np.nanmean(order_wake)))
    # the P2 measure is order_off itself; order_wake (the same statistic on decoded wake paths) is the decoder's
    # ceiling. Their ratio is unstable where the wake decoder fails (checkpoint 0: order_wake 0.025, ratio -8.6)
    out['order_index'] = out['order_off'] / out['order_wake'] if out['order_wake'] > 0 else np.nan
    # fold-paper readouts: ridge-decoded coverage over the mean of the true wake paths, and sequenceness
    out |= dict(fp_cov_ratio=float(np.mean(cov_off) / np.mean(cov_wake)),
                fp_seq_off=float(np.mean([q[0] for q in seq_off])), fp_seq_rate=float(np.mean([q[1] for q in seq_off])),
                fp_seq_wake=float(np.mean(seq_wake)), raw_actions=bool(raw_actions))
    if return_paths:
        return out, dict(off=off_D, wake=wake_D, wake_true=[p.astype(int) for p in Pt])
    return out


def main(argv=None):
    import torch
    from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint
    from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset   # reads one path at a time
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True, help='checkpoint files')
    ap.add_argument('--data-root', required=True, help='folder holding one trajectory store per condition')
    ap.add_argument('--mode', default=None, help="'translation' for the compartment networks")
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--raw-actions', action='store_true', help='one-hot compass offline (fold-paper audit)')
    ap.add_argument('--p1c', action='store_true', help='P1c (retention along a path) instead of P1/P2')
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f'{out} exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    hb = out.with_suffix('.heartbeat.txt')
    rows, ds = [], {}
    for n, p in enumerate(a.ckpts, 1):
        p = Path(p)
        ck = torch.load(p, map_location='cpu', weights_only=False)
        meta = ck['meta']
        if a.mode == 'translation':
            cond, hd, seed = 'translation', 'full', int(meta.get('seed', p.parent.name.split('_')[-1]))
        else:
            cond, hd, seed = identify(p, meta)
        root = Path(a.data_root) / cond
        if cond not in ds:
            ds[cond] = LazyTrajectoryDataset(str(root))
        model = model_from_checkpoint(ck, torch.device('cpu'))
        step = ck.get('step', meta.get('n_steps'))
        t0 = time.time()
        if a.p1c:
            r = p1c_network(model, ds[cond], group_of(cond, a.mode), hd, seed)
        else:
            r = score_network(model, ds[cond], group_of(cond, a.mode), hd, seed, raw_actions=a.raw_actions)
        rows.append(dict(checkpoint=str(p), condition=cond, hd_mode=hd, seed=seed, step=step, k=meta.get('k')) | r |
                    dict(seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        hb.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} {n}/{len(a.ckpts)} {p}\n")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != 'checkpoint'}, flush=True)
        del model, ck
    with open(out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hb.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} done\n")


if __name__ == '__main__':
    main()
