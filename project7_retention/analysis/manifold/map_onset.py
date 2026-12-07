#!/usr/bin/env python3
"""Ledger section "map onset": does a step-0 position share of the prediction error predict the update at which the map forms?

Stages (run on cpu-angad with python -I, outputs in --out; one writer per file):
  ka     known answers on synthetic data only -> ka.csv (planted onset-estimator curves; three linear-Gaussian families trained
         with the trainer's RMSprop constants: F_share, F_lr, F_scale). No real network is read.
  net    one part of the real networks -> part_<i>.csv: per network the sRSA curve over all stored checkpoints and the step-0
         predictors. No statistic that links onsets to predictors.
  stats  reads ka.csv and every part; refuses to compute real statistics unless every known-answer gate passed; writes
         map_onset.csv (known-answer rows, curve rows, network rows, statistic rows).

Definitions (frozen in the ledger before the net stage).
  sRSA       symmetry_part1.srsa on per-cell means of hidden states (symmetry_part1.collect, 100 held-out paths of 200 steps,
             cells with at least symmetry_part1.MIN_VISITS visits, cell coordinates symmetry_part1.cell_xy).
  onset      first update at which sRSA reaches s0 + 0.5 (s_last - s0), s0 at step 0, s_last at step 80,000;
             init_speed.steps_to_threshold on -sRSA with w = 1 (no smoothing), linear interpolation between the two
             bracketing checkpoints. Gain s_last - s0 < MIN_GAIN: right-censored ("no map"), ranked above every observed onset.
  error      e = prediction - target of the step-0 network, eval mode (no dropout, no noise), fixed start state
             (uniform [0, hidden_init_sigma), torch seed 0), 32 fixed anchors per path, all k + 1 rollout offsets and all
             observation columns, 200 held-out paths; one row per anchor; the row's cell is the position at the anchor.
  PS_t       cross-fitted share of error variance explained by the anchor cell: cell means of e fitted on even paths and scored
             on odd paths and the reverse; 1 - SS(e - mean_other(cell)) / SS(e - mean_other).
  PS_t_inc   cross-fitted R2 gain of least squares on [1, obs_t, act_t, onehot(cell)] over [1, obs_t, act_t] (ridge 1e-3):
             position share beyond the current input.
  PS_g       share of the step-0 gradient on the parameters upstream of the hidden state (W_in and W) carried by the
             position-explained error: g_pos = sum J' (ebar_other(cell) - ebar_other), g_all = sum J' e; PS_g = |g_pos|^2 /
             (|g_pos|^2 + |g_all - g_pos|^2). PS_g_W: the same on W only.
  L0         native loss (mean squared error over all elements) of the step-0 network on the same rows.
  G0         norm of the gradient of L0 on W_in and W. ES0 = sqrt(sum over the two groups of (lr_group |grad_group|)^2): the
             step plain gradient descent would take; under the trainer's RMSprop the step does not scale with it.

Peak memory (largest network k = 20, 147 + 5 inputs): collect 100 x 195 x 500 x 4 B = 39 MB per checkpoint; error rows
6,400 x 21 x 147 x 4 B = 79 MB (float32), about five copies 0.4 GB; regression designs 6,400 x 477 x 8 B = 24 MB; rollout graph of 25 paths
x 32 anchors x 21 offsets x 500 x 4 B x about 10 tensors = 34 MB; torch about 0.5 GB. Bound 1.2 GB (bar 2 GB). ka: arrays below
5 MB plus torch.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '4'

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project5_symmetry.analysis.init_speed import steps_to_threshold  # noqa: E402
from project7_retention.analysis import symmetry_part1 as sp  # noqa: E402

MIN_GAIN = 0.1
N_SRSA, N_PRED, N_ANCH, BATCH = 100, 200, 32, 25
NBOOT, SEED_BOOT = 2000, 1170
R_ = Path('~/symm/results/project7').expanduser()
HR = R_ / 'horizon_rooms_20261125/runs'
G6, G8 = R_ / 'gpu_mirror_61781406/runs', R_ / 'gpu_mirror_61781418/runs'
ARMS = {  # (set, arm k, kind) -> (world tag, run group dir); seeds listed in SEEDS
    ('rooms', 5, 'horizon'): ('rooms_translation', HR / 'k5/cf46df7b93153851'),
    ('rooms', 13, 'horizon'): ('rooms_translation', HR / 'k13/b97153c1b6f7f676'),
    ('rooms', 20, 'horizon'): ('rooms_translation', HR / 'k20/71c43c16ed725c71'),
    ('wall', 1, 'horizon'): ('y3_wall_n1_r1', G6 / 'T_horizon_k1/Y3/a85345680a408fa1'),
    ('wall', 5, 'horizon'): ('y3_wall_n1_r1', G8 / 'T_horizon_k5/Y3/054a9afd6f04de86'),
    ('wall', 20, 'horizon'): ('y3_wall_n1_r1', G6 / 'T_horizon_k20/Y3/9d7be0c16db33acf'),
    ('odour', 1, 'horizon'): ('y3_odour_n1_r1', G6 / 'T_horizon_k1/Y3/dbefd2f39fa577b0'),
    ('odour', 5, 'horizon'): ('y3_odour_n1_r1', G8 / 'T_horizon_k5/Y3/992ea876563cbcb0'),
    ('odour', 20, 'horizon'): ('y3_odour_n1_r1', G6 / 'T_horizon_k20/Y3/175d15848a923a5c'),
    ('wall', 5, 'orig39'): ('y3_wall_n1_r1', None),
    ('odour', 5, 'orig39'): ('y3_odour_n1_r1', None),
}
SEEDS = {'horizon_rooms': range(20, 26), 'horizon': range(20, 23), 'orig39': range(20, 32)}


def networks():
    out = []
    for (st, k, kind), (tag, grp) in ARMS.items():
        seeds = SEEDS['horizon_rooms'] if st == 'rooms' else SEEDS[kind]
        for s in seeds:
            if kind == 'orig39':
                from project7_retention.analysis.manifold import belief_modes_followup as bmf
                d = bmf.run_dir('orig', tag, s)
            else:
                d = grp / f'seed_{s}'
            out.append(dict(set=st, k=k, kind=kind, world=tag, seed=s, run=str(d)))
    return out


def world_of(tag):
    if tag == 'rooms_translation':
        from project7_retention.analysis import retention_l4 as r4
        return r4.heldout_world(tag)[0]
    from project7_retention.analysis.interp import interp
    return interp.world_of(tag)[1]


# ================================================================ shared instruments
def onset(steps, s):
    """(onset, lo, hi, gain, status). status 'obs' or 'nomap' (gain < MIN_GAIN: right-censored)."""
    steps, s = np.asarray(steps, float), np.asarray(s, float)
    g = s[-1] - s[0]
    if not g >= MIN_GAIN:
        return float('nan'), float('nan'), float('nan'), float(g), 'nomap'
    lev = s[0] + 0.5 * g
    t = steps_to_threshold(steps, -s, -lev, w=1)
    i = int(np.flatnonzero(s >= lev)[0])
    return float(t), float(steps[max(i - 1, 0)]), float(steps[i]), float(g), 'obs'


def cross_cell_means(E, cells, half, n_cells):
    """For each row, the mean error of its cell over the other half (other-half grand mean if the cell is absent there)."""
    out = np.empty_like(E)
    gm = np.empty_like(E)
    for h in (True, False):
        src, dst = half == h, half != h
        sums = np.zeros((n_cells, E.shape[1]))
        np.add.at(sums, cells[src], E[src])
        cnt = np.bincount(cells[src], minlength=n_cells)
        g = E[src].mean(0)
        mu = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], g)
        out[dst] = mu[cells[dst]]
        gm[dst] = g
    return out, gm


def ps_target(E, cells, half, n_cells):
    """(PS_t, position-explained error per row): the cross-fitted cell mean minus the other half's grand mean, so the
    common offset of the error (not position-related) stays in the remainder."""
    eb, gm = cross_cell_means(E, cells, half, n_cells)
    ps = float(1 - ((E - eb) ** 2).sum(dtype=np.float64) / ((E - gm) ** 2).sum(dtype=np.float64))
    eb -= gm
    return ps, eb


def ps_target_inc(E, X, cells, half, n_cells, ridge=1e-3):
    """Cross-fitted R2 of [1, X, onehot(cell)] minus that of [1, X]."""
    def r2(Z):
        res = tot = 0.0
        for h in (True, False):
            a, b = half == h, half != h
            Za, Zb = Z[a], Z[b]
            mu, sd = Za.mean(0), Za.std(0) + 1e-9
            Za, Zb = np.c_[np.ones(len(Za)), (Za - mu) / sd], np.c_[np.ones(len(Zb)), (Zb - mu) / sd]
            A = Za.T @ Za + ridge * len(Za) * np.diag(np.r_[0, np.ones(Za.shape[1] - 1)])
            B = np.linalg.solve(A, Za.T @ E[a])
            res += ((E[b] - Zb @ B) ** 2).sum()
            tot += ((E[b] - E[a].mean(0)) ** 2).sum()
        return 1 - res / tot
    oh = np.eye(n_cells)[cells]
    oh = oh[:, oh.sum(0) > 0]
    return float(r2(np.c_[X, oh]) - r2(X))


def grad_shares(g_all, g_pos, groups):
    """PS over the union of `groups` (dict name -> list of names)."""
    out = {}
    for nm, keys in groups.items():
        p = sum(float((g_pos[k] ** 2).sum()) for k in keys)
        r = sum(float(((g_all[k] - g_pos[k]) ** 2).sum()) for k in keys)
        out[nm] = p / (p + r)
    return out


# ================================================================ statistics
def rank_c(x):
    """Ranks with censored (inf) values tied at the top."""
    from scipy.stats import rankdata
    return rankdata(np.where(np.isfinite(x), x, np.inf))


def spear(x, y):
    a, b = rank_c(x), rank_c(y)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def pspear(x, y, z):
    """Partial Spearman of x and y given z: residuals of ranks on rank(z) with intercept, then their correlation."""
    a, b, c = rank_c(x), rank_c(y), rank_c(z)
    if np.ptp(c) == 0:
        return spear(x, y)
    C = np.c_[np.ones(len(c)), c]
    ra = a - C @ np.linalg.lstsq(C, a, rcond=None)[0]
    rb = b - C @ np.linalg.lstsq(C, b, rcond=None)[0]
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(fn, strata, rng, n=NBOOT):
    """Percentile 95% interval of fn(idx) over resamples of rows within each stratum; returns (lo, hi, n_valid)."""
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == u) for u in np.unique(strata)]
    v = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        x = fn(idx)
        if np.isfinite(x):
            v.append(x)
    if len(v) < n // 2:
        return float('nan'), float('nan'), len(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)


# ================================================================ known answers (synthetic)
P_SIDE, DZ, HID, DY, NSTEP, BS, NHELD, LR0 = 6, 20, 32, 24, 3000, 64, 3600, 4e-5


def synth_fixed():
    rng = np.random.default_rng(0)
    P = P_SIDE ** 2
    xy = np.stack(np.meshgrid(np.arange(P_SIDE), np.arange(P_SIDE), indexing='ij'), -1).reshape(-1, 2).astype(float)
    M = np.linalg.qr(rng.standard_normal((P + DZ, P + DZ)))[0]
    B = np.linalg.qr(rng.standard_normal((DY, 2)))[0]
    C = np.linalg.qr(rng.standard_normal((DY, DZ)))[0]
    return dict(P=P, xy=xy, xyc=xy - xy.mean(0), M=M, B=B, C=C)


def synth_batch(fx, a, b, rng, n, cells=None):
    P = fx['P']
    if cells is None:
        cells = rng.integers(P, size=n)
    z = rng.standard_normal((n, DZ))
    x = np.c_[np.eye(P)[cells] * np.sqrt(DZ), z] @ fx['M']
    y = a * fx['xyc'][cells] @ fx['B'].T + b * z @ fx['C'].T + 0.1 * rng.standard_normal((n, DY))
    return x.astype(np.float32), y.astype(np.float32), cells


def synth_member(fx, a, b, lr, seed, steps_ck):
    """Train h = W1 x, y = W2 h with torch RMSprop (trainer alpha and eps, clip 1.0); return sRSA per checkpoint and the
    step-0 predictors computed by the same functions as the real networks."""
    import torch
    from project5_symmetry.training import ensemble as ens
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    W1 = (1e-3 * torch.randn(HID, fx['P'] + DZ)).requires_grad_()
    W2 = (1e-3 * torch.randn(DY, HID)).requires_grad_()
    opt = torch.optim.RMSprop([W1, W2], lr=lr, alpha=ens.RMSPROP_ALPHA, eps=ens.RMSPROP_EPS)
    hrng = np.random.default_rng(10_000 + seed)
    hcells = np.repeat(np.arange(fx['P']), NHELD // fx['P'])
    xh, yh, ch = synth_batch(fx, a, b, hrng, len(hcells), hcells)
    Xh, Yh = torch.from_numpy(xh), torch.from_numpy(yh)
    # step-0 predictors (rows = held-out samples, half = row parity)
    half = np.arange(len(ch)) % 2 == 0
    with torch.no_grad():
        E = (Xh @ W1.T @ W2.T - Yh).double().numpy()
    pst, eb = ps_target(E, ch, half, fx['P'])
    pred = Xh @ W1.T @ W2.T
    ga = torch.autograd.grad((pred * torch.from_numpy(E).float()).sum(), [W1], retain_graph=True)[0]
    gp = torch.autograd.grad((pred * torch.from_numpy(eb).float()).sum(), [W1], retain_graph=True)[0]
    psg = grad_shares({'W1': ga}, {'W1': gp}, {'u': ['W1']})['u']
    L = ((pred - Yh) ** 2).mean()
    g0 = torch.autograd.grad(L, [W1])[0]
    G0 = float(g0.norm())
    row = dict(PS_t=pst, PS_g=psg, L0=float(L), G0=G0, ES0=lr * G0)
    s, t = [], 0
    for st in steps_ck:
        while t < st:
            x, y, _ = synth_batch(fx, a, b, rng, BS)
            loss = ((torch.from_numpy(x) @ W1.T @ W2.T - torch.from_numpy(y)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([W1, W2], 1.0)
            opt.step()
            t += 1
        with torch.no_grad():
            H = (Xh @ W1.T).double().numpy()
        Mn = np.stack([H[ch == c].mean(0) for c in range(fx['P'])])
        s.append(sp.srsa(Mn, fx['xy']))
    return row, s


def stage_ka(out):
    import torch
    torch.set_num_threads(4)
    rows = []
    # (1) onset estimator on planted curves at the real checkpoint grid
    grid = [0, 10, 16, 26, 41, 66, 106, 171, 274, 440, 706, 1133, 1818, 2000, 2918, 4683, 7516, 8000, 12061, 19356, 31063,
            32000, 49850, 80000]
    tstar = np.geomspace(30, 40_000, 8)
    est, inb = [], 0
    for ts in tstar:
        g = np.asarray(grid, float)
        s = 0.05 + 0.6 / (1 + np.exp(-(np.log(np.maximum(g, 1)) - np.log(ts)) / 0.3))
        o, lo, hi, gain, stt = onset(grid, s)
        q = (0.5 * (s[0] + s[-1]) - 0.05) / 0.6                        # sigmoid value at the half-gain level
        tr = float(ts * np.exp(0.3 * np.log(q / (1 - q))))              # analytic crossing of the continuous curve
        ok = lo <= tr <= hi and lo <= o <= hi
        inb += ok
        est.append(o)
        rows.append(dict(kind='ka_curve', family='estimator', member=f'tstar={ts:.1f}', truth=tr, onset=o, lo=lo, hi=hi,
                         status=stt, ok=int(ok)))
    flat = 0.3 + 0.02 * np.sin(np.arange(len(grid)))
    o, lo, hi, gain, stt = onset(grid, flat)
    rows.append(dict(kind='ka_curve', family='estimator', member='flat', onset=o, status=stt, ok=int(stt == 'nomap')))
    rows.append(dict(kind='ka_gate', family='estimator', stat='in_bracket', value=inb, bar='8 of 8',
                     ok=int(inb == len(tstar) and stt == 'nomap')))
    # (2) synthetic linear-Gaussian families
    fx = synth_fixed()
    ck = [0] + sorted(set(int(round(v)) for v in np.geomspace(5, NSTEP, 23)))
    fams = {'F_share': [(a, 1.0, LR0, 100 + i) for i, a in enumerate(np.geomspace(0.25, 2.0, 8))],
            'F_lr': [(0.7, 1.0, lr, 110 + i) for i, lr in enumerate(np.geomspace(1e-5, 8e-5, 8))],
            'F_scale': [(0.7 * c, c, LR0, 120 + i) for i, c in enumerate(np.geomspace(0.25, 4.0, 8))]}
    rng_ps = {}
    for fam, mem in fams.items():
        t0 = time.process_time()
        res = []
        for a, b, lr, seed in mem:
            r, s = synth_member(fx, a, b, lr, seed, ck)
            o, lo, hi, gain, stt = onset(ck, s)
            r.update(onset=o if stt == 'obs' else np.inf, lo=lo, hi=hi, gain=gain, status=stt, s0=s[0], s_last=s[-1])
            res.append(r)
            rows.append(dict(kind='ka_member', family=fam, member=f'a={a:.4g},b={b:.4g},lr={lr:.4g},seed={seed}', **r))
        cpu = time.process_time() - t0
        on = np.array([r['onset'] for r in res])
        st = {p: spear(on, np.array([r[p] for r in res])) for p in ('PS_t', 'PS_g', 'L0', 'ES0')}
        rng_ps[fam] = {p: float(np.ptp([r[p] for r in res])) for p in ('PS_t', 'PS_g')}
        st.update({f'range_{p}': v for p, v in rng_ps[fam].items()})
        nobs = int(np.isfinite(on).sum())
        if fam == 'F_share':
            ok = nobs == len(res) and st['PS_g'] <= -0.8 and st['PS_t'] <= -0.8
            bar = 'all 8 observed; Spearman(onset, PS_g) and (onset, PS_t) <= -0.8'
        elif fam == 'F_lr':
            ok = (nobs == len(res) and st['ES0'] <= -0.8
                  and all(rng_ps['F_lr'][p] <= 0.1 * rng_ps['F_share'][p] for p in ('PS_g', 'PS_t')))
            bar = 'all 8 observed; range of PS_g and PS_t <= 0.1 x their range in F_share; Spearman(onset, ES0) <= -0.8'
        else:
            ok, bar = True, 'diagnostic, no gate'
        rows.append(dict(kind='ka_gate', family=fam, stat=json.dumps({k: round(v, 4) for k, v in st.items()}),
                         value=nobs, bar=bar, ok=int(ok), cpu_s=round(cpu, 1),
                         onset_range=f'{np.nanmin(np.where(np.isfinite(on), on, np.nan)):.1f}-'
                                     f'{np.nanmax(np.where(np.isfinite(on), on, np.nan)):.1f}'))
        print(fam, st, 'observed', nobs, 'cpu', round(cpu, 1), 'ok', ok, flush=True)
    write(out / 'ka.csv', rows)


# ================================================================ real networks
def encode_batch(world, lay, st, ac, lo, batch):
    """The encoding lines of symmetry_part1.collect (repeated inline there, not a function)."""
    from project7_retention.training import bridge
    enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, lo // batch)
    parts = []
    if enc['u8'] is not None:
        parts.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
    if enc['extra'] is not None:
        parts.append(enc['extra'])
    return np.concatenate(parts, -1), enc['act']


def predictors(run, world):
    import torch
    import torch.nn as nn
    from project5_symmetry.experiments import run_round3_train as r3
    from project7_retention.training import bridge
    from project5_symmetry.training import ensemble as ens
    core, cfg = sp.load_network(Path(run), 0)
    for p in core.parameters():
        p.requires_grad_(False)
    core.W.requires_grad_(True)
    core.W_in.requires_grad_(True)
    net = r3.R3Net(core, nn.Linear(core.W.shape[0], 2)).eval()
    lay = bridge.layout(world)
    st, ac = bridge.paths(world, N_PRED, 200, (bridge.HELDOUT_STREAM,))
    pos = world.latents['position'].label
    nC = world.latents['position'].K
    H = core.W.shape[0]
    batches = []
    for lo in range(0, N_PRED, BATCH):
        obs, act = encode_batch(world, lay, st[lo:lo + BATCH], ac[lo:lo + BATCH], lo, BATCH)
        batches.append((lo, torch.from_numpy(obs), torch.from_numpy(act)))
    gen = torch.Generator().manual_seed(0)
    T_k = batches[0][2].shape[1] - core.k
    anch = torch.sort(torch.randperm(T_k, generator=gen)[:N_ANCH]).values
    gs = torch.Generator().manual_seed(0)
    state0 = torch.rand(BATCH, H, generator=gs) * core.rnn.hidden_init_sigma

    def fwd(obs, act):
        b = obs.shape[0]
        pred, target, _ = net(obs, act, anch, state0[:b], torch.tensor([]), torch.tensor([]))
        return pred, target          # (b, k + 1, A, D)

    Es, Xs, cells, rowpath = [], [], [], []
    with torch.no_grad():
        for lo, obs, act in batches:
            pred, target = fwd(obs, act)
            b = obs.shape[0]
            e = (pred - target).permute(0, 2, 1, 3).reshape(b * N_ANCH, -1).numpy()
            Es.append(e)
            a_np = anch.numpy()
            x_obs = obs[:, a_np].reshape(b * N_ANCH, -1).double().numpy()          # current observation at the anchor
            x_act = act[:, a_np].reshape(b * N_ANCH, -1).double().numpy()
            Xs.append(np.c_[x_obs, x_act])
            cells.append(pos[st[lo:lo + b][:, a_np]].reshape(-1))
            rowpath.append(np.repeat(np.arange(lo, lo + b), N_ANCH))
    E, X, cells, rowpath = np.concatenate(Es), np.concatenate(Xs), np.concatenate(cells), np.concatenate(rowpath)
    half = rowpath % 2 == 0
    L0 = float((E.astype(np.float64) ** 2).mean())
    pst, eb = ps_target(E, cells, half, nC)
    pinc = ps_target_inc(E, X, cells, half, nC)
    keys = ('W_in', 'W')
    ga = {k: torch.zeros_like(getattr(core, k)) for k in keys}
    gp = {k: torch.zeros_like(getattr(core, k)) for k in keys}
    D = E.shape[1]
    r0 = 0
    for lo, obs, act in batches:
        b = obs.shape[0]
        pred, _ = fwd(obs, act)
        pr = pred.permute(0, 2, 1, 3).reshape(b * N_ANCH, D)
        sl = slice(r0, r0 + b * N_ANCH)
        r0 += b * N_ANCH
        g1 = torch.autograd.grad((pr * torch.from_numpy(E[sl]).float()).sum(), [core.W_in, core.W], retain_graph=True)
        g2 = torch.autograd.grad((pr * torch.from_numpy(eb[sl]).float()).sum(), [core.W_in, core.W])
        for k, u, v in zip(keys, g1, g2):
            ga[k] += u
            gp[k] += v
    sh = grad_shares(ga, gp, {'PS_g': list(keys), 'PS_g_W': ['W']})
    n_el = E.size
    gn = {k: float((2.0 / n_el) * ga[k].norm()) for k in keys}
    lr_in = ens.GLOBAL_LR * (1.0 / core.W_in.shape[1]) ** 0.5 * (ens.REFERENCE_BATCH_SIZE / cfg['batch_size']) ** 0.5
    lr_h = ens.GLOBAL_LR * (1.0 / H) ** 0.5 * (ens.REFERENCE_BATCH_SIZE / cfg['batch_size']) ** 0.5
    return dict(PS_t=pst, PS_t_inc=pinc, L0=L0, G0=float(np.hypot(gn['W_in'], gn['W'])),
                ES0=float(np.hypot(lr_in * gn['W_in'], lr_h * gn['W'])), lr_W=lr_h, lr_W_in=lr_in,
                cfg_lr_W=cfg['lr'][0], cfg_lr_W_in=cfg['lr'][1], n_rows=int(len(E)), n_cols=int(D), **sh)


def ckpt_steps(run):
    return sorted(int(p.stem.split('_')[1]) for p in Path(run).glob('ckpt_*.pt') if p.stem.split('_')[1].isdigit())


def stage_net(out, part, nparts):
    import torch
    torch.set_num_threads(4)
    nets = networks()[part::nparts]
    rows, worlds = [], {}
    hb = open(out / f'heartbeat_{part}.txt', 'a', buffering=1)
    for nt in nets:
        t0 = time.time()
        w = worlds.setdefault(nt['world'], world_of(nt['world']))
        cfg = json.load(open(Path(nt['run']) / 'config.json'))
        assert cfg['k'] == nt['k'] and cfg['seed'] == nt['seed'] and cfg['spec_hash'] == w.spec_hash()
        steps = ckpt_steps(nt['run'])
        assert steps[0] == 0 and steps[-1] == 80_000, steps
        cxy = sp.cell_xy(w)
        s, vis = [], []
        for stp in steps:
            c = sp.collect(Path(nt['run']), w, n_paths=N_SRSA, step=stp)
            sums, cnt = sp.state_means(w.latents['position'].label[c['states']], c['hidden'], w.latents['position'].K)
            ok = cnt >= sp.MIN_VISITS
            s.append(sp.srsa(sums[ok] / cnt[ok][:, None], cxy[ok]))
            vis.append(int(ok.sum()))
            rows.append(dict(kind='curve', set=nt['set'], k=nt['k'], arm_kind=nt['kind'], seed=nt['seed'], step=stp,
                             srsa=s[-1], cells=vis[-1]))
            del c
        o, lo, hi, gain, stt = onset(steps, s)
        pr = predictors(nt['run'], w)
        rows.append(dict(kind='network', **{kk: nt[kk] for kk in ('set', 'k', 'seed', 'world', 'run')}, arm_kind=nt['kind'],
                         onset=o, lo=lo, hi=hi, gain=gain, status=stt, s0=s[0], s_last=s[-1], n_ckpt=len(steps),
                         min_cells=min(vis), **pr))
        hb.write(f'{time.strftime("%H:%M:%S")} {nt["set"]} k{nt["k"]} {nt["kind"]} s{nt["seed"]} onset {o:.0f} '
                 f'gain {gain:.3f} PS_g {pr["PS_g"]:.4f} {time.time() - t0:.0f}s rss '
                 f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3:.0f} MB\n')
        write(out / f'part_{part}.csv', rows)
    hb.write('DONE\n')


# ================================================================ statistics stage
def stage_stats(out, nparts):
    ka = list(csv.DictReader(open(out / 'ka.csv')))
    gates = [r for r in ka if r['kind'] == 'ka_gate']
    if not all(r['ok'] == '1' for r in gates):
        raise SystemExit('a known-answer gate failed; real statistics are not computed: '
                         + json.dumps([(r['family'], r['ok']) for r in gates]))
    rows = []
    for i in range(nparts):
        rows += list(csv.DictReader(open(out / f'part_{i}.csv')))
    nets = [r for r in rows if r['kind'] == 'network']
    rng = np.random.default_rng(SEED_BOOT)
    stats = []

    def arr(sel, f):
        return np.array([float(r[f]) if not (f == 'onset' and r['status'] == 'nomap') else np.inf for r in sel])

    def add(name, sel, xf, yf, zf=None, strata=None, within=False):
        x, y = arr(sel, xf), arr(sel, yf)
        z = arr(sel, zf) if zf else None
        strata = np.array([r['k'] for r in sel]) if strata is None else np.asarray(strata)
        if within:      # ranks centred within each stratum (holds the arm fixed)
            def f(idx):
                xs, ys = [], []
                for u in np.unique(strata[idx]):
                    j = idx[strata[idx] == u]
                    if len(j) > 1:
                        xs += list(rank_c(x[j]) - rank_c(x[j]).mean()); ys += list(rank_c(y[j]) - rank_c(y[j]).mean())
                xs, ys = np.array(xs), np.array(ys)
                return float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 0 and ys.std() > 0 else float('nan')
        elif z is None:
            def f(idx): return spear(x[idx], y[idx])
        else:
            def f(idx): return pspear(x[idx], y[idx], z[idx])
        v = f(np.arange(len(sel)))
        lo, hi, nv = boot(f, strata, rng)
        stats.append(dict(kind='stat', stat=name, n=len(sel), value=v, lo=lo, hi=hi, n_boot_valid=nv,
                          x=xf, y=yf, given=zf or '', n_censored=int(sum(r['status'] == 'nomap' for r in sel))))

    sets = {'rooms': [r for r in nets if r['set'] == 'rooms'],
            'wall': [r for r in nets if r['set'] == 'wall' and r['arm_kind'] == 'horizon'],
            'odour': [r for r in nets if r['set'] == 'odour' and r['arm_kind'] == 'horizon']}
    for nm, sel in sets.items():
        for p in ('PS_g', 'PS_g_W', 'PS_t', 'PS_t_inc', 'L0', 'G0', 'ES0'):
            add(f'{nm}: onset vs {p}', sel, 'onset', p)
        for z in ('L0', 'G0'):
            add(f'{nm}: onset vs PS_g given {z}', sel, 'onset', 'PS_g', z)
        add(f'{nm}: k vs PS_g', sel, 'k', 'PS_g')
        add(f'{nm}: k vs onset', sel, 'onset', 'k')
        add(f'{nm}: k vs L0', sel, 'k', 'L0')
        add(f'{nm}: onset vs PS_g within arm', sel, 'onset', 'PS_g', within=True)
    for wd in ('wall', 'odour'):
        sel = [r for r in nets if r['set'] == wd and r['arm_kind'] == 'orig39']
        add(f'{wd} section 39 k=5 seeds: onset vs PS_g', sel, 'onset', 'PS_g', strata=np.zeros(len(sel)))
        add(f'{wd} section 39 k=5 seeds: onset vs PS_t', sel, 'onset', 'PS_t', strata=np.zeros(len(sel)))
    for s in stats:
        print(json.dumps(s), flush=True)
    write(out / 'map_onset.csv', ka + rows + stats)


def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('ka', 'net', 'stats', 'list'), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'ka':
        stage_ka(out)
    elif a.stage == 'net':
        stage_net(out, a.part, a.nparts)
    elif a.stage == 'stats':
        stage_stats(out, a.nparts)
    else:
        for n in networks():
            print(n['set'], n['k'], n['kind'], n['seed'], n['run'], Path(n['run'], 'ckpt_0.pt').exists())
    print('peak rss MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3, flush=True)
