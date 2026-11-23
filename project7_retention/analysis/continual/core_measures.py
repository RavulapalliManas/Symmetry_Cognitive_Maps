#!/usr/bin/env python3
"""T_CL_core measures beyond survival (pilot.py): write, hold, overlap (per network), recovery and transfer (from training
logs), and the registered readings H_hold, H5, H6, H7. Frozen by T_CL_core_amendment2.json before any core network is
scored with it. No training.

Common frame (per source, the A network a target started from or shares ckpt_0 with): the A world (Y3.json entry of the
source config), held-out paths (bridge.paths, key (HELDOUT_STREAM,), 400 x 200, random walk), inputs X = [obs, act] as
bridge.encode gives them; states of any network from core._forward_main_trajectory(obs, act, state = h0), h0 = uniform x
hidden_init_sigma from torch.Generator seed 0, eval mode (the frame of weights/erasure.py).
  U        the source's A-end quarter_turn subspace: rows R = repchange.residual_means of the source states (all paths,
           kept classes); U = the top right singular vectors of R reaching ENERGY of its squared norm, at most K_MAX
           (causal_geometry's sidek rule, 0.90 and 16). The full span of R is almost all 500 units, so it cannot be used.
  sense    the world's breaking channel (Y3.json oracle breaking_channels); cue step = a step whose state is informative
           for quarter_turn in that channel (layouts.informative_states), c >= 1. At most MAX_CUES, in path order.
  write    per cue step w = |U^T dF/dx(x_c, h_{c-1}) v_c|, v_c = mean over the state's quarter-turn twins of the channel's
           emission mean minus the state's own, in the channel's input columns (weights/erasure.py input_jvp and
           sense_columns); the network's w = the mean over cue steps.
  hold     chains: a cue step c followed by L >= MIN_CHAIN non-informative steps (L <= MAX_CHAIN, c + L < T); at most
           MAX_CHAINS, in path order. Donor: the network's own state at a cue step of another path whose state is a
           quarter-turn twin of S[c] (twin donor; first in path order) or the same state (same-class control). h_c is
           replaced by the donor state and propagated with the recipient's inputs (weights/donor_patch.py
           propagate_states); r(tau) = <U^T(h'_{c+tau} - h_{c+tau}), U^T Delta> / |U^T Delta|^2, Delta = h_donor - h_c,
           r(0) = 1. A chain with U^T Delta = 0 has no r and is excluded (counted as undefined). T = first tau with
           r < 1/e, linear between tau - 1 and tau; L when never (censored). The network's T = the median over
           twin-donor chains; reported with the censored fraction, the undefined count and the same-class r(1).
  overlap  O = |U^T dW|_F^2 / |dW|_F^2 / (k / 500), dW = [W, W_in](target) - [W, W_in](source), rows = hidden units.
  recovery the training log's pred_loss smoothed by a running mean of SMOOTH logged points (every 40 updates). L_end = the
           mean of the source log's last SMOOTH points; t(log) = first logged step whose smoothed loss <= 1.05 L_end
           (NaN if never); savings = 1 - t(SEQ_A2) / t(source).
  transfer ln of the trapezoid area of the smoothed pred_loss over log10(step) from the first to the last logged step:
           ln AUC(SEQ_B) - ln AUC(FRESH_B); and the first step at which SEQ_B's smoothed loss <= 1.05 x FRESH_B's final
           smoothed loss.
Readings (registered in T_CL_core.json; this module only computes them): H_hold Q = E_hold - E_write with E = ln(CONT /
SEQ); H5 Spearman of world-mean residual survival after O; H6 savings; H7 the AUC log ratio.

Validation (stage validate, before any core network): V0 step-propagated states equal the forward states; V1 a network
against itself gives E_write = E_hold = 0 and O undefined (dW = 0); V2 zeroing the sense columns of W_in gives w = 0;
V3 W = 0 gives T = 1 - 1/e (0.632) in every defined chain; V4 the same-class donor r(1) is reported; synthetic checks of
recovery, transfer and overlap with known answers.

Peak memory: states 400 x 200 x 500 x 4 B = 160 MB per network (two at a time), inputs 400 x 200 x 155 x 4 B = 50 MB,
the residual means (at most 1,300 x 500 x 8 B), chain propagation in batches: under 1.0 GB. 4 threads, nice 19.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

K_MAX, ENERGY = 16, 0.90
MAX_CUES, MIN_CHAIN, MAX_CHAIN, MAX_CHAINS = 2000, 8, 40, 500
SMOOTH = 10
N_PATHS, T = 400, 200
REPO = Path(__file__).resolve().parents[3]


def basis(R, energy=ENERGY, k_max=K_MAX):
    """(H, k) top right singular vectors of R reaching `energy` of its squared norm, at most k_max."""
    _, s, vt = np.linalg.svd(np.asarray(R, np.float64), full_matrices=False)
    c = np.cumsum(s ** 2) / np.sum(s ** 2)
    k = min(int(np.searchsorted(c, energy) + 1), k_max)
    return vt[:k].T


def overlap(sd_src, sd_tgt, U):
    dW = np.concatenate([(sd_tgt[k].double() - sd_src[k].double()).numpy() for k in ('W', 'W_in')], 1)
    n2 = float((dW ** 2).sum())
    if n2 == 0:
        return float('nan')
    return float(((U.T @ dW) ** 2).sum() / n2 / (U.shape[1] / dW.shape[0]))


class Frame:
    """World, paths, inputs, cue steps, chains and donors of one source (module docstring)."""

    def __init__(self, source: Path):
        import torch
        from project7_retention.analysis.audit import repchange as rc
        from project7_retention.analysis.weights import erasure as er
        from project7_retention.pomdp import layouts
        from project7_retention.training import bridge
        self.core_s, self.sd_s, self.cfg = rc.load_core(source, 'final')
        self.world = rc.world_for('Y3', self.cfg, REPO)
        y3 = json.load(open(REPO / 'project7_retention/predictions/Y3.json'))['entries'][self.cfg['world']]
        self.sense = y3['oracle']['breaking_channels'].split(';')[0]
        lay = bridge.layout(self.world)
        st, ac = bridge.paths(self.world, N_PATHS, T, (bridge.HELDOUT_STREAM,))
        enc = bridge.encode(self.world, lay, st, ac, bridge.HELDOUT_STREAM, 0)
        parts = [enc['u8'].astype(np.float32) / np.float32(255)] if enc['u8'] is not None else []
        if enc['extra'] is not None:
            parts.append(enc['extra'].astype(np.float32))
        obs = np.concatenate(parts, -1)[:, :T]
        self.obs_dim = obs.shape[-1]
        self.X = torch.from_numpy(np.concatenate([obs, enc['act'][:, :T].astype(np.float32)], -1))
        self.S = st[:, :T]
        self.cols = er.sense_columns(lay, self.sense)
        ch = self.world.channels[self.sense]
        M = np.asarray(ch.mean() if callable(getattr(ch, 'mean', None)) else ch.P, np.float64).reshape(self.world.N, -1)
        L = self.world.latents['quarter_turn']
        base, lab = np.asarray(L.base), np.asarray(L.label)
        inf = layouts.informative_states(self.world, 'quarter_turn')[self.sense]
        self.inf = inf
        twin_mean = np.zeros_like(M)
        self.twins = {}
        for b in np.unique(base):
            idx = np.flatnonzero(base == b)
            for s in idx:
                tw = idx[lab[idx] != lab[s]]
                self.twins[int(s)] = tw
                twin_mean[s] = M[tw].mean(0) - M[s] if len(tw) else 0.0
        I = inf[self.S]
        I[:, 0] = False
        p, c = np.nonzero(I)
        self.cues = np.stack([p, c], 1)[:MAX_CUES]
        V = np.zeros((len(self.cues), self.X.shape[-1]), np.float32)
        V[:, self.cols] = twin_mean[self.S[self.cues[:, 0], self.cues[:, 1]]]
        self.V = torch.from_numpy(V)
        chains = []
        for i, t0 in zip(p, c):
            n = 0
            while t0 + n + 1 < T and n < MAX_CHAIN and not I[i, t0 + n + 1]:
                n += 1
            if n >= MIN_CHAIN:
                chains.append((int(i), int(t0), n))
        self.chains = chains[:MAX_CHAINS]
        self.cue_by_state = {}
        for i, t0 in zip(p, c):
            self.cue_by_state.setdefault(int(self.S[i, t0]), []).append((int(i), int(t0)))
        self.Hs = self.states(self.core_s)
        cls, g, nc = rc.latent_arrays(self.world, 'quarter_turn', self.S)
        cls = cls.ravel()
        half = np.repeat(np.arange(N_PATHS), T) % 2 == 0
        keep = rc.kept_classes(cls, g, half, nc)
        R = rc.residual_means(self.Hs.reshape(-1, self.Hs.shape[-1]).numpy(), cls, g, keep)
        self.U = basis(R)
        self.Ut = torch.from_numpy(self.U.astype(np.float32))

    def states(self, core):
        import torch
        g = torch.Generator().manual_seed(0)
        h0 = torch.rand(N_PATHS, core.rnn.cell.hidden_size, generator=g) * float(core.rnn.hidden_init_sigma)
        core.eval()
        with torch.no_grad():
            return core._forward_main_trajectory(self.X[..., :self.obs_dim], self.X[..., self.obs_dim:], state=h0)[:, :T]

    def donor(self, i, s, same):
        cands = [s] if same else list(self.twins.get(s, []))
        for s2 in cands:
            for (i2, t2) in self.cue_by_state.get(int(s2), ()):
                if i2 != i:
                    return i2, t2
        return None

    def measure(self, core, zero_W=False):
        """write, hold and overlap of `core` in this frame. zero_W: validation V3 only."""
        import torch
        from project7_retention.analysis import causal_geometry as cg
        from project7_retention.analysis.weights import erasure as er
        from project7_retention.analysis.weights.donor_patch import propagate_states
        if zero_W:
            with torch.no_grad():
                core.rnn.cell.weight_hh.zero_()
        step, _ = cg.prnn_functions(core)
        Hn = self.states(core)
        ci, cc = self.cues[:, 0], self.cues[:, 1]
        out = dict(n_cues=int(len(ci)), n_chains=len(self.chains), k=int(self.U.shape[1]), sense=self.sense)
        if len(ci):
            J = er.input_jvp(step, self.X[ci, cc], Hn[ci, cc - 1], self.V)
            out['write'] = float((J @ self.Ut).norm(dim=1).mean())
        # V0: one-step propagation equals the forward states
        if len(ci):
            with torch.no_grad():
                h1 = step(self.X[ci, cc], Hn[ci, cc - 1])
            out['v0_max_abs'] = float((h1 - Hn[ci, cc]).abs().max())
        res = {}
        for cond in ('twin', 'same'):
            rows, hst, anc, Ls = [], [], [], []
            for (i, c, L) in self.chains:
                d = self.donor(i, int(self.S[i, c]), cond == 'same')
                if d is None:
                    continue
                rows.append((i, c)); hst.append(Hn[d[0], d[1]]); Ls.append(L)
                anc.append([(len(anc) * MAX_CHAIN + tau, c + tau) for tau in range(1, L + 1)])
            if not rows:
                res[cond] = dict(n=0)
                continue
            start = np.array(rows)
            hs = torch.stack(hst)
            got = propagate_states(step, Hn, self.X, start, hs.clone(), anc)
            Ts, r1, Lk, undefined = [], [], [], 0
            for g, (i, c) in enumerate(rows):
                dU = (hs[g] - Hn[i, c]) @ self.Ut
                den = float(dU @ dU)
                if not den > 0:                  # donor and recipient equal inside U: r undefined, chain excluded
                    undefined += 1
                    continue
                r = [1.0]
                for tau in range(1, Ls[g] + 1):
                    _, hp = got[g * MAX_CHAIN + tau]
                    r.append(float(((hp - Hn[i, c + tau]) @ self.Ut) @ dU) / den)
                r1.append(r[1])
                Lk.append(Ls[g])
                Tg = float(Ls[g])
                for tau in range(1, len(r)):
                    if r[tau] < 1 / math.e:
                        a, b = r[tau - 1], r[tau]
                        Tg = tau - 1 + (a - 1 / math.e) / (a - b) if a != b else float(tau)
                        break
                Ts.append(Tg)
            Ts = np.array(Ts)
            res[cond] = dict(n=len(Ts), undefined=undefined, T_median=float(np.median(Ts)) if len(Ts) else float('nan'),
                             censored=float(np.mean(Ts >= np.array(Lk))) if len(Ts) else float('nan'),
                             r1_median=float(np.median(r1)) if len(r1) else float('nan'),
                             T_all_floor=bool(len(Ts) and np.all(np.abs(Ts - (1 - 1 / math.e)) < 1e-6)))
        out['hold'] = res['twin'].get('T_median', float('nan'))
        out['hold_detail'] = res
        return out


def smoothed(log):
    s, y = np.asarray(log['steps'], float), np.asarray(log['pred_loss'], float)
    k = np.ones(SMOOTH) / SMOOTH
    return s[SMOOTH - 1:], np.convolve(y, k, mode='valid')


def first_below(steps, y, level):
    i = np.flatnonzero(y <= level)
    return float(steps[i[0]]) if len(i) else float('nan')


def recovery(src_log, a2_log):
    _, ys = smoothed(src_log)
    L_end = float(np.mean(np.asarray(src_log['pred_loss'], float)[-SMOOTH:]))
    t_a = first_below(*smoothed(src_log), 1.05 * L_end)
    t_a2 = first_below(*smoothed(a2_log), 1.05 * L_end)
    return dict(L_end=L_end, t_A=t_a, t_A2=t_a2, savings=1 - t_a2 / t_a if t_a and np.isfinite(t_a) else float('nan'))


def auc_log(log):
    s, y = smoothed(log)
    x = np.log10(s)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def transfer(seq_log, fresh_log):
    fs, fy = smoothed(fresh_log)
    return dict(ln_auc_ratio=math.log(auc_log(seq_log) / auc_log(fresh_log)),
                t_to_fresh_final=first_below(*smoothed(seq_log), 1.05 * float(fy[-1])))


def synthetic_checks():
    """Known-answer checks of basis, overlap, recovery and transfer."""
    import torch
    rng = np.random.default_rng(0)
    out = {}
    R = rng.normal(size=(200, 3)) @ rng.normal(size=(3, 500))
    U = basis(R)
    out['basis_rank3'] = int(U.shape[1])
    W0 = {'W': torch.zeros(500, 500, dtype=torch.float64), 'W_in': torch.zeros(500, 150, dtype=torch.float64)}
    Win = {'W': torch.from_numpy(U @ rng.normal(size=(U.shape[1], 500))), 'W_in': torch.from_numpy(U @ rng.normal(size=(U.shape[1], 150)))}
    Wr = {'W': torch.from_numpy(rng.normal(size=(500, 500))), 'W_in': torch.from_numpy(rng.normal(size=(500, 150)))}
    out['overlap_inside'] = overlap(W0, Win, U)          # expect 500 / k
    out['overlap_random'] = overlap(W0, Wr, U)           # expect about 1
    steps = list(range(40, 80001, 40))
    mk = lambda tau, lo: dict(steps=steps, pred_loss=[lo + math.exp(-s / tau) for s in steps])
    src, a2 = mk(8000, 0.1), mk(2000, 0.1)
    rec = recovery(src, a2)
    out['recovery_savings'] = rec['savings']             # expect 1 - 2000/8000 = 0.75 up to the log grid and smoothing
    out['transfer_equal'] = transfer(src, src)['ln_auc_ratio']   # expect 0
    out['transfer_faster'] = transfer(a2, src)['ln_auc_ratio']   # expect < 0
    out['pass'] = bool(out['basis_rank3'] == 3 and abs(out['overlap_inside'] - 500 / 3) < 1e-6
                       and abs(out['overlap_random'] - 1) < 0.05 and abs(out['recovery_savings'] - 0.75) < 0.03
                       and out['transfer_equal'] == 0 and out['transfer_faster'] < 0)
    return out


def stage_validate(a):
    from project7_retention.analysis.audit import repchange as rc
    res = dict(synthetic=synthetic_checks(), networks=[])
    for s in a.sources:
        t0 = time.time()
        f = Frame(Path(s))
        same = f.measure(rc.load_core(Path(s), 'final')[0])
        core2, sd2, _ = rc.load_core(Path(s), 'final')
        import torch
        with torch.no_grad():
            core2.rnn.cell.weight_ih[:, f.cols] = 0.0
        zero_write = f.measure(core2)
        zero_hold = f.measure(rc.load_core(Path(s), 'final')[0], zero_W=True)
        row = dict(source=s, world=f.cfg['world'], seed=f.cfg['seed'], sense=f.sense, k=same['k'], n_cues=same['n_cues'],
                   n_chains=same['n_chains'], v0_max_abs=same.get('v0_max_abs'), write=same.get('write'), hold=same['hold'],
                   hold_detail=same['hold_detail'], E_write_self=0.0 if same.get('write') else None,
                   zero_write=zero_write.get('write'), zero_W_hold=zero_hold['hold'],
                   zero_W_detail=zero_hold['hold_detail'], overlap_self=overlap(f.sd_s, f.sd_s, f.U),
                   seconds=round(time.time() - t0, 1), peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        row['pass_v0'] = row['v0_max_abs'] is not None and row['v0_max_abs'] < 1e-4
        row['pass_v2'] = row['zero_write'] is not None and row['zero_write'] < 1e-6
        zt = zero_hold['hold_detail']['twin']
        row['pass_v3'] = bool(zt.get('n', 0) == 0 or zt['T_all_floor'])
        print(json.dumps({k: v for k, v in row.items() if k not in ('hold_detail', 'zero_W_detail')}), flush=True)
        res['networks'].append(row)
    with open(a.out, 'x') as fo:
        json.dump(res, fo, indent=1)


def stage_measure(a):
    """PAIRS: [{arm, world, seed, source, target}]; one JSON line per target (arm 'source' = the source itself)."""
    from project7_retention.analysis.audit import repchange as rc
    pairs = json.load(open(a.pairs))
    done = {(r['arm'], r['world'], r['seed']) for r in map(json.loads, open(a.out))} if Path(a.out).exists() else set()
    frames = {}
    for p in pairs:
        key = (p['arm'], p['world'], int(p['seed']))
        if key in done:
            continue
        if p['source'] not in frames:
            frames.clear()
            frames[p['source']] = Frame(Path(p['source']))
        f = frames[p['source']]
        core, sd, cfg = rc.load_core(Path(p['target']), 'final')
        m = f.measure(core)
        m.update(arm=p['arm'], world=p['world'], seed=int(p['seed']), source=p['source'], target=p['target'],
                 overlap=overlap(f.sd_s, sd, f.U), peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        with open(a.out, 'a') as fo:
            fo.write(json.dumps(m) + '\n')


# ================================================================ registered readings (T_CL_core.json predictions)
NEW = ['y3_floor_n1_r2', 'y3_floor_n2_r1', 'y3_floor_n2_r2', 'y3_odour_n1_r1', 'y3_vision_C1']
PILOT_W = ['y3_floor_n1_r1', 'y3_wall_n1_r1']
INPUT_GIVEN = ['y3_floor_n1_r1', 'y3_floor_n1_r2', 'y3_floor_n2_r1', 'y3_floor_n2_r2', 'y3_vision_C1']
MEMORY = ['y3_wall_n1_r1', 'y3_odour_n1_r1']
CHANNEL_ENERGY = {'y3_floor_n1_r1': 0.4052, 'y3_floor_n1_r2': 0.6018, 'y3_floor_n2_r1': 0.4750, 'y3_floor_n2_r2': 0.6193,
                  'y3_wall_n1_r1': 0.5267, 'y3_odour_n1_r1': 0.07477}      # T_CL_core known_at_writing; vision_C1 out


def t_ci(v, level=0.95):
    from scipy import stats
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    n = len(v)
    if n < 2:
        return dict(n=n, mean=float(v.mean()) if n else float('nan'), lo=float('nan'), hi=float('nan'), p_gt0=float('nan'))
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(n)
    h = se * stats.t.ppf(0.5 + level / 2, n - 1)
    return dict(n=n, mean=float(m), lo=float(m - h), hi=float(m + h), p_gt0=float(stats.t.sf(m / se, n - 1)) if se > 0 else float('nan'))


def welch(a, b, level=0.95):
    from scipy import stats
    a = np.asarray([x for x in a if np.isfinite(x)], float); b = np.asarray([x for x in b if np.isfinite(x)], float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d, se = a.mean() - b.mean(), math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = se * stats.t.ppf(0.5 + level / 2, df)
    return dict(n_a=len(a), n_b=len(b), diff=float(d), lo=float(d - h), hi=float(d + h), df=float(df),
                p_gt0=float(stats.t.sf(d / se, df)))


def spearman_exact(x, y):
    """Spearman rho and the exact one-sided p (rho >= observed) over all orderings of y."""
    from itertools import permutations
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    def rho(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))
    r0 = rho(rx, ry)
    perm = [rho(rx, np.array(p)) for p in permutations(ry)]
    return dict(n=len(x), rho=r0, p_one_sided=float(np.mean(np.array(perm) >= r0 - 1e-12)))


def stage_aggregate(a):
    surv = {}
    for f, rename in ((a.survival, {}), (a.pilot_survival, {'A_to_A': 'CONT_A', 'A_to_B': 'SEQ_B'})):
        for r in map(json.loads, open(f)):
            arm = rename.get(r['arm'], r['arm'])
            surv[(arm, r['world'], int(r['seed']))] = r
    S = lambda arm, w, s: (surv[(arm, w, s)]['S'] if (arm, w, s) in surv and surv[(arm, w, s)]['eligible'] else float('nan'))
    seeds = range(20, 25)
    out = {}
    # H1, H2: 25 new-world sources
    out['H1'] = t_ci([S('CONT_A', w, s) - S('SEQ_B', w, s) for w in NEW for s in seeds])
    out['H2'] = t_ci([S('INT_AB', w, s) - S('SEQ_B', w, s) for w in NEW for s in seeds])
    out['H2_refit_secondary'] = t_ci([surv[('INT_AB', w, s)]['acc_refit_tgt'] - surv[('SEQ_B', w, s)]['acc_refit_tgt']
                                      for w in NEW for s in seeds])
    # H3: input-given new worlds minus odour, SEQ_B
    out['H3'] = welch([S('SEQ_B', w, s) for w in ['y3_floor_n1_r2', 'y3_floor_n2_r1', 'y3_floor_n2_r2', 'y3_vision_C1'] for s in seeds],
                      [S('SEQ_B', 'y3_odour_n1_r1', s) for s in seeds])
    # H4: [FRZ_W - FRZ_Win] memory-held minus input-given, 7 worlds
    fz = lambda w, s: S('FRZ_W_B', w, s) - S('FRZ_Win_B', w, s)
    out['H4'] = welch([fz(w, s) for w in MEMORY for s in seeds], [fz(w, s) for w in INPUT_GIVEN for s in seeds])
    ps = {k: out[k]['p_gt0'] for k in ('H1', 'H2', 'H3', 'H4')}
    order = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        adj[k] = run
    for k in ps:
        out[k]['p_holm'] = adj[k]
        out[k]['verdict'] = 'supported' if adj[k] <= 0.05 else ('contradicted' if out[k].get('hi', out[k].get('hi')) < 0 else 'not supported')
    out['per_world_D'] = {w: t_ci([S('CONT_A', w, s) - S('SEQ_B', w, s) for s in seeds]) for w in NEW + PILOT_W}
    out['H1_7world_secondary'] = t_ci([S('CONT_A', w, s) - S('SEQ_B', w, s) for w in NEW + PILOT_W for s in seeds])
    # measure rows (write, hold, overlap)
    rows = {}
    for r in map(json.loads, open(a.rows)):
        rows[(r['arm'], r['world'], int(r['seed']))] = r
    # H5: residual survival after overlap, SEQ_B, 7 worlds
    xs, ys, ws = [], [], []
    for w in NEW + PILOT_W:
        for s in seeds:
            o, sv = rows.get(('SEQ_B', w, s), {}).get('overlap', float('nan')), S('SEQ_B', w, s)
            if np.isfinite(o) and np.isfinite(sv):
                xs.append(o); ys.append(sv); ws.append(w)
    X = np.c_[np.ones(len(xs)), xs]
    beta = np.linalg.lstsq(X, np.array(ys), rcond=None)[0]
    resid = np.array(ys) - X @ beta
    wm = {w: float(np.mean(resid[np.array(ws) == w])) for w in sorted(set(ws))}
    y3 = json.load(open(REPO / 'project7_retention/predictions/Y3.json'))['entries']
    out['H5'] = dict(n_networks=len(xs), slope_on_O=float(beta[1]), world_mean_residual=wm,
                     channel_energy=spearman_exact([CHANNEL_ENERGY[w] for w in wm if w in CHANNEL_ENERGY],
                                                   [wm[w] for w in wm if w in CHANNEL_ENERGY]),
                     V5=spearman_exact([y3[w]['oracle']['V5'] for w in wm], [wm[w] for w in wm]),
                     bound=spearman_exact([y3[w]['oracle']['bound'] for w in wm], [wm[w] for w in wm]))
    # H_hold: wall and odour, CONT_A against SEQ_B
    Ew, Eh, Q, excl = [], [], [], []
    for w in MEMORY:
        for s in seeds:
            c, q = rows.get(('CONT_A', w, s)), rows.get(('SEQ_B', w, s))
            if not c or not q or c['hold_detail']['twin'].get('n', 0) < 50 or q['hold_detail']['twin'].get('n', 0) < 50:
                excl.append(f'{w}:{s}'); continue
            ew, eh = math.log(c['write'] / q['write']), math.log(c['hold'] / q['hold'])
            Ew.append(ew); Eh.append(eh); Q.append(eh - ew)
    hq, he, hw = t_ci(Q), t_ci(Eh), t_ci(Ew)
    verdict = ('hold' if hq['lo'] > 0 and he['lo'] > 0 else 'write' if hq['hi'] < 0 and hw['lo'] > 0 else 'not separated')
    out['H_hold'] = dict(Q=hq, E_hold=he, E_write=hw, excluded=excl, verdict=verdict)
    out['H_hold_secondary'] = {arm: dict(E_hold=t_ci([math.log(rows[('CONT_A', w, s)]['hold'] / rows[(arm, w, s)]['hold'])
                                                       for w in MEMORY for s in seeds]),
                                         E_write=t_ci([math.log(rows[('CONT_A', w, s)]['write'] / rows[(arm, w, s)]['write'])
                                                       for w in MEMORY for s in seeds]))
                               for arm in ('FRZ_W_B', 'FRZ_Win_B')}
    out['E_write_input_given_secondary'] = t_ci([math.log(rows[('CONT_A', w, s)]['write'] / rows[('SEQ_B', w, s)]['write'])
                                                 for w in INPUT_GIVEN for s in seeds if ('CONT_A', w, s) in rows])
    # H6, H7 from training logs
    tgt = {}
    for f in (a.pairs, a.pilot_pairs):
        for p in json.load(open(f)):
            arm = {'A_to_A': 'CONT_A', 'A_to_B': 'SEQ_B'}.get(p['arm'], p['arm'])
            tgt[(arm, p['world'], int(p['seed']))] = p
    log = lambda run: json.load(open(Path(run) / 'training_log.json'))
    rec = {f'{w}:{s}': recovery(log(tgt[('SEQ_A2', w, s)]['source']), log(tgt[('SEQ_A2', w, s)]['target']))
           for w in NEW + PILOT_W for s in seeds}
    out['H6'] = dict(savings=t_ci([rec[f'{w}:{s}']['savings'] for w in NEW for s in seeds]),
                     savings_7world_secondary=t_ci([v['savings'] for v in rec.values()]), per_source=rec)
    tr = {f'{w}:{s}': transfer(log(tgt[('SEQ_B', w, s)]['target']), log(tgt[('FRESH_B', w, s)]['target']))
          for w in NEW + PILOT_W for s in seeds}
    h7 = t_ci([v['ln_auc_ratio'] for v in tr.values()])
    out['H7'] = dict(ln_auc_ratio=h7, verdict='supported' if h7['hi'] < 0 else 'not supported', per_source=tr)
    out['H6']['verdict'] = 'supported' if out['H6']['savings']['lo'] > 0 else 'not supported'
    out['survival_by_arm'] = {arm: {w: t_ci([S(arm, w, s) for s in seeds]) for w in NEW + PILOT_W}
                              for arm in ('SEQ_B', 'CONT_A', 'SEQ_A2', 'FRZ_Win_B', 'FRZ_W_B', 'S1_B', 'INT_AB', 'FRESH_B')}
    out['S1_vs_SEQ_B'] = t_ci([S('SEQ_B', w, s) - S('S1_B', w, s) for w in NEW + PILOT_W for s in seeds])
    with open(a.out, 'x') as fo:
        json.dump(out, fo, indent=1)
    print(json.dumps({k: out[k] for k in ('H1', 'H2', 'H3', 'H4', 'H_hold')}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    v = sub.add_parser('validate'); v.add_argument('--sources', nargs='+', required=True); v.add_argument('--out', required=True)
    m = sub.add_parser('measure'); m.add_argument('--pairs', required=True); m.add_argument('--out', required=True)
    g = sub.add_parser('aggregate')
    for k in ('--survival', '--pilot-survival', '--rows', '--pairs', '--pilot-pairs', '--out'):
        g.add_argument(k, required=True)
    a = ap.parse_args(argv)
    dict(validate=stage_validate, measure=stage_measure, aggregate=stage_aggregate)[a.stage](a)


if __name__ == '__main__':
    main()
