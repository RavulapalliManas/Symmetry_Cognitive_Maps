#!/usr/bin/env python3
"""Tint conditions (overfolding.Condition dial 'tint': room-B views + epsilon on a fraction q of steps, iid gate,
pixel noise sigma = 0.05): W, F and silent knowable counts. No training.

DEVIATION from the main-text worth (worth_exact.worth), which is defined for noise-free inputs only:
worth_noisy() is a copy of worth_exact.worth with three changes, all forced by the noise:
  1. Likelihood: the exact key match is replaced by the Gaussian mixture likelihood of the noisy view,
     (1-q) N(x; v_s, sigma^2 I) + q N(x; v_s + eps 1[s in B], sigma^2 I), the likelihood of overfolding.Maze.filter.
  2. Prediction targets: the mean future view v_s + q eps 1[s in B] (the noise and the gate are unpredictable).
  3. Silent step (forgetter applied): twin pair with identical noise-free views and headings, AND gate off.
Validation: with eps = 0 the function must reproduce the baseline W of worth_exact (sigma > 0 changes only the
filter, and the filter is still exact here because noise-free views of distinct states differ by >> sigma).
Lag clock: a gate-on step is an informative input (the input then differs between the rooms; this is the
overfolding.collect rule), plus the stage2 view rule.
Counts: 2,000 paths x 600 steps (training generator) with iid gates. B for the counts comes from Maze.filter on the
noisy inputs, computed only for paths that contain a candidate step (silent, lag > 30).

Peak memory (stated before launch): worth_noisy n = 2000, N = 400: log-likelihood blocks 2000 x 400 x 8 B
= 6.4 MB (x 4), noisy inputs 2000 x 147 x 8 B per step; per-step records 2000 x 200 x 8 B x ~12 = 38 MB;
counts: gates/lags 2000 x 600 x 8 B x 4 = 38 MB. Imports ~0.4 GB. Bound < 1 GB.

usage: pilot_tint.py --part worth|counts --conditions tint_d1_q0.25 ... [--extra-q 0.01 ...] --out CSV
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

import pilot_common as pc
from pilot_common import ce, s2, ofe
from project5_symmetry.analysis import worth_exact as we
from pilot_worth import lref, write

SIGMA = 0.05


def cond_from(name):
    """Grid names, or tint_d{d}_q{q} for any d, q (same formula as overfolding.conditions)."""
    grid = ofe.conditions()
    if name in grid:
        return grid[name]
    d, q = name[len('tint_d'):].split('_q')
    return ofe.Condition(name, 'tint', epsilon=float(d) * .05 / np.sqrt(147), q=float(q), sigma=SIGMA)


def worth_noisy(W, y, tw, S, speed, eps, q, sigma, T, rng, ks=(1, 5)):
    n, N = S.shape[0], W['N']
    kmax = max(ks)
    hcls = ce.hd_class('full', W['states'][:, 2])
    key = W['obs_id'] * 4 + hcls
    V0 = W['obs'].astype(np.float64) / 255.0
    inB = (y == 1)
    Of = V0 + q * eps * inB[:, None]                       # change 2: mean future view
    K, E = we.kernels(W, Of, ks)
    room = y < 2
    sA = np.where(y == 0)[0]; sB = tw[sA]
    keep = key[sA] == key[sB]
    sA, sB = sA[keep], sB[keep]
    silent_state = np.zeros(N, bool); silent_state[sA] = silent_state[sB] = True
    rows = np.arange(n)
    out = {f'Va{k}': np.zeros((n, T)) for k in ks}
    out['B'] = np.empty((n, T)); out['dnorm'] = np.zeros((n, T)); out['gate'] = np.zeros((n, T), bool)
    p_t = np.full(N, 1.0 / N)
    v2 = (V0 ** 2).sum(1); v2s = ((V0 + eps) ** 2).sum(1)
    b = None
    for t in range(T):
        gate = rng.random(n) < q
        out['gate'][:, t] = gate
        x = V0[S[:, t]] + (gate & inB[S[:, t]])[:, None] * eps + rng.normal(0, sigma, (n, V0.shape[1]))
        x2 = (x ** 2).sum(1)[:, None]
        ll0 = -0.5 * (x2 + v2[None] - 2 * x @ V0.T) / sigma ** 2
        ll1 = -0.5 * (x2 + v2s[None] - 2 * x @ (V0 + eps).T) / sigma ** 2
        ll1 = np.where(inB[None], ll1, ll0)
        if q == 0:
            ll = ll0
        elif q == 1:
            ll = ll1
        else:
            ll = np.logaddexp(np.log1p(-q) + ll0, np.log(q) + ll1)
        hmatch = hcls[None, :] == hcls[S[:, t]][:, None]
        ll = np.where(hmatch, ll, -np.inf)                   # change 1: Gaussian likelihood, exact heading
        ll -= ll.max(1, keepdims=True)
        L = np.exp(ll)
        b = (p_t[None, :] if t == 0 else b) * L
        b /= b.sum(1, keepdims=True)
        Ym = np.stack([b[:, y == c].sum(1) for c in range(3)], 1)
        out['B'][:, t] = Ym.max(1)
        sil = room[S[:, t]] & silent_state[S[:, t]] & ~(gate & (eps > 0))   # change 3
        bn = b.copy()
        den = p_t[sA] + p_t[sB]
        wA = np.where(den > 0, p_t[sA] / np.where(den > 0, den, 1), 0.5)
        m = b[sil][:, sA] + b[sil][:, sB]
        tmp = bn[sil]; tmp[:, sA] = m * wA; tmp[:, sB] = m * (1 - wA); bn[sil] = tmp
        d = b - bn
        out['dnorm'][:, t] = np.abs(d).sum(1)
        act = np.where(out['dnorm'][:, t] > 0)[0]
        if act.size:
            qb, qn = b[act], bn[act]
            acc = np.zeros(act.size)
            for j in range(1, kmax + 1):
                lh = hcls[None, :] == hcls[S[act, t + j]][:, None]
                qb = we.step_move(W, qb, speed[act, t + j - 1]) * lh
                qn = we.step_move(W, qn, speed[act, t + j - 1]) * lh
                zb, zn = qb.sum(1, keepdims=True), qn.sum(1, keepdims=True)
                qb, qn = qb / zb, qn / np.where(zn > 0, zn, 1)
                diff = (qb - qn) @ Of
                acc += (diff ** 2).sum(1) / we.NPIX
                if j in ks:
                    out[f'Va{j}'][act, t] = acc / j
        if t < T - 1:
            b = we.step_move(W, b, speed[:, t])
            p_t = W['P'].T @ p_t
    return out


def part_worth(names, outpath):
    L_ref = lref()
    W, y, tw, dist, S, speed = we.real_world('translation', 2000, 200 + max(we.KS), 0)
    rows = []
    for name in names:
        t0 = time.time()
        c = cond_from(name)
        out = worth_noisy(W, y, tw, S, speed, c.epsilon, c.q, c.sigma if c.sigma else SIGMA, 200,
                          np.random.default_rng(5))
        room = y[S[:, :200]] < 2
        post = room & (out['B'] >= 0.99)
        V = out['Va5']; v = V[post]
        rows.append(dict(condition=name, d=c.epsilon * np.sqrt(147) / .05, q=c.q, epsilon=c.epsilon, sigma=SIGMA,
                         n_steps=int(post.sum()), V_mean=float(v.mean()), L_ref=L_ref, W=float(v.mean() / L_ref),
                         F=float((V > we.EPS_NZ)[post].mean()), frac_room_B_ge099=float(post.sum() / room.sum()),
                         seconds=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
        write(outpath, rows)


def part_counts(names, outpath, n=2000, T=600, seed=1):
    base = ce.build_world(ce.make_world_env('translation'))
    y = ce.room_label(base)
    rows = []
    for name in names:
        t0 = time.time()
        c = cond_from(name)
        maze = ofe.Maze(c)
        _, informative = pc.stage2_tables(maze)          # noise-free views: tint is not in Maze.views
        inf_s = np.array([informative[(int(r), int(cc), int(h))] for r, cc, h in maze.states])
        rng = np.random.default_rng(seed)
        actions = rng.choice(4, (n, T), p=maze.probs)
        st = np.empty((n, T + 1), np.int64); st[:, 0] = rng.integers(len(maze.states), size=n)
        for t in range(T):
            st[:, t + 1] = maze.next[st[:, t], actions[:, t]]
        st = st[:, :T]
        gate = np.random.default_rng(seed + 1).random((n, T)) < c.q
        inf = inf_s[st] | (gate & (c.epsilon > 0))
        lag = np.stack([s2.lags(x) for x in inf])
        room = maze.room[st] >= 0
        cand = room & ~inf & (lag > 30)
        n_known = 0
        need = np.flatnonzero(cand.any(1))
        noise_rng = np.random.default_rng(seed + 2)
        for p in need:                                     # exact noisy filter, only where it can matter
            obs = maze.views[st[p]] + (gate[p] & (maze.room[st[p]] == 1))[:, None] * c.epsilon
            obs = obs + noise_rng.normal(0, c.sigma, obs.shape)
            act = np.column_stack([actions[p] == 2, maze.heading_code[st[p]]])
            B = maze.filter(obs, act)
            n_known += int((cand[p] & (B >= 0.99)).sum())
        rows.append(dict(condition=name, q=c.q, d=c.epsilon * np.sqrt(147) / .05, n_paths=n, T=T,
                         n_silent_lag_gt30_anyB=int(cand.sum()), n_silent_knowable_lag_gt30=n_known,
                         n_paths_filtered=int(len(need)), seconds=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
        write(outpath, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('worth', 'counts'), required=True)
    ap.add_argument('--conditions', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    (part_worth if a.part == 'worth' else part_counts)(a.conditions, a.out)


if __name__ == '__main__':
    main()
