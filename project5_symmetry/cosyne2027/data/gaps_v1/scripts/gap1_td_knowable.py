#!/usr/bin/env python3
"""GAP 1: TD value readout on frozen Round 3 networks, cross-room AUC split by knowability of the room.

Readout, training, zones, episodes and evaluation schedule are c2_td_discrimination.py, imported UNCHANGED where
possible (zones, trajectories, GOAL, GAMMA, ALPHA0, CRIT, EARLY): linear TD(0) on standardized hidden states
(scaler fit on the first 200 training paths), gamma 0.9, step 0.1 / n_features, reward 1 in the 3x3 goal zone of
room A (local rows 0-2, cols 3-5); 1,000 training paths presented once each; 200 held-out evaluation paths;
evaluations at episodes 1, 2, 3, 5, 8, 12, 18 and every 25. Paths: trajectories(ds, 1200, seed=1000+seed).

New here: every evaluation state carries
  B    the exact ideal-observer ceiling, max(P(A), P(B)) / (P(A) + P(B)) given the input history, from
       ceiling_exact.run_filter(signal 'full'), exactly as stage2_retention.batch_ceiling computes it.
  lag  steps since the last informative input, stage2_retention.render_table + lags (Definition 5):
       informative = the paired state is impassable, or the rendered views differ, or the heading differs.
knowable = B >= 0.99 (stage2_retention's eligibility threshold); unknowable = B < 0.99.
Cross AUC (goal zone A vs partner zone B) is reported on all / knowable / unknowable evaluation states, both
unstratified (c2's 'cross') and stratified by local cell (c2's dwell analysis: per goal-zone cell, A states vs
B states, >= 3 each, count-weighted mean). Knowable AUC is also binned by lag (4-10, 11-20, >20).
Value transfer on knowable steps: ratio = mean V(B zone) / mean V(A zone); leak = c2's definition
(V_Bzone - V_farA) / (V_Azone - V_farA), with far-A states also restricted to the same split.
The TD readout itself is trained on all steps of the training paths, exactly as in c2.

Deviations from c2: (1) LazyTrajectoryDataset (same files, same order, same tensors) on ~/symm/data/<meta store>;
(2) torch.manual_seed(seed) before the forward pass, so the random initial hidden state is reproducible;
(3) hidden states, positions, B and lag are truncated to n = min(len(h), len(pos), len(act)) per path.

--selftest: ground truth through the same pipeline on seed 20's paths, no network: noisy folded place code
(must give 0.5 everywhere), the same plus a room-B offset present ONLY on knowable steps (knowable AUC must reach
criterion, unknowable must stay near 0.5), unfolded place code (all splits must reach), raw views (memoryless).

Peak memory: 1,200 paths x 200 steps x 500 units x 4 bytes = 480 MB hidden states; standardized eval copy
200 x 200 x 500 x 8 = 160 MB; per-path model forward growth ~0.35 MB/path (stage2_retention note) = 420 MB;
exact filter on 200 paths: posteriors 200 x 200 x 3 x 8 = 1 MB plus beliefs ~200 x 1,600 x 8 = 2.6 MB per step;
~400 MB torch/sklearn baseline. Bound ~1.6 GB per process; one checkpoint per process.
"""
from __future__ import annotations

import argparse
import csv
import resource
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from project5_symmetry.analysis.c2_td_discrimination import (ALPHA0, CRIT, EARLY, GAMMA, trajectories,  # noqa: E402
                                                              zones)
from project5_symmetry.analysis.ceiling_exact import build_world, make_world_env, room_label, run_filter  # noqa: E402
from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset  # noqa: E402
from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.srsa_reference import place_code  # noqa: E402
from project5_symmetry.analysis.stage2_retention import lags, render_table  # noqa: E402
from project5_symmetry.environments.compartment_arenas import A0  # noqa: E402

DATA = Path.home() / 'symm/data'
KNOW = 0.99
LAGBINS = ((0, 3), (4, 10), (11, 20), (21, 10 ** 6))
SPLITS = ('all', 'know', 'unk')


@torch.no_grad()
def hidden(model, trajs, seed):
    """c2_td_discrimination.hidden (lesion_p = 0), seeded."""
    torch.manual_seed(seed)
    out = []
    for obs, act, pos, _ in trajs:
        _, h, _ = model(obs.unsqueeze(0), act.unsqueeze(0))
        h = h.squeeze(0).numpy()
        if h.ndim == 3:
            h = h[0]
        out.append(h.astype(np.float32))
    return out


def ceiling_and_lag(trajs, mode, n_list):
    """B and lag per step of each path (first n steps), plus a stored-vs-rendered view check."""
    views, informative = render_table(mode, 0.0)
    w = build_world(make_world_env(mode))
    yroom = room_label(w)
    Bs, Ls, mism = [], [], 0
    for (obs, act, pos, hd), n in zip(trajs, n_list):
        p, h = pos.numpy().astype(int)[:n], hd.numpy().astype(int)[:n]
        st = [(int(rc[1]), int(rc[0]), int(x)) for rc, x in zip(p, h)]
        mism += int((np.abs(np.stack([views[s] for s in st]) - obs.numpy()[:n]).max(1) > 0).sum())
        Ls.append(lags(np.array([informative[s] for s in st])))
        S = np.array([[w['index'][(int(c), int(r), int(x))] for (c, r), x in zip(p, h)]])
        res, _ = run_filter(w, S, act.numpy()[:n, 0].astype(np.int8)[None], 'full', {'room': (yroom, 3, None)})
        post = res['room_post'][0]
        ab = post[:, 0] + post[:, 1]
        Bs.append(np.where(ab > 0, np.maximum(post[:, 0], post[:, 1]) / np.where(ab > 0, ab, 1), np.nan))
    if mism:
        raise SystemExit(f'rendered views differ from stored views at {mism} steps')
    return Bs, Ls


def auc_un(V, a, b):
    if a.sum() < 1 or b.sum() < 1:
        return np.nan
    return roc_auc_score(np.r_[np.ones(a.sum()), np.zeros(b.sum())], np.r_[V[a], V[b]])


def auc_strat(V, a, b, cell):
    aucs, ns = [], []
    for c in np.unique(cell[a | b]):
        ac, bc = a & (cell == c), b & (cell == c)
        if ac.sum() >= 3 and bc.sum() >= 3:
            aucs.append(auc_un(V, ac, bc)); ns.append(ac.sum() + bc.sum())
    return (float(np.average(aucs, weights=ns)) if aucs else np.nan), int(sum(ns))


def td_split(train, ev, Bev, Lev, mode, max_eps):
    """c2 td_curve with every evaluation also computed on knowable / unknowable states."""
    sc = StandardScaler().fit(np.concatenate([h for h, _ in train[:200]], 0))
    Hev = sc.transform(np.concatenate([h for h, _ in ev], 0))
    P = np.concatenate([p for _, p in ev], 0)
    _, gA, gB, farA = zones(P, mode)
    B, L = np.concatenate(Bev), np.concatenate(Lev)
    m = {'all': np.ones(len(B), bool), 'know': B >= KNOW, 'unk': B < KNOW}
    loc = label_rooms(P, mode)[1]
    cell = loc[:, 0] * 100 + loc[:, 1]
    w = np.zeros(Hev.shape[1]); alpha = ALPHA0 / Hev.shape[1]
    curve = []
    for ep, (h, p) in enumerate(train[:max_eps], 1):
        X = sc.transform(h)
        r = zones(p, mode)[1].astype(float)
        for t in range(len(X) - 1):
            w += alpha * (r[t] + GAMMA * X[t + 1] @ w - X[t] @ w) * X[t]
        if ep in EARLY or ep % 25 == 0:
            V = Hev @ w
            row = dict(episodes=ep)
            for s in SPLITS:
                row[f'auc_cross_{s}'] = auc_un(V, gA & m[s], gB & m[s])
                row[f'auc_cross_strat_{s}'] = auc_strat(V, gA & m[s], gB & m[s], cell)[0]
                row[f'auc_within_{s}'] = auc_un(V, gA & m[s], farA & m[s])
            curve.append(row)
    V = Hev @ w
    summ = dict(n_eval_states=len(B), n_room_eval=int((label_rooms(P, mode)[0] >= 0).sum()),
                frac_room_know=float((m['know'] & (label_rooms(P, mode)[0] >= 0)).sum()
                                     / max((label_rooms(P, mode)[0] >= 0).sum(), 1)),
                know_vs_lag_agree=float(np.mean((B >= KNOW) == (L >= 0))),
                know_vs_lag_agree_room=float(np.mean(((B >= KNOW) == (L >= 0))[label_rooms(P, mode)[0] >= 0])),
                min_lag_room_know=int(L[m['know'] & (label_rooms(P, mode)[0] >= 0)].min()))
    for s in SPLITS:
        summ[f'n_goalA_{s}'], summ[f'n_partnerB_{s}'] = int((gA & m[s]).sum()), int((gB & m[s]).sum())
        summ[f'n_farA_{s}'] = int((farA & m[s]).sum())
        for k in ('auc_cross', 'auc_cross_strat', 'auc_within'):
            summ[f'{k}_{s}_final'] = curve[-1][f'{k}_{s}']
            summ[f'eps_to_crit_{k}_{s}'] = next((c['episodes'] for c in curve if c[f'{k}_{s}'] >= CRIT), None)
        summ[f'n_strat_{s}'] = auc_strat(V, gA & m[s], gB & m[s], cell)[1]
        va, vb, vf = V[gA & m[s]].mean(), V[gB & m[s]].mean(), V[farA & m[s]].mean()
        summ[f'VA_{s}'], summ[f'VB_{s}'], summ[f'VfarA_{s}'] = float(va), float(vb), float(vf)
        summ[f'ratio_VB_VA_{s}'] = float(vb / va) if abs(va) > 1e-12 else np.nan
        summ[f'leak_{s}'] = float((vb - vf) / (va - vf)) if abs(va - vf) > 1e-12 else np.nan
    for lo, hi in LAGBINS:
        k = f'lag_{lo}_{min(hi, 999)}'
        sel = m['know'] & (L >= lo) & (L <= hi)
        summ[f'n_goalA_{k}'], summ[f'n_partnerB_{k}'] = int((gA & sel).sum()), int((gB & sel).sum())
        summ[f'auc_cross_{k}'] = auc_un(V, gA & sel, gB & sel)
        summ[f'auc_cross_strat_{k}'], summ[f'n_strat_{k}'] = auc_strat(V, gA & sel, gB & sel, cell)
        va, vb = V[gA & sel].mean() if (gA & sel).any() else np.nan, V[gB & sel].mean() if (gB & sel).any() else np.nan
        summ[f'ratio_VB_VA_{k}'] = float(vb / va) if np.isfinite(va) and abs(va) > 1e-12 else np.nan
    return curve, summ


def selftest_codes(trajs, n_list, mode, Bs, seed=0):
    centres = np.random.default_rng(seed).uniform(1, 23, size=(500, 2))
    off = np.random.default_rng(seed + 1).choice([-1.0, 1.0], size=500)
    noise = np.random.default_rng(seed + 2)
    out = {'ideal': [], 'folded_noise': [], 'folded_noise_offset_knowable': [], 'views': []}
    for (obs, act, pos, _), n, B in zip(trajs, n_list, Bs):
        p = pos.numpy().astype(int)[:n]
        room, loc = label_rooms(p, mode)
        pf = p.copy()
        pf[room == 1] = np.stack([A0[1] + loc[room == 1, 1], A0[0] + loc[room == 1, 0]], 1)
        folded = place_code(pf, centres, 2.4)
        z = noise.normal(0.0, 0.05, size=folded.shape)
        out['ideal'].append(place_code(p, centres, 2.4).astype(np.float32))
        out['folded_noise'].append((folded + z).astype(np.float32))
        kb = ((room == 1) & (B >= KNOW)).astype(float)
        out['folded_noise_offset_knowable'].append((folded + z + 0.1 * off * kb[:, None]).astype(np.float32))
        out['views'].append(np.concatenate([obs[:n].reshape(n, -1).numpy(), act[:n].numpy()], 1).astype(np.float32))
    return out


def write(path, rows):
    if Path(path).exists():
        raise SystemExit(f'{path} exists; refusing to overwrite')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--max-eps', type=int, default=1000)
    ap.add_argument('--n-eval', type=int, default=200)
    ap.add_argument('--out', default=str(Path.home() / 'symm/results/cosyne_gaps_v1/gap1_parts'))
    a = ap.parse_args()
    torch.set_num_threads(4)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']; mode, seed = meta['mode'], int(meta['seed'])
    assert mode == 'translation'
    trajs = trajectories(LazyTrajectoryDataset(str(DATA / meta['store'])), a.max_eps + a.n_eval, seed=1000 + seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.selftest:
        n_list = [min(len(pos), len(act)) - 5 for _, act, pos, _ in trajs]   # same length as a network's h
        Bs, Ls = ceiling_and_lag(trajs[a.max_eps:], mode, n_list[a.max_eps:])
        Bfull = [np.zeros(n) for n in n_list[:a.max_eps]] + Bs
        codes = selftest_codes(trajs, n_list, mode, Bfull)
        rows = []
        for name, H in codes.items():
            data = [(h, trajs[i][2].numpy().astype(int)[:n_list[i]]) for i, h in enumerate(H)]
            _, s = td_split(data[:a.max_eps], data[a.max_eps:], Bs, Ls, mode, a.max_eps)
            rows.append(dict(code=name, seed=seed) | s)
            print(name, {k: v for k, v in s.items() if k.startswith(('auc_cross_strat', 'eps_to_crit_auc_cross_strat', 'frac', 'know_vs'))}, flush=True)
        write(f'{a.out}/{a.tag}_selftest.csv', rows)
        return
    model = model_from_checkpoint(ck, torch.device('cpu'))
    Hs = hidden(model, trajs, seed)
    del model
    n_list = [min(len(h), len(pos), len(act)) for h, (_, act, pos, _) in zip(Hs, trajs)]
    data = [(h[:n], tr[2].numpy().astype(int)[:n]) for h, tr, n in zip(Hs, trajs, n_list)]
    del Hs
    Bs, Ls = ceiling_and_lag(trajs[a.max_eps:], mode, n_list[a.max_eps:])
    curve, summ = td_split(data[:a.max_eps], data[a.max_eps:], Bs, Ls, mode, a.max_eps)
    ident = dict(arm=meta['arm'], seed=seed, checkpoint=a.checkpoint, step=ck['step'], store=meta['store'],
                 n_train=len(data[:a.max_eps]), n_eval=len(data[a.max_eps:]), T_h=n_list[0])
    summ = ident | summ | dict(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    write(f'{a.out}/{a.tag}_summary.csv', [summ])
    write(f'{a.out}/{a.tag}_curve.csv', [ident | c for c in curve])
    print(summ, flush=True)


if __name__ == '__main__':
    main()
