#!/usr/bin/env python3
"""Does the learned code match the successor representation (SR) of the full arena or of the folded arena?

Reviewer T6Hv (W4) asked that the SR remark be tested or demoted. The remark: for a G-equivariant walk,
the SR of the folded arena is the orbit average of the SR of the full arena. If the head-direction signal,
and not the SR, chooses the state space, then a folded network's similarity structure should match the
folded SR and an unfolded network's should match the full SR.

Design (written before any network was scored; predictions in PREDICTIONS below, also written to the
output directory with a UTC time stamp before the first network is read).
  Walk     the training policy on (position, heading) states, from the arena's own transition table
           (u1_closed_loop.build_tables): forward 0.60, left 0.15, right 0.15, stop 0.10.
  SR       M = (I - gamma T)^-1 on the 1,296 position-heading states, marginalised to the 324 positions with
           uniform heading weights, symmetrised (M + M^T) / 2. gamma in GAMMAS; every prediction must hold at
           every gamma.
  Kernels  SR_X   the SR of the full arena.
           SR_G   the folded SR: K(x, y) = mean over g in G of SR_X(x, g y)  (G = C2, or C4 in s4).
           SR_sham the same average over a sham group of the same order: translation by half the arena.
           GAUSS_X, GAUSS_G  Gaussian kernels exp(-d^2 / 2 s^2) on the arena metric and on the folded metric,
           s in SIGMAS: a smooth spatial kernel that is not an SR (the confound).
  Network  linear kernel of the position-conditioned mean states (spectral_learning cells npz), centred.
  Score    linear CKA between centred kernels.
Ground truth (--selftest): codes whose kernel IS SR_G (axis-like) or SR_X (full-like), and Gaussian place codes
(GAUSS_X, GAUSS_G). The test passes if each code is assigned to its own family.

Peak memory: one 1,296 x 1,296 inverse (13 MB) and a few 324 x 324 kernels. Runs on cpu-angad in minutes.
usage: sr_alignment.py --cells ~/symm/results/checks/spectral/cells --out ~/symm/results/checks/sr [--selftest]
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GAMMAS = (0.5, 0.8, 0.9, 0.95)
SIGMAS = (1.0, 2.0, 3.0, 4.0)
POLICY = {0: 0.15, 1: 0.15, 2: 0.60, 3: 0.10}          # MiniGrid left, right, forward, stop
N = 18
PREDICTIONS = """SR alignment, declared before any network was scored.
P1  C2 arena, axis and const: CKA(net, SR_G) > CKA(net, SR_X) in every network at every gamma.
    C2 arena, full and half: CKA(net, SR_X) > CKA(net, SR_G) in every network at every gamma.
    C4 arena: const prefers SR_C4 over SR_X; full and half prefer SR_X (every network, every gamma).
P2  Fold specificity: axis and const in C2 prefer SR_G over SR_sham in every network at every gamma.
P3  SR beyond smoothness (the claim T6Hv asked about): for axis and const in C2, max over gamma of
    CKA(net, SR_G) exceeds max over sigma of CKA(net, GAUSS_G) in at least 8 of 10 networks; for full and
    half, max CKA(net, SR_X) exceeds max CKA(net, GAUSS_X) in at least 8 of 10.
    Prior: P1 and P2 likely (they restate the fold); P3 uncertain, about 0.4. If P3 fails, the SR adds
    nothing beyond a smooth spatial kernel here, and the paper demotes the SR remark to a closing note.
"""


def positions():
    c, r = np.meshgrid(np.arange(1, N + 1), np.arange(1, N + 1), indexing='ij')
    return np.stack([c.ravel(), r.ravel()], 1)                 # (324, 2) (col, row), 1-based


def transition(cond):
    from project5_symmetry.analysis.u1_closed_loop import POS, build_tables
    _, NEXT = build_tables(cond)
    S = NEXT.shape[0]
    T = np.zeros((S, S))
    for a, p in POLICY.items():
        np.add.at(T, (np.arange(S), NEXT[:, a]), p)
    return T, POS


def sr_positions(T, POS, gamma, cells):
    S = T.shape[0]
    M = np.linalg.inv(np.eye(S) - gamma * T)
    idx = {tuple(p): i for i, p in enumerate(map(tuple, cells))}
    pi = np.array([idx[tuple(p)] for p in POS])                 # state -> cell index
    P = np.zeros((S, len(cells))); P[np.arange(S), pi] = 1.0
    w = P / P.sum(0, keepdims=True)                             # uniform over headings
    Mx = w.T @ M @ P                                            # from cell (avg heading) to cell (sum heading)
    return (Mx + Mx.T) / 2


def group_maps(cells, kind):
    c, r = cells[:, 0], cells[:, 1]
    rot = lambda c, r: (N + 1 - r, c)                           # quarter turn about the centre
    idx = {tuple(p): i for i, p in enumerate(map(tuple, cells))}
    look = lambda cc, rr: np.array([idx[(int(a), int(b))] for a, b in zip(cc, rr)])
    if kind == 'c2':
        return [np.arange(len(cells)), look(N + 1 - c, N + 1 - r)]
    if kind == 'c4':
        out, cc, rr = [np.arange(len(cells))], c, r
        for _ in range(3):
            cc, rr = rot(cc, rr); out.append(look(cc, rr))
        return out
    if kind == 'sham':                                          # translation by half the arena, wrapped
        return [np.arange(len(cells)), look((c - 1 + N // 2) % N + 1, r)]
    raise ValueError(kind)


def fold(K, maps):
    return np.mean([K[:, m] for m in maps], 0)


def gauss(cells, maps, s):
    D = np.min([np.linalg.norm(cells[:, None, :] - cells[m][None, :, :], axis=2) for m in maps], 0)
    return np.exp(-D ** 2 / (2 * s ** 2))


def centre(K):
    n = len(K); H = np.eye(n) - 1.0 / n
    return H @ K @ H


def cka(K, L):
    Kc, Lc = centre(K), centre(L)
    return float((Kc * Lc).sum() / np.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()))


def family_kernels(cond, cells):
    T, POS = transition(cond)
    G = 'c4' if cond == 's4' else 'c2'
    mg, ms, mx = group_maps(cells, G), group_maps(cells, 'sham'), [np.arange(len(cells))]
    fam = {}
    for g in GAMMAS:
        M = sr_positions(T, POS, g, cells)
        fam[f'SR_X_{g}'] = M
        fam[f'SR_G_{g}'] = fold(M, mg)
        fam[f'SR_sham_{g}'] = fold(M, ms)
    for s in SIGMAS:
        fam[f'GAUSS_X_{s}'] = gauss(cells, mx, s)
        fam[f'GAUSS_G_{s}'] = gauss(cells, mg, s)
    return fam


def score(H, fam):
    K = H @ H.T / H.shape[1]
    return {k: cka(K, v) for k, v in fam.items()}


def summary(sc):
    best = lambda pre: max(v for k, v in sc.items() if k.startswith(pre))
    return dict(sr_x=best('SR_X_'), sr_g=best('SR_G_'), sr_sham=best('SR_sham_'),
                gauss_x=best('GAUSS_X_'), gauss_g=best('GAUSS_G_'),
                g_over_x_all=all(sc[f'SR_G_{g}'] > sc[f'SR_X_{g}'] for g in GAMMAS),
                x_over_g_all=all(sc[f'SR_X_{g}'] > sc[f'SR_G_{g}'] for g in GAMMAS),
                g_over_sham_all=all(sc[f'SR_G_{g}'] > sc[f'SR_sham_{g}'] for g in GAMMAS))


def selftest():
    cells = positions()
    fam = family_kernels('s2', cells)
    rng = np.random.default_rng(0)
    def code_from(K):                                           # features whose kernel is K, plus noise
        w, V = np.linalg.eigh((K + K.T) / 2); w = np.clip(w, 0, None)
        H = V * np.sqrt(w); return H + 1e-3 * rng.standard_normal(H.shape)
    ok = True
    for name, K in [('SR_G_0.9', fam['SR_G_0.9']), ('SR_X_0.9', fam['SR_X_0.9']),
                    ('GAUSS_G_2.0', fam['GAUSS_G_2.0']), ('GAUSS_X_2.0', fam['GAUSS_X_2.0'])]:
        s = summary(score(code_from(K), fam))
        fold_ok = s['g_over_x_all'] if '_G_' in name else s['x_over_g_all']
        fam_ok = (s['sr_g'] > s['gauss_g'] if '_G_' in name else s['sr_x'] > s['gauss_x']) == name.startswith('SR')
        print(f'{name}: fold assigned correctly {fold_ok}; SR-vs-Gaussian assigned correctly {fam_ok}; {s}')
        ok &= fold_ok and fam_ok
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (out / f'PREDICTIONS_{stamp}.txt').write_text(PREDICTIONS)
    rows, fams = [], {}
    for f in sorted(glob.glob(str(Path(a.cells).expanduser() / '*_trained_*.npz'))):
        d = np.load(f, allow_pickle=True)
        arena, hd, seed = str(d['arena']), str(d['hd']), int(d['seed'])
        if arena not in ('s2', 's4') or len(d['cells']) != N * N:
            continue
        cells = d['cells']
        key = (arena, cells.tobytes())
        if key not in fams:
            fams[key] = family_kernels(arena, cells)
        sc = score(d['mean'], fams[key])
        rows.append(dict(arena=arena, hd=hd, seed=seed, **summary(sc), **sc))
        print(arena, hd, seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary(sc).items()},
              flush=True)
    with open(out / 'sr_alignment.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', out / 'sr_alignment.csv', len(rows), 'rows')


if __name__ == '__main__':
    main()
