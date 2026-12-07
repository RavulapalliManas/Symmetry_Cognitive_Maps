#!/usr/bin/env python3
"""Workstream Q (EXPERIMENT_LEDGER.md section 42): the held-out path bank of the translated rooms, one for every arm. Network-free.

Paths: worth_exact.real_world (the training random walk, real environment), T = 200 steps, seeds 4200000 + chunk (training stores use
other generators). Oracle: worth_exact.worth (exact filter; a forgetful observer that loses the room on silent steps), k = 5.
Known room step: worth_exact's post-junction set (in a room, B >= 0.99) that is also silent with lag >= 0 (stage2_retention.render_table,
lags). Two definitions of 'the room changes the next five views' (worth_exact.EPS_NZ = 1e-12):
  rollout   Va5 > 1e-12 (conditioned on the future movement inputs, the network's own conditioning)
  policy    Vp5 > 1e-12 (future actions averaged over the random walk)
At rollout-affected steps the bank stores e (exact observer's five views), f (forgetful observer's five views).

Paths kept for the networks: paths 0..n_all-1 whole (every step class), and from n_all on only paths with at least one known step.
Anchors: every known step of kept paths; on paths < n_all also 8 random other anchors per path (seeded), t < 195.
Peak memory: chunk 500 paths x 195 x N(<= 600) beliefs never stored whole; 4 arrays 500 x 600 x 8 B; e, f 2 x 4,000 x 735 x 4 B = 24 MB;
states 12,000 x 200 x 2 B = 5 MB. Bound 1 GB.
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

T, K, TA = 200, 5, 195
SEED0 = 4_200_000


def forget(b, p_t, sA, sB, sil):
    """worth_exact's forgetter: on rows `sil` the mass of each silent twin pair is split by the prior p_t."""
    bn = b.copy()
    den = p_t[sA] + p_t[sB]
    wA = np.where(den > 0, p_t[sA] / np.where(den > 0, den, 1), 0.5)
    m = b[sil][:, sA] + b[sil][:, sB]
    tmp = bn[sil]
    tmp[:, sA] = m * wA
    tmp[:, sB] = m * (1 - wA)
    bn[sil] = tmp
    return bn


def rollout_views(we, W, Of, hcls, S, speed, rows, t, q):
    """(rows, K, 147) predicted views from beliefs q (rows, N) at step t of paths `rows` (worth_exact's rollout conditioning)."""
    out = []
    for j in range(1, K + 1):
        q = we.step_move(W, q, speed[rows, t + j - 1]) * (hcls[None, :] == hcls[S[rows, t + j]][:, None])
        z = q.sum(1, keepdims=True)
        q = q / np.where(z > 0, z, 1)
        out.append(q @ Of)
    return np.stack(out, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-paths', type=int, default=12000)
    ap.add_argument('--n-all', type=int, default=1500)
    ap.add_argument('--chunk', type=int, default=500)
    a = ap.parse_args(argv)
    from project5_symmetry.analysis import stage2_retention as s2
    from project5_symmetry.analysis import worth_exact as we
    out = Path(a.out)
    fz = out / 'rooms_bank.npz'
    if fz.exists():
        raise FileExistsError(fz)
    t0 = time.time()
    _, informative = s2.render_table('translation', 0.0)
    keep = {k: [] for k in ('path', 't', 'state', 'lag', 'Va', 'Vp', 'lE', 'lF', 'known', 'room')}
    E, F, Eix, paths, rng = [], [], [], {}, np.random.default_rng(7)
    n_anchor, cnt = 0, dict(room_steps=0, post_junction=0, post_junction_va=0, post_junction_vp=0, known=0, known_va=0, known_vp=0, all_anchor_steps=0)
    va_err = filt_err = 0.0
    for c in range(a.n_paths // a.chunk):
        W, y, tw, dist, S, speed = we.real_world('translation', a.chunk, T, SEED0 + c)
        N = W['N']
        if c == 0:
            hcls = we.hd_class('full', W['states'][:, 2])
            key = W['obs_id'] * 4 + hcls
            Of = W['obs'].astype(np.float64) / 255.0
            sA = np.where(y == 0)[0]
            sB = tw[sA]
            ok = key[sA] == key[sB]
            sA, sB = sA[ok], sB[ok]
            silent = np.zeros(N, bool)
            silent[sA] = silent[sB] = True
            inf_state = np.array([informative[(int(r), int(cc), int(h))] for cc, r, h in W['states']])
            room_state = y < 2
            # two silence definitions agree on room states
            if not np.array_equal(silent[room_state], ~inf_state[room_state]):
                raise SystemExit('silence of worth_exact and stage2_retention differ')
        w = we.worth(W, y, tw, S, speed, 'full', TA, ks=(K,))
        lag = np.stack([s2.lags(inf_state[s]) for s in S])[:, :TA]
        room, B = room_state[S[:, :TA]], w['B']
        post = room & (B >= 0.99)
        known = post & silent[S[:, :TA]] & (lag >= 0)
        Va, Vp = w['Va5'], w['Vp5']
        cnt['all_anchor_steps'] += room.size
        cnt['room_steps'] += int(room.sum()); cnt['post_junction'] += int(post.sum())
        cnt['post_junction_va'] += int((post & (Va > we.EPS_NZ)).sum()); cnt['post_junction_vp'] += int((post & (Vp > we.EPS_NZ)).sum())
        cnt['known'] += int(known.sum()); cnt['known_va'] += int((known & (Va > we.EPS_NZ)).sum())
        cnt['known_vp'] += int((known & (Vp > we.EPS_NZ)).sum())
        # selection
        sel = np.zeros_like(known)
        for i in range(a.chunk):
            gi = c * a.chunk + i
            if gi < a.n_all:
                oth = np.flatnonzero(~known[i])
                sel[i, rng.choice(oth, min(8, len(oth)), replace=False)] = True
                sel[i] |= known[i]
            elif known[i].any():
                sel[i] |= known[i]
            else:
                continue
            paths[gi] = (S[i].astype(np.int16), speed[i].astype(np.int8))
        # second filter pass: observer losses at selected anchors
        p_t = np.full(N, 1.0 / N)
        b = None
        for t in range(TA):
            L = key[None, :] == key[S[:, t]][:, None]
            b = (p_t[None, :] if t == 0 else b) * L
            b /= b.sum(1, keepdims=True)
            r = np.flatnonzero(sel[:, t])
            if len(r):
                sil = room_state[S[r, t]] & silent[S[r, t]]
                bn = forget(b[r], p_t, sA, sB, sil)
                ve = rollout_views(we, W, Of, hcls, S, speed, r, t, b[r])
                same = np.abs(b[r] - bn).sum(1) == 0
                vf = ve.copy()
                if (~same).any():
                    vf[~same] = rollout_views(we, W, Of, hcls, S, speed, r[~same], t, bn[~same])
                ytrue = np.stack([Of[S[r, t + j]] for j in range(1, K + 1)], 1)
                dv = ((ve - vf) ** 2).mean((1, 2))
                va_err = max(va_err, float(np.abs(dv - Va[r, t]).max()))
                lE, lF = ((ve - ytrue) ** 2).mean((1, 2)), ((vf - ytrue) ** 2).mean((1, 2))
                for k, v in (('path', c * a.chunk + r), ('t', np.full(len(r), t)), ('state', S[r, t]), ('lag', lag[r, t]), ('Va', Va[r, t]),
                             ('Vp', Vp[r, t]), ('lE', lE), ('lF', lF), ('known', known[r, t]), ('room', y[S[r, t]])):
                    keep[k].append(v)
                aff = np.flatnonzero(known[r, t] & (Va[r, t] > we.EPS_NZ))
                E.append(ve[aff].reshape(len(aff), K * 147).astype(np.float32)); F.append(vf[aff].reshape(len(aff), K * 147).astype(np.float32))
                Eix.append(n_anchor + aff)
                n_anchor += len(r)
            b = we.step_move(W, b, speed[:, t])
            p_t = W['P'].T @ p_t
        print(c, len(paths), n_anchor, round(time.time() - t0), flush=True)
    arr = {k: np.concatenate(v) for k, v in keep.items()}
    for k in ('lag', 't', 'path', 'state'):
        arr[k] = arr[k].astype(np.int32)
    ids = np.array(sorted(paths))
    arr |= dict(E=np.concatenate(E), F=np.concatenate(F), Eix=np.concatenate(Eix), path_ids=ids, S=np.stack([paths[i][0] for i in ids]),
                speed=np.stack([paths[i][1] for i in ids]), obs_table=W['obs'], states=W['states'].astype(np.int16), twin=tw)
    with open(fz, 'xb') as f:
        np.savez_compressed(f, **arr)
    from project7_retention.analysis.weights import jacobian_retention as jr
    doc = dict(counts=cnt, n_paths=a.n_paths, n_all=a.n_all, n_paths_kept=len(ids), n_anchors=n_anchor, n_affected=len(arr['Eix']),
               Va_recompute_maxerr=va_err, seconds=round(time.time() - t0), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=jr._sha(__file__), bank_sha256=jr._sha(fz))
    (out / 'rooms_bank.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc))


if __name__ == '__main__':
    main()
