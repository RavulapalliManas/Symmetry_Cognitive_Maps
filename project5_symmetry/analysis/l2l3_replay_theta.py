#!/usr/bin/env python3
"""L2 / L3: does the fold govern replay content (L2) and theta-sequence content (L3)?

Copy and within-copy position
-----------------------------
s2 (18 x 18 arena, C2 = half-turn): copy = C2 phase (run_phase_decoding.orbit_and_phase; phase 0
is the half with column <= 9); within-copy position = the orbit's canonical cell
(run_phase_decoding.canonical). Distance on the quotient: d_Q(a, b) = min(|a - b|, |a - R b|),
R the half-turn, so a path that crosses the seam of the fundamental domain is not scored as a jump.
two-room (run_compartments.label_rooms): copy = room (A = 0, B = 1); within-copy position = the
local cell (i, j), pulled back through the group; distance Euclidean on local cells. Corridor
states have no copy and are excluded from the copy and within-copy scores.

Decoders (fit on awake states of TRAIN paths; every score is on HELD-OUT paths or offline states)
  wc     multinomial logistic over within-copy cells (162 in s2, 36 in two-room)
  copy   binary logistic on copy, classes balanced
  room   (two-room only) binary logistic, in-a-room vs corridor; offline steps decoded as
         corridor are excluded from the copy and within-copy scores
A classifier over cells is used for wc, not ridge on the canonical coordinate: the canonical
coordinate is a fold of the raw one, so a linear regression cannot read it from a lifted code
(run_phase_decoding docstring) and would bias the comparison against lifted networks.

L2 (offline rollout = run_replay.offline_rollout driven by run_replay.random_actions)
  wc_cont    fraction of consecutive step pairs with d_Q <= 2 cells (run_replay threshold)
  wc_step    median d_Q per step
  wc_stuck   fraction of step pairs with d_Q == 0 (a fixed point reads as perfectly continuous)
  wc_cov     distinct decoded within-copy cells / number of within-copy cells
  copy_conf  mean |p - 0.5|, p = P(copy = 1)
  switch     fraction of step pairs whose decoded copy (p > 0.5) changes
  in_room    (two-room) fraction of steps decoded inside a room
Sources: off (offline), wake_dec (held-out awake paths, same decoders), wake_true (true labels),
shuf (held-out awake states in permuted time order, cut to the same length).
Variant `hd`: the random actions pass through the network's own HD encoding (apply_hd).
Variant `raw`: the actions exactly as run_replay.py feeds them (one-hot heading, no encoding).
run_replay.py does not call apply_hd, so its axis/parity/const networks receive heading inputs
they never saw in training; `raw` reproduces that, `hd` corrects it.

L3 (theta sequence): from each awake state h_t on a held-out path, the network's own k-step
rollout as in pRNN_th._rollout_from_anchors (zero observation, action act[t + i]). The state after
i steps is trained to predict obs[t + i], so its true future position is pos[t + i]. Per step i:
  wc_err           mean d_Q(decoded wc of the step-i state, true wc of pos[t + i])
  static_err       mean d_Q(decoded wc of the step-0 state, true wc of pos[t + i])  (no prediction)
  chance_err       mean d_Q between the true wc of random pairs of states
  copy_acc         mean[(p_i > 0.5) == copy(pos[t + i])]
  copy_acc_static  mean[(p_0 > 0.5) == copy(pos[t + i])]
  copy_conf        mean |p_i - 0.5|
The captured rollout states are checked against the model's own forward: the W_out readout of the
captured states must equal the model's predictions (asserted max |diff| < 1e-4).

Ground truth (--selftest): ideal Gaussian place codes (srsa_reference.place_code, sigma 2.4,
500 units, noise sd 0.1) on the real paths, unfolded and folded, through the same decoders and
metrics, with manipulations whose answer is known (continuous, copy teleports, time shuffle, stuck
replay; perfect, static, and copy-mirrored theta predictions).

Peak memory, one network at a time: awake states (n_train + n_test) x 195 x 500 x 4 B (130 paths:
51 MB), theta states (k + 1) x n_test x 195 x 500 x 4 B (30 paths: 70 MB), sklearn float64 copies
(about 250 MB). Paths are read file by file; TrajectoryDataset would load all 10,000 (1.2 GB).

Usage:
  l2l3_replay_theta.py --selftest --data-root ~/symm/data --out-dir <dir>
  l2l3_replay_theta.py --checkpoint <ckpt_final.pt> --arena s2|rooms --data-root ~/symm/data --out-dir <dir>
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import canonical, orbit_and_phase, rot180  # noqa: E402
from project5_symmetry.analysis.run_replay import offline_rollout, random_actions  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment_arenas import A0, B0, SIZE, group  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402
from utils.data_schema import TRAJECTORY_FMT, check_trajectory  # noqa: E402

ARENA = 18
THRESH = 2.0          # run_replay.path_stats continuity threshold, cells
PATH_SEED = 0         # the same train / test paths for every network of an arena


# ----------------------------------------------------------------------------- geometry
class S2Geometry:
    """Copy = C2 phase, within-copy cell = canonical cell (column <= 9)."""

    def __init__(self):
        self.n_cells = 9 * ARENA
        w = np.arange(self.n_cells)
        self.cell_xy = np.stack([w // ARENA + 1, w % ARENA + 1], 1).astype(float)

    def labels(self, pos):
        pos = np.asarray(pos).astype(np.int64)
        can = canonical(pos, 'c2')
        assert can[:, 0].max() <= 9, 'canonical column above 9'
        _, phase = orbit_and_phase(pos, 'c2')
        return (can[:, 0] - 1) * ARENA + (can[:, 1] - 1), phase.astype(int)

    def dist(self, a, b):
        return np.minimum(np.linalg.norm(a - b, axis=-1),
                          np.linalg.norm(a - ((ARENA + 1) - b), axis=-1))

    def flip(self, pos):
        return rot180(np.asarray(pos))

    def fold(self, pos):
        return canonical(np.asarray(pos).astype(np.int64), 'c2')


class RoomGeometry:
    """Copy = room (A = 0, B = 1), within-copy cell = local (i, j); corridor -> -1."""

    def __init__(self, mode):
        self.mode = mode
        self.g, _ = group(mode)
        self.n_cells = SIZE * SIZE
        w = np.arange(self.n_cells)
        self.cell_xy = np.stack([w // SIZE, w % SIZE], 1).astype(float)

    def labels(self, pos):
        room, loc = label_rooms(np.asarray(pos).astype(int), self.mode)
        return np.where(room >= 0, loc[:, 0] * SIZE + loc[:, 1], -1), room

    def dist(self, a, b):
        return np.linalg.norm(a - b, axis=-1)

    def _a_pos(self, loc):          # local (i, j) -> MiniGrid (col, row) in room A
        return np.stack([A0[1] + loc[:, 1], A0[0] + loc[:, 0]], 1)

    def _b_pos(self, loc):          # local (i, j) -> (col, row) in room B (raw offset g(i, j))
        gij = np.array([self.g(int(i), int(j)) for i, j in loc]).reshape(-1, 2)
        return np.stack([B0[1] + gij[:, 1], B0[0] + gij[:, 0]], 1)

    def flip(self, pos):
        pos = np.asarray(pos).astype(int).copy()
        room, loc = label_rooms(pos, self.mode)
        a, b = room == 0, room == 1
        if a.any():
            pos[a] = self._b_pos(loc[a])
        if b.any():
            pos[b] = self._a_pos(loc[b])
        return pos

    def fold(self, pos):
        pos = np.asarray(pos).astype(int).copy()
        room, loc = label_rooms(pos, self.mode)
        b = room == 1
        if b.any():
            pos[b] = self._a_pos(loc[b])
        return pos


# ----------------------------------------------------------------------------- data
def path_files(data_dir):
    files = sorted(glob.glob(str(Path(data_dir) / TRAJECTORY_FMT.replace('{i:05d}', '*'))))
    if not files:
        raise FileNotFoundError(f'no trajectories in {data_dir}')
    return files


def load_path(f):
    d = np.load(f)
    check_trajectory(d, name=f)
    return d['obs'].astype(np.float32), d['act_enc'].astype(np.float32), d['pos'].astype(np.int64)


def split_paths(data_dir, n_train, n_test):
    files = path_files(data_dir)
    idx = np.random.default_rng(PATH_SEED).choice(len(files), n_train + n_test, replace=False)
    return [files[i] for i in idx[:n_train]], [files[i] for i in idx[n_train:]]


# ----------------------------------------------------------------------------- decoders
def _balance(y, rng):
    cls = np.unique(y)
    n = min((y == c).sum() for c in cls)
    keep = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=False) for c in cls])
    rng.shuffle(keep)
    return keep


class Decoders:
    def __init__(self, geom, seed=0, wc_iter=500):
        self.geom, self.rng, self.wc_iter = geom, np.random.default_rng(seed), wc_iter

    def fit(self, H, wc, copy):
        self.sc = StandardScaler().fit(H)
        X = self.sc.transform(H)
        m = wc >= 0
        self.wc = LogisticRegression(max_iter=self.wc_iter, C=1.0).fit(X[m], wc[m])
        keep = _balance(copy[m], self.rng)
        self.copy = LogisticRegression(max_iter=2000, C=1.0).fit(X[m][keep], copy[m][keep])
        self.has_region = not m.all()
        if self.has_region:
            self.region = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced').fit(
                X, m.astype(int))
        return self

    def predict(self, H):
        X = self.sc.transform(np.asarray(H, dtype=np.float64))
        xy = self.geom.cell_xy[self.wc.predict(X)]
        p = self.copy.predict_proba(X)[:, list(self.copy.classes_).index(1)]
        inroom = (self.region.predict(X).astype(bool) if self.has_region
                  else np.ones(len(X), bool))
        return xy, p, inroom


# ----------------------------------------------------------------------------- metrics
def path_metrics(xy, p, inroom, geom, copy_true=None):
    """L2 readouts for one decoded path. copy_true given -> true labels (confidence 0.5)."""
    ok = inroom[:-1] & inroom[1:]
    d = geom.dist(xy[:-1], xy[1:])[ok]
    if copy_true is None:
        c = p > 0.5
        conf = float(np.abs(p[inroom] - 0.5).mean()) if inroom.any() else np.nan
    else:
        c, conf = copy_true.astype(bool), 0.5
    sw = (c[:-1] != c[1:])[ok]
    cells = {tuple(v) for v in xy[inroom]}
    nan = float('nan')
    return {'wc_cont': float((d <= THRESH).mean()) if len(d) else nan,
            'wc_step': float(np.median(d)) if len(d) else nan,
            'wc_stuck': float((d == 0).mean()) if len(d) else nan,
            'wc_cov': len(cells) / geom.n_cells,
            'copy_conf': conf,
            'switch': float(sw.mean()) if len(sw) else nan,
            'in_room': float(inroom.mean()),
            'n_pairs': int(ok.sum())}


def mean_metrics(lst):
    keys = lst[0].keys()
    return {k: float(np.nanmean([d[k] for d in lst])) for k in keys}


def l2_baselines(dec, geom, H_paths, pos_paths, rng):
    """wake_dec / wake_true / shuf over held-out awake paths (one segment per path)."""
    dec_m, true_m, segs = [], [], []
    for H, P in zip(H_paths, pos_paths):
        xy, p, inroom = dec.predict(H)
        dec_m.append(path_metrics(xy, p, inroom, geom))
        wc, cp = geom.labels(P)
        txy = geom.cell_xy[np.maximum(wc, 0)]
        true_m.append(path_metrics(txy, None, wc >= 0, geom, copy_true=cp))
        segs.append((xy, p, inroom))
    xy = np.concatenate([s[0] for s in segs]); p = np.concatenate([s[1] for s in segs])
    ir = np.concatenate([s[2] for s in segs])
    perm = rng.permutation(len(xy))
    L = len(H_paths[0])
    shuf_m = [path_metrics(xy[perm[i:i + L]], p[perm[i:i + L]], ir[perm[i:i + L]], geom)
              for i in range(0, len(perm) - L + 1, L)]
    return {'wake_dec': mean_metrics(dec_m), 'wake_true': mean_metrics(true_m),
            'shuf': mean_metrics(shuf_m)}


def l3_scores(dec, geom, S_list, pos_list, rng):
    """S_list: (k+1, T_k, H) per path; pos_list: (T+1, 2) per path."""
    k1 = S_list[0].shape[0]
    T_k = S_list[0].shape[1]
    S = np.concatenate(S_list, axis=1)                                    # (k+1, N, H)
    fut = [np.concatenate([P[i:i + T_k] for P in pos_list]) for i in range(k1)]
    dec_steps = [dec.predict(S[i]) for i in range(k1)]
    wc0, _ = geom.labels(fut[0])
    m0 = wc0 >= 0
    a = geom.cell_xy[wc0[m0]]
    chance = float(geom.dist(a, a[rng.permutation(len(a))]).mean())
    rows = []
    for i in range(k1):
        wc, cp = geom.labels(fut[i])
        m = wc >= 0
        txy = geom.cell_xy[wc[m]]
        xy, p, _ = dec_steps[i]
        xy0, p0, _ = dec_steps[0]
        rows.append({'step': i,
                     'wc_err': float(geom.dist(xy[m], txy).mean()),
                     'static_err': float(geom.dist(xy0[m], txy).mean()),
                     'chance_err': chance,
                     'copy_acc': float(((p[m] > 0.5) == (cp[m] == 1)).mean()),
                     'copy_acc_static': float(((p0[m] > 0.5) == (cp[m] == 1)).mean()),
                     'copy_conf': float(np.abs(p[m] - 0.5).mean()),
                     'n': int(m.sum())})
    return rows


# ----------------------------------------------------------------------------- network side
@torch.no_grad()
def theta_states(model, obs, act):
    """Awake states h_t and the k-step rollout states from every anchor, as the model runs them."""
    pred, h, _ = model(obs[None], act[None])
    cell, k = model.rnn.cell, model.k
    hx = h[0]
    T_k, Hn = hx.shape
    states = [hx]
    for th in range(k):
        x = torch.cat([torch.zeros(T_k, obs.shape[1]), act[th + 1: th + 1 + T_k]], -1)
        hx, _ = cell(x, torch.zeros(T_k, Hn), (hx, 0))
        states.append(hx)
    S = torch.stack(states)                                               # (k+1, T_k, H)
    diff = float((model.outlayer(S) - pred[0]).abs().max())
    return S.numpy(), diff


def write_rows(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_network(a):
    t0 = time.time()
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    seed = int(meta['seed'])
    if a.arena == 's2':
        assert meta['condition'] == 's2', meta['condition']
        hd, enc = meta['hd_mode'], meta['hd_mode']
        geom, data_dir = S2Geometry(), Path(a.data_root) / 'symmetry' / 's2'
    else:
        hd, enc = 'full', meta['mode']
        geom, data_dir = RoomGeometry(enc), Path(a.data_root) / 'compartment' / enc
    model = model_from_checkpoint(ck, torch.device('cpu'))
    torch.manual_seed(seed)
    train_f, test_f = split_paths(data_dir, a.n_train, a.n_test)

    Htr, Ptr = [], []
    with torch.no_grad():
        for f in train_f:
            obs, act, pos = load_path(f)
            _, h, _ = model(torch.from_numpy(obs)[None], apply_hd(torch.from_numpy(act), hd)[None])
            h = h[0].numpy()
            Htr.append(h); Ptr.append(pos[:h.shape[0]])
    S_list, Hte, Pte_full, diffs = [], [], [], []
    for f in test_f:
        obs, act, pos = load_path(f)
        S, d = theta_states(model, torch.from_numpy(obs), apply_hd(torch.from_numpy(act), hd))
        S_list.append(S); Hte.append(S[0]); Pte_full.append(pos); diffs.append(d)
    theta_diff = max(diffs)
    assert theta_diff < 1e-4, f'captured rollout does not reproduce the model: {theta_diff}'

    H = np.concatenate(Htr); P = np.concatenate(Ptr)
    wc, cp = geom.labels(P)
    dec = Decoders(geom, seed=seed).fit(H, wc, cp)
    del H
    rng = np.random.default_rng(1000 + seed)
    T_k = Hte[0].shape[0]
    base = l2_baselines(dec, geom, Hte, [p[:T_k] for p in Pte_full], rng)

    # offline rollouts: one shared set of (h0, actions), every variant driven by the same draws
    Hall = np.concatenate(Hte)
    draws = []
    for _ in range(a.n_rollouts):
        j = int(rng.integers(len(Hall)))
        draws.append((torch.from_numpy(Hall[j]).float(), random_actions(a.rollout_len, rng)))
    variants = ['hd'] if hd == 'full' else ['hd', 'raw']
    ident = {'arena': a.arena, 'enc': enc, 'seed': seed}
    l2_rows = []
    for v in variants:
        off = []
        for h0, acts in draws:
            av = apply_hd(acts, hd) if v == 'hd' else acts
            Ht = offline_rollout(model, h0, av).numpy()
            off.append(path_metrics(*dec.predict(Ht), geom))
        srcs = {'off': mean_metrics(off), **base}
        for s, mtr in srcs.items():
            l2_rows.append({**ident, 'variant': v, 'source': s, **mtr})
    l3 = l3_scores(dec, geom, S_list, Pte_full, rng)
    l3_rows = [{**ident, **r, 'theta_diff': theta_diff} for r in l3]

    out = Path(a.out_dir)
    stem = f'{a.arena}_{enc}_seed{seed:02d}'
    write_rows(out / f'l2_{stem}.csv', l2_rows)
    write_rows(out / f'l3_{stem}.csv', l3_rows)
    o = {r['variant'] + '/' + r['source']: r for r in l2_rows}
    print(f'{stem}: theta_diff={theta_diff:.1e}  awake wc_err={l3[0]["wc_err"]:.2f} '
          f'copy_acc={l3[0]["copy_acc"]:.3f} | off(hd) cont={o["hd/off"]["wc_cont"]:.3f} '
          f'stuck={o["hd/off"]["wc_stuck"]:.3f} conf={o["hd/off"]["copy_conf"]:.3f} '
          f'switch={o["hd/off"]["switch"]:.3f} | L3 step{len(l3) - 1} err={l3[-1]["wc_err"]:.2f} '
          f'static={l3[-1]["static_err"]:.2f} acc={l3[-1]["copy_acc"]:.3f}  '
          f'({time.time() - t0:.0f} s)', flush=True)


# ----------------------------------------------------------------------------- ground truth
def selftest(a):
    from project5_symmetry.analysis.srsa_reference import place_code
    out = Path(a.out_dir)
    l2_rows, l3_rows, checks = [], [], []

    def check(name, cond, detail):
        checks.append(f'{"PASS" if cond else "FAIL"} {name}  [{detail}]')
        print(checks[-1], flush=True)

    arenas = [('s2', S2Geometry(), Path(a.data_root) / 'symmetry' / 's2')]
    for mode in ('translation', 'rotation'):
        arenas.append((f'rooms_{mode}', RoomGeometry(mode), Path(a.data_root) / 'compartment' / mode))
    for name, geom, ddir in arenas:
        train_f, test_f = split_paths(ddir, a.n_train, a.n_test)
        Ptr = [load_path(f)[2] for f in train_f]
        Pte = [load_path(f)[2] for f in test_f]
        T_k = 195
        rng = np.random.default_rng(7)
        allp = np.concatenate(Ptr)
        centres = allp[rng.choice(len(allp), 500)] + rng.uniform(-0.5, 0.5, (500, 2))

        for code in ('unfolded', 'folded', 'folded_noiseless'):
            def enc(pos, r=rng):
                q = geom.fold(pos) if code.startswith('folded') else np.asarray(pos)
                sd = 0.0 if code.endswith('noiseless') else 0.1
                return place_code(q, centres, 2.4) + r.normal(0, sd, (len(q), 500))

            H = np.concatenate([enc(p[:T_k]) for p in Ptr])
            wc, cp = geom.labels(np.concatenate([p[:T_k] for p in Ptr]))
            dec = Decoders(geom, seed=0).fit(H, wc, cp)
            del H
            Hte = [enc(p[:T_k]) for p in Pte]
            base = l2_baselines(dec, geom, Hte, [p[:T_k] for p in Pte], rng)

            def replay(kind, P):
                P = P[:T_k].copy()
                if kind == 'teleport':
                    state = np.cumsum(rng.random(len(P)) < 0.1) % 2 == 1
                    P[state] = geom.flip(P[state])
                elif kind == 'shuffle':
                    P = P[rng.permutation(len(P))]
                elif kind == 'stuck':                      # held at the first in-copy cell
                    j = int(np.argmax(geom.labels(P)[0] >= 0))
                    P = np.repeat(P[j:j + 1], len(P), 0)
                return P

            res = {}
            for kind in ('continuous', 'teleport', 'shuffle', 'stuck'):
                ms = []
                for P in Pte:
                    Pr = replay(kind, P)
                    ms.append(path_metrics(*dec.predict(enc(Pr)), geom))
                res[kind] = mean_metrics(ms)
                l2_rows.append({'arena': name, 'code': code, 'source': f'replay_{kind}', **res[kind]})
            for s, mtr in base.items():
                l2_rows.append({'arena': name, 'code': code, 'source': s, **mtr})

            # L3: synthetic "rollout" states for k = 5
            k = 5
            preds = {'perfect': lambda P, i: P[i:i + T_k],
                     'static': lambda P, i: P[0:T_k],
                     'mirror': lambda P, i: geom.flip(P[i:i + T_k])}
            l3res = {}
            for pk, fn in preds.items():
                S_list = [np.stack([enc(fn(P, i)) for i in range(k + 1)]) for P in Pte]
                rows = l3_scores(dec, geom, S_list, Pte, rng)
                l3res[pk] = rows
                for r in rows:
                    l3_rows.append({'arena': name, 'code': code, 'predictor': pk, **r})

            c, t, sh, st = res['continuous'], res['teleport'], res['shuffle'], res['stuck']
            wt = base['wake_true']
            tag = f'{name}/{code}'
            check(f'{tag} L2 continuous: wc_cont >= 0.9', c['wc_cont'] >= 0.9, f'{c["wc_cont"]:.3f}')
            check(f'{tag} L2 shuffle: wc_cont <= 0.5 x continuous', sh['wc_cont'] <= 0.5 * c['wc_cont'],
                  f'{sh["wc_cont"]:.3f} vs {c["wc_cont"]:.3f}')
            # v1 of this check (wc_stuck >= 0.9) and v2 (median step == 0 and coverage) failed
            # under per-step noise: a held position decodes to neighbouring cells, so exact-zero
            # steps undercount stasis. Stasis is read from coverage relative to a moving path;
            # wc_stuck and wc_step are still reported.
            check(f'{tag} L2 stuck: wc_cov <= 0.25 x continuous',
                  st['wc_cov'] <= 0.25 * c['wc_cov'],
                  f'step {st["wc_step"]:.2f}, cov {st["wc_cov"]:.3f} vs {c["wc_cov"]:.3f}, '
                  f'wc_stuck {st["wc_stuck"]:.3f}')
            check(f'{tag} L2 teleport: wc_cont >= 0.9 (quotient metric blind to copy jumps)',
                  t['wc_cont'] >= 0.9, f'{t["wc_cont"]:.3f}')
            pf, pst, pm = l3res['perfect'], l3res['static'], l3res['mirror']
            check(f'{tag} L3 perfect: wc_err <= 0.5 at every step',
                  max(r['wc_err'] for r in pf) <= 0.5, f'max {max(r["wc_err"] for r in pf):.3f}')
            check(f'{tag} L3 static: wc_err(step 5) >= wc_err(step 0) + 0.5',
                  pst[-1]['wc_err'] >= pst[0]['wc_err'] + 0.5, f'{pst[0]["wc_err"]:.3f} -> {pst[-1]["wc_err"]:.3f}')
            if code == 'unfolded':
                check(f'{tag} L2 continuous: copy_conf >= 0.3', c['copy_conf'] >= 0.3, f'{c["copy_conf"]:.3f}')
                check(f'{tag} L2 continuous: |switch - wake_true switch| <= 0.03',
                      abs(c['switch'] - wt['switch']) <= 0.03, f'{c["switch"]:.3f} vs {wt["switch"]:.3f}')
                check(f'{tag} L2 teleport: switch >= wake_true switch + 0.05',
                      t['switch'] >= wt['switch'] + 0.05, f'{t["switch"]:.3f} vs {wt["switch"]:.3f}')
                check(f'{tag} L3 perfect: copy_acc >= 0.9 at every step',
                      min(r['copy_acc'] for r in pf) >= 0.9, f'min {min(r["copy_acc"] for r in pf):.3f}')
                check(f'{tag} L3 mirror: copy_acc <= 0.1 at every step (below chance is reachable)',
                      max(r['copy_acc'] for r in pm) <= 0.1, f'max {max(r["copy_acc"] for r in pm):.3f}')
            else:
                check(f'{tag} L2 continuous: copy_conf <= 0.1', c['copy_conf'] <= 0.1, f'{c["copy_conf"]:.3f}')
                check(f'{tag} L2 teleport: copy_conf <= 0.1', t['copy_conf'] <= 0.1, f'{t["copy_conf"]:.3f}')
                check(f'{tag} L3 perfect: copy_acc in [0.4, 0.6] at every step',
                      all(0.4 <= r['copy_acc'] <= 0.6 for r in pf),
                      ', '.join(f'{r["copy_acc"]:.3f}' for r in pf))
                check(f'{tag} L3 mirror: copy_acc in [0.4, 0.6] at every step',
                      all(0.4 <= r['copy_acc'] <= 0.6 for r in pm),
                      ', '.join(f'{r["copy_acc"]:.3f}' for r in pm))
            print(f'{tag}: switch continuous {c["switch"]:.3f} teleport {t["switch"]:.3f} '
                  f'wake_true {wt["switch"]:.3f} wake_dec {base["wake_dec"]["switch"]:.3f}', flush=True)

    write_rows(out / 'groundtruth_L2.csv', l2_rows)
    write_rows(out / 'groundtruth_L3.csv', l3_rows)
    ok = all(c.startswith('PASS') for c in checks)
    (out / 'groundtruth_checks.txt').write_text('\n'.join(checks + [f'SELFTEST {"PASS" if ok else "FAIL"}']) + '\n')
    print('SELFTEST', 'PASS' if ok else 'FAIL', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--checkpoint')
    ap.add_argument('--arena', choices=['s2', 'rooms'])
    ap.add_argument('--data-root', required=True, help='holds symmetry/s2 and compartment/{translation,rotation}')
    ap.add_argument('--n-train', type=int, default=100)
    ap.add_argument('--n-test', type=int, default=30)
    ap.add_argument('--n-rollouts', type=int, default=40)
    ap.add_argument('--rollout-len', type=int, default=200)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    if a.selftest:
        raise SystemExit(0 if selftest(a) else 1)
    run_network(a)


if __name__ == '__main__':
    main()
