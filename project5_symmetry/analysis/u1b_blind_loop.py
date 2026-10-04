#!/usr/bin/env python3
"""U1b: closed-loop navigation that depends on the learned map, and a paired-goal anchoring test.

Why. In U1 an untrained full-heading pRNN_th reached the goal 0.79 of the time (q readout): the
current view plus heading identifies the optimal action, so behaviour reflected the inputs, not
the map. Here every decision is made without a view.

Design (all helpers not defined here are imported from u1_closed_loop and were verified there)
  Blanking. The view is replaced by zeros. Zeros are the networks' own 'no view' input: the
    theta rollout of pRNN_th (_rollout_from_anchors) feeds a zero observation with the actions
    for k = 5 steps, so a zero view is in the training distribution for up to 5 steps. No real
    view is all zeros (the agent's own floor cell is always rendered); the self-test checks it.
  Glimpse schedule. Step t shows the real view when t % PERIOD == 0 (PERIOD = K + 1, K = 5).
    On a view step the agent does not choose: it stops (MiniGrid action 3, speed 0) and looks.
    On the K blank steps after it, the agent chooses with the readout. Each decision is made 1..K
    steps after the last view, so the agent must hold the view and integrate its own actions.
    K = 5 is the longest blank span the networks saw in training. A memoryless policy on
    (view, encoded heading) sees only (blank, heading) at every decision.
  Readout data. N_TRAJ random-walk trajectories generated on the verified env tables with the
    dataset's action probabilities (PAPER_ACTION_PROBS: L .15, R .15, F .6, stop .1) and uniform
    start, the same distribution as generate_trajectories.collect_trajectory, except that view
    steps are forced stops (as in the closed loop). Each trajectory is used with its three
    rotations, sharing one h0 (U1 showed this is needed for exact weights on aliased states).
    The readout is the U1 q readout (ridge to gamma**d(next(s, a)), gamma 0.9, greedy), fitted
    on blank-step probes of 90 base trajectories x 4 and tested on 30 held-out ones x 4.
    U1's logit readout failed its ground truth and is not used.
  Closed loop. The U1 starts (50 base starts x 4 rotations, shared h0). Single-goal test: goal 1
    = GOAL1, T_SINGLE steps (60 decisions). Paired test: reach any image of goal 1 (outcome e1),
    then with the goal-2 readout any image of goal 2 (outcome e2), T_PAIR steps.
  Paired-goal geometry. In this harness an exactly folded agent is equivariant: a start rotated
    by g gives a trial rotated by g, and each choice goes to the nearest image. So folding does
    not predict independent errors; it predicts e2 - e1 = the rotation of the goal-2 image that
    is nearest to goal 1. GOAL2['far'] is chosen (scan_pair_goals, geometry only) so that the
    goal-2 image nearest to goal 1 is its 180-degree image, under C2 and under C4:
        anchoring (one rotated frame for the whole trial)  -> e2 == e1        ('matched')
        folding (nearest image at each choice)             -> e2 == e1 + 2    ('offset2')
    GOAL2['near'] is that 180-degree image itself: there both hypotheses predict e2 == e1, which
    shows that a matched rotation alone does not imply anchoring. Both designs share one image
    set, so a folded network's behaviour is identical in the two; only the labels differ.
  Ground truth (--selftest; rules in GT_RULES, declared before any run). One-hot features of the
    true state (oracle), the C2 and C4 canonical states, a memoryless (view, heading) policy, a
    uniform random-action policy (the chance level), and an anchored oracle (true state rotated
    by one random group element per trial) for the paired test.

Peak memory per process: probes 480 x 200 x 500 x 4 B = 192 MB plus sklearn's float64 copies in
the ridge fits; U1's identical layout measured 1.54 GB. One network per process; each process
writes only its own files under OUT/jobs.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import u1_closed_loop as u1  # noqa: E402
from project5_symmetry.analysis.u1_closed_loop import (HD, N_BASE, POS, S, NetPolicy, Readout,  # noqa: E402
                                                       build_tables, check_trajs, consistency, goal_images,
                                                       goal_tables, load_trajs, make_starts, quotient_state,
                                                       rot_state, untrained_model, write_csv)
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.arena import FORWARD, PAPER_ACTION_PROBS, STOP  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402

K = 5
PERIOD = K + 1
T_SINGLE, T_PAIR = 72, 144          # 60 and 120 decisions
T_TRAJ = 200
N_TRAJ, N_TEST = 120, 30
BATCH = 50
GOAL1 = u1.GOAL                      # (2, 1), as in U1
GOAL2 = {"far": (15, 16), "near": (4, 3)}   # top of scan_pair_goals (margin 11; geometry only)
TRAJ_SEED, RAND_SEED, ANCHOR_SEED, PROBE_SEED = 4242, 99, 7, 0
ROOT = Path.home() / "symm"
OUT = ROOT / "results" / "checks" / "u1b"
VIS = np.arange(T_TRAJ) % PERIOD == 0

GT_RULES = {  # declared before any run
    "single_oracle": "f_true >= 0.95",
    "single_c2": "f_true + f_180 >= 0.90 and 0.40 <= f_true / (f_true + f_180) <= 0.60",
    "single_c4": "reached >= 0.90 and every image share of reached in [0.15, 0.35]",
    "single_memoryless": "f_true <= random f_true + 0.10 and reached <= random reached + 0.10",
    "pair_oracle": "J[0][0] / n_ep >= 0.90 (far and near)",
    "pair_anchored": "matched >= 0.90 (far and near)",
    "pair_c2": "far: offset2 >= 0.90; near: matched >= 0.90",
    "pair_c4": "far: offset2 >= 0.90; near: matched >= 0.90",
}
PREDICTIONS = """U1b declared predictions (written before any network was scored)
P1  trained full networks clearly beat untrained ones: in each arena, mean f_true(trained full)
    - mean f_true(untrained) >= 0.20, and min f_true(trained full) > max f_true(untrained).
P2  axis and const still split their errors by their invariance group:
    s2 axis, s2 const, s4 axis: f_true / (f_true + f_180) in [0.40, 0.60] and
      f_90 + f_270 <= 0.10 x reached;
    s4 const: every image share of reached in [0.15, 0.35].
P3  untrained networks fall to the memoryless level: mean f_true(untrained) <= memoryless f_true
    + 0.10 in the same arena (memoryless from u1b_groundtruth.csv).
Paired test (far design): folded networks (axis, const) show the folding signature e2 == e1 + 2
    in >= 0.80 of both-reached trials, not the anchoring signature e2 == e1; full networks give
    (e1, e2) == (0, 0) in >= 0.80 of trials.
"""

IMG1, OF1 = goal_images(GOAL1)
OF2 = {k: goal_images(g)[1] for k, g in GOAL2.items()}
NAMES = u1.NAMES


# ── geometry ─────────────────────────────────────────────────────────────────

def cell_target(cell):
    a = np.full(S, -1)
    a[(POS == np.asarray(cell)).all(1)] = 0
    return a


def optimal_path_states(NEXT, tab, starts):
    """Every state on any optimal path from `starts` to the target (all ties followed)."""
    seen, front = set(), set(int(s) for s in starts)
    while front:
        seen |= front
        nxt = set()
        for s in front:
            if tab["d"][s] == 0:
                continue
            for a in np.where(tab["opt"][s])[0]:
                t = int(NEXT[s, a])
                if t not in seen:
                    nxt.add(t)
        front = nxt
    return np.array(sorted(seen))


def pair_geometry(NEXT, g2):
    """For goal 2 = g2: distance from goal 1 (min over arrival headings) to each goal-2 image,
    and whether every optimal path from goal 1 to the true goal 2 avoids the other goal-2 images."""
    img2, of2 = goal_images(g2)
    g1_states = np.where((POS == np.asarray(GOAL1)).all(1))[0]
    dist = []
    for k in range(4):
        dist.append(int(goal_tables(NEXT, cell_target(img2[k]))["d"][g1_states].min()))
    path = optimal_path_states(NEXT, goal_tables(NEXT, of2), g1_states)
    clean = bool((of2[path] <= 0).all())
    return img2, of2, dist, clean


def scan_pair_goals():
    """Geometry only (no network). Candidate far goals: off both diagonals, images disjoint from
    goal 1's images; the 180-degree image nearest to goal 1 under C2 and C4 with margin >= 4;
    every optimal path from goal 1 to the far goal and to its 180-degree image ('near') clean."""
    _, NEXT = build_tables("s4")
    g1 = {tuple(x) for x in IMG1}
    rows = []
    for c in range(1, 19):
        for r in range(1, 19):
            if c == r or c + r == 19:
                continue
            img2, _, dist, clean_far = pair_geometry(NEXT, (c, r))
            if g1 & {tuple(x) for x in img2}:
                continue
            margin = min(dist[0], dist[1], dist[3]) - dist[2]
            if margin < 4 or not clean_far:
                continue
            _, _, _, clean_near = pair_geometry(NEXT, tuple(img2[2]))
            if clean_near:
                rows.append({"far_col": c, "far_row": r, "near_col": int(img2[2][0]), "near_row": int(img2[2][1]),
                             "d_true": dist[0], "d_90": dist[1], "d_180": dist[2], "d_270": dist[3],
                             "margin": margin})
    write_csv(OUT / "u1b_pair_goal_scan.csv", rows)
    rows.sort(key=lambda x: (-x["margin"], x["far_col"], x["far_row"]))
    for x in rows[:10]:
        print(x, flush=True)
    print(f"{len(rows)} candidates; current GOAL2 = {GOAL2}", flush=True)


# ── trajectories and features ─────────────────────────────────────────────────

def gen_trajs(NEXT):
    """(4 n, T) states and actions: random walks with forced stops on view steps, and their
    three rotations (rotation-major); tid = base trajectory."""
    rng = np.random.default_rng(TRAJ_SEED)
    p = np.array(PAPER_ACTION_PROBS[:4], float)
    p /= p.sum()
    acts = rng.choice(4, size=(N_TRAJ, T_TRAJ), p=p)
    acts[:, VIS] = STOP
    st = np.empty((N_TRAJ, T_TRAJ), np.int64)
    st[:, 0] = rng.integers(S, size=N_TRAJ)
    for t in range(T_TRAJ - 1):
        st[:, t + 1] = NEXT[st[:, t], acts[:, t]]
    states = np.concatenate([rot_state(st, k) for k in range(4)])
    return states, np.tile(acts, (4, 1)), np.tile(np.arange(N_TRAJ), 4)


def onehot_n(idx, n):
    idx = np.asarray(idx).ravel()
    return sparse.csr_matrix((np.ones(len(idx), np.float32), (np.arange(len(idx)), idx)), shape=(len(idx), n))


def raw_act(states, acts):
    hd = torch.nn.functional.one_hot(torch.from_numpy(HD[states]), 4).float()
    return torch.cat([torch.from_numpy((acts == FORWARD).astype(np.float32))[..., None], hd], -1)


@torch.no_grad()
def net_probes(model, hd_mode, states, acts, tid, OBS):
    """Decision-state probe at every step (U1 definition) with zero views on blank steps."""
    cell, H = model.rnn.cell, model.rnn.cell.hidden_size
    h0_all = torch.rand(int(tid.max()) + 1, H, generator=torch.Generator().manual_seed(PROBE_SEED))
    h0_all *= model.rnn.hidden_init_sigma
    vis = torch.from_numpy(VIS.astype(np.float32))[None, :, None]
    out = []
    for b in range(0, len(states), BATCH):
        st, ac = states[b:b + BATCH], acts[b:b + BATCH]
        obs = torch.from_numpy(OBS[st]) * vis
        raw = raw_act(st, ac)
        h0 = h0_all[torch.from_numpy(tid[b:b + BATCH])]
        h_all = model._forward_main_trajectory(obs, apply_hd(raw, hd_mode), state=h0)
        h_prev = torch.cat([h0[:, None], h_all[:, :-1]], 1).reshape(-1, H)
        probe = raw.clone()
        probe[..., 0] = 0.0
        x = torch.cat([obs, apply_hd(probe, hd_mode)], -1).reshape(-1, obs.shape[-1] + 5)
        p, _ = cell(x, torch.zeros_like(h_prev), (h_prev, 0))
        out.append(p.numpy())
    return np.concatenate(out)


class Net(NetPolicy):
    def probe(self, s, obs, hd, vis):
        return super().probe(s, obs, hd)


class OneHot:
    """Features = one-hot of fn(states, vis); fn sees all B episodes at once."""

    def __init__(self, fn, n):
        self.fn, self.n = fn, n

    def reset(self, h0):
        pass

    def probe(self, s, obs, hd, vis):
        return onehot_n(self.fn(s, vis), self.n)

    def commit(self, s, obs, hd, a):
        pass


class RandomReadout:
    def __init__(self):
        self.rng = np.random.default_rng(RAND_SEED)

    def act(self, X):
        return self.rng.integers(0, 3, X.shape[0])


# ── closed loop ───────────────────────────────────────────────────────────────

def run_loop(policy, readouts, img_ofs, starts, h0, OBS, NEXT, T):
    """Phase p uses readouts[p] and ends on entering an image of img_ofs[p]. View steps stop."""
    B, P = len(starts), len(readouts)
    s, ph = starts.copy(), np.zeros(B, int)
    out, stp = np.full((B, P), -1), np.full((B, P), -1)
    zero = np.zeros((B, OBS.shape[1]), np.float32)
    policy.reset(h0)
    for t in range(T):
        vis = t % PERIOD == 0
        obs = OBS[s] if vis else zero
        a = np.full(B, STOP)
        if not vis:
            X = policy.probe(s, obs, HD[s], vis)
            for p in range(P):
                m = np.where(ph == p)[0]
                if len(m):
                    a[m] = readouts[p].act(X[m])
        policy.commit(s, obs, HD[s], a)
        s = np.where(ph < P, NEXT[s, a], s)
        for p in range(P):
            k = img_ofs[p][s]
            hit = (ph == p) & (k >= 0)
            out[hit, p], stp[hit, p] = k[hit], t + 1
            ph[hit] += 1
        if (ph == P).all():
            break
    return out, stp


def single_metrics(out):
    o = out[:, 0]
    n = len(o)
    row = {f"f_{NAMES[k]}": round(float((o == k).mean()), 4) for k in NAMES}
    row.update(n_ep=n, c2_consistent=round(consistency(o, 2), 4), c4_consistent=round(consistency(o, 1), 4))
    return row


def pair_metrics(out):
    e1, e2 = out[:, 0], out[:, 1]
    both = (e1 >= 0) & (e2 >= 0)
    nb = int(both.sum())
    row = {"n_ep": len(e1), "f_both": round(nb / len(e1), 4)}
    if nb:
        a, b = e1[both], e2[both]
        p1, p2 = np.bincount(a, minlength=4) / nb, np.bincount(b, minlength=4) / nb
        row.update(matched=round(float((a == b).mean()), 4), offset2=round(float((b == (a + 2) % 4).mean()), 4),
                   indep_matched=round(float((p1 * p2).sum()), 4),
                   indep_offset2=round(float((p1 * np.roll(p2, -2)).sum()), 4))
    else:
        row.update(matched="", offset2="", indep_matched="", indep_offset2="")
    for i in range(4):
        for j in range(4):
            row[f"J{i}{j}"] = int(((e1 == i) & (e2 == j)).sum())
    return row


# ── fit and score one feature set ────────────────────────────────────────────

def split(tid):
    ids = np.random.default_rng(TRAJ_SEED).permutation(np.unique(tid))
    return np.isin(tid, ids[:N_TEST])


def fit_readouts(X, s_all, tid_all, t_all, tabs):
    test = split(tid_all)
    dec = ~VIS[t_all]
    ro = {}
    for name, (tab, of) in tabs.items():
        tr = np.where(~test & dec & (of[s_all] < 0))[0]
        ro[name] = Readout("q", tab).fit(X[tr], s_all[tr])
    te = np.where(test & dec & (OF1[s_all] < 0))[0]
    pred = ro["g1"].act(X[te])
    ok = tabs["g1"][0]["opt"][s_all[te], pred]
    acc = {"n_train": int((~test & dec & (OF1[s_all] < 0)).sum()), "n_test": len(te),
           "acc_set": round(float(ok.mean()), 4)}
    for j in range(1, PERIOD):
        m = t_all[te] % PERIOD == j
        acc[f"acc_j{j}"] = round(float(ok[m].mean()), 4)
    return ro, acc


def score(info, policy, ro, acc, starts, h0, OBS, NEXT, pairs=True):
    srows, prows, eps = [], [], []
    out, stp = run_loop(policy, [ro["g1"]], [OF1], starts, h0, OBS, NEXT, T_SINGLE)
    r = dict(info, **acc, **single_metrics(out))
    reached = out[:, 0] >= 0
    r["mean_steps"] = round(float(stp[reached, 0].mean()), 2) if reached.any() else ""
    srows.append(r)
    for e in range(len(starts)):
        eps.append(dict(info, test="single", episode=e, start_state=int(starts[e]), e1=NAMES[int(out[e, 0])], e2=""))
    line = " ".join(f"{k}={r['f_' + k]:.3f}" for k in ("true", "90", "180", "270", "none"))
    print(f"  {info} single acc={acc.get('acc_set', '')} {line}", flush=True)
    if pairs:
        for design in ("far", "near"):
            out, _ = run_loop(policy, [ro["g1"], ro[design]], [OF1, OF2[design]], starts, h0, OBS, NEXT, T_PAIR)
            pr = dict(info, design=design, **pair_metrics(out))
            prows.append(pr)
            for e in range(len(starts)):
                eps.append(dict(info, test=f"pair_{design}", episode=e, start_state=int(starts[e]),
                                e1=NAMES[int(out[e, 0])], e2=NAMES[int(out[e, 1])]))
            print(f"  {info} pair_{design} f_both={pr['f_both']} matched={pr['matched']} "
                  f"offset2={pr['offset2']} indep_matched={pr['indep_matched']}", flush=True)
    return srows, prows, eps


def goal_tabs(NEXT):
    return {"g1": (goal_tables(NEXT, OF1), OF1),
            **{d: (goal_tables(NEXT, OF2[d]), OF2[d]) for d in GOAL2}}


# ── self-test and ground truth ────────────────────────────────────────────────

def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
        ok &= bool(cond)

    OUT.mkdir(parents=True, exist_ok=True)
    print(PREDICTIONS, flush=True)
    for k, v in GT_RULES.items():
        print(f"GT rule {k}: {v}", flush=True)
    gt_single, gt_pair, gt_eps = [], [], []
    for cond in ("s2", "s4"):
        OBS, NEXT = build_tables(cond)
        tabs = goal_tabs(NEXT)
        for k in (1, 2, 3):
            check(f"{cond}: dynamics commute with rot90^{k}",
                  all(np.array_equal(NEXT[rot_state(np.arange(S), k), a], rot_state(NEXT[:, a], k)) for a in range(4)))
        dv, bad = check_trajs(load_trajs(cond, 20), OBS, NEXT)
        check(f"{cond}: env tables match 20 dataset trajectories", dv == 0 and bad == 0, f"view diff {dv}, {bad} bad")
        check(f"{cond}: no real view is all zeros (blank is distinct)", float(np.abs(OBS).max(1).min()) > 0,
              f"min over states of max |view| = {float(np.abs(OBS).max(1).min()):.3f}")
        for d, g2 in GOAL2.items():
            img2, of2, dist, clean = pair_geometry(NEXT, g2)
            check(f"{cond}: goal 2 '{d}' {g2}: images disjoint from goal 1's",
                  not ({tuple(x) for x in IMG1} & {tuple(x) for x in img2}), str(img2.tolist()))
            check(f"{cond}: goal 2 '{d}': every optimal path from goal 1 avoids its other images", clean,
                  f"distances from goal 1 to images 0/90/180/270 = {dist}")
        states, acts, tid = gen_trajs(NEXT)
        check(f"{cond}: generated trajectories follow the env table",
              bool((NEXT[states[:, :-1], acts[:, :-1]] == states[:, 1:]).all()))
        s_all, tid_all = states.ravel(), np.repeat(tid, T_TRAJ)
        t_all = np.tile(np.arange(T_TRAJ), len(states))
        starts, h0 = make_starts(500)
        _, vid = np.unique(OBS, axis=0, return_inverse=True)
        vid = vid.ravel()
        nv = int(vid.max()) + 1
        feats = {
            "oracle": (lambda s, vis: s, S),
            "c2": (lambda s, vis: quotient_state(s, "c2"), S),
            "c4": (lambda s, vis: quotient_state(s, "c4"), S),
            "memoryless": (lambda s, vis: np.where(vis, vid[s], nv) * 4 + HD[s], (nv + 1) * 4),
        }
        fitted = {}
        for name, (fn, n) in feats.items():
            vis_all = VIS[t_all]
            X = onehot_n(fn(s_all, vis_all) if name == "memoryless" else fn(s_all, None), n)
            ro, acc = fit_readouts(X, s_all, tid_all, t_all, tabs)
            fitted[name] = ro
            sr, pr, ep = score({"arena": cond, "kind": f"gt_{name}"}, OneHot(fn, n), ro, acc, starts, h0, OBS, NEXT,
                               pairs=name in ("oracle", "c2", "c4"))
            gt_single += sr
            gt_pair += pr
            gt_eps += ep
        sr, _, ep = score({"arena": cond, "kind": "gt_random"}, OneHot(lambda s, vis: s, S),
                          {"g1": RandomReadout()}, {}, starts, h0, OBS, NEXT, pairs=False)
        gt_single += sr
        gt_eps += ep
        for grp, elems in (("c2", [0, 2]), ("c4", [0, 1, 2, 3])):
            g_ep = np.random.default_rng(ANCHOR_SEED).choice(elems, len(starts))
            pol = OneHot(lambda s, vis, g=g_ep: rot_state(s, -g), S)
            _, pr, ep = score({"arena": cond, "kind": f"gt_anchored_{grp}"}, pol, fitted["oracle"], {}, starts, h0,
                              OBS, NEXT, pairs=True)
            gt_pair += pr
            gt_eps += ep
    # Network check: closed-loop stepping with zero views reproduces the batch probes.
    OBS, NEXT = build_tables("s2")
    states, acts, tid = gen_trajs(NEXT)
    m = model_from_checkpoint(torch.load(ROOT / "runs_l40s/j1_main/s2/full/seed_20/ckpt_final.pt",
                                         map_location="cpu", weights_only=False), torch.device("cpu"))
    P = net_probes(m, "full", states[:1], acts[:1], tid[:1], OBS)
    h0 = torch.rand(1, m.rnn.cell.hidden_size, generator=torch.Generator().manual_seed(PROBE_SEED))
    h0 *= m.rnn.hidden_init_sigma
    pol = Net(m, "full")
    pol.reset(h0)
    dmax = 0.0
    with torch.no_grad():
        for t in range(T_TRAJ):
            s = states[0, t:t + 1]
            obs = OBS[s] if VIS[t] else np.zeros((1, OBS.shape[1]), np.float32)
            dmax = max(dmax, float(np.abs(pol.probe(s, obs, HD[s], VIS[t]) - P[t:t + 1]).max()))
            pol.commit(s, obs, HD[s], acts[0, t:t + 1])
    check("closed-loop stepping with zero views reproduces the batch probes", dmax < 1e-5, f"max diff {dmax:.2e}")

    # Ground-truth verdicts.
    def srow(cond, kind):
        return next(r for r in gt_single if r["arena"] == cond and r["kind"] == kind)

    def prow(cond, kind, d):
        return next(r for r in gt_pair if r["arena"] == cond and r["kind"] == kind and r["design"] == d)

    for cond in ("s2", "s4"):
        o, c2, c4, ml, rd = (srow(cond, f"gt_{k}") for k in ("oracle", "c2", "c4", "memoryless", "random"))
        tc = c2["f_true"] + c2["f_180"]
        r4 = 1 - c4["f_none"]
        checks = {
            "single_oracle": o["f_true"] >= 0.95,
            "single_c2": tc >= 0.90 and 0.40 <= c2["f_true"] / tc <= 0.60,
            "single_c4": r4 >= 0.90 and all(0.15 <= c4[f"f_{k}"] / r4 <= 0.35 for k in ("true", "90", "180", "270")),
            "single_memoryless": ml["f_true"] <= rd["f_true"] + 0.10
            and (1 - ml["f_none"]) <= (1 - rd["f_none"]) + 0.10,
        }
        for d in GOAL2:
            po = prow(cond, "gt_oracle", d)
            checks[f"pair_oracle_{d}"] = po["J00"] / po["n_ep"] >= 0.90
            for grp in ("c2", "c4"):
                checks[f"pair_anchored_{grp}_{d}"] = (prow(cond, f"gt_anchored_{grp}", d)["matched"] or 0) >= 0.90
                key = "offset2" if d == "far" else "matched"
                checks[f"pair_{grp}_{d}"] = (prow(cond, f"gt_{grp}", d)[key] or 0) >= 0.90
        for name, v in checks.items():
            check(f"ground truth {cond} {name}", v)
    write_csv(OUT / "u1b_groundtruth_single.csv", gt_single)
    write_csv(OUT / "u1b_groundtruth_pair.csv", gt_pair)
    write_csv(OUT / "u1b_groundtruth_episodes.csv", gt_eps)
    if ok:
        with open(OUT / "u1b_predictions.txt", "w") as f:
            f.write(f"written {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by u1b_blind_loop.py --selftest, "
                    f"before any network job\n\n{PREDICTIONS}")
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


# ── networks ─────────────────────────────────────────────────────────────────

def run_job(spec):
    if not (OUT / "u1b_predictions.txt").exists():
        raise SystemExit("predictions file missing: run --selftest (and pass it) first")
    cond, hd, seed = spec.split("/")
    seed = int(seed)
    OBS, NEXT = build_tables(cond)
    tabs = goal_tabs(NEXT)
    if hd == "untrained":
        model, hd_mode, kind, path = untrained_model(seed), "full", "untrained", f"untrained(seed {seed})"
    else:
        path = ROOT / f"runs_l40s/j1_main/{cond}/{hd}/seed_{seed:02d}/ckpt_final.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["meta"].get("hd_mode") != hd or ck["meta"].get("condition") != cond:
            raise SystemExit(f"checkpoint meta {ck['meta']} does not match {spec}")
        model, hd_mode, kind = model_from_checkpoint(ck, torch.device("cpu")), hd, "trained"
    states, acts, tid = gen_trajs(NEXT)
    X = net_probes(model, hd_mode, states, acts, tid, OBS)
    s_all, tid_all = states.ravel(), np.repeat(tid, T_TRAJ)
    t_all = np.tile(np.arange(T_TRAJ), len(states))
    ro, acc = fit_readouts(X, s_all, tid_all, t_all, tabs)
    del X
    starts, h0 = make_starts(model.rnn.cell.hidden_size)
    info = {"arena": cond, "kind": kind, "hd_mode": hd_mode, "seed": seed}
    sr, pr, ep = score(info, Net(model, hd_mode), ro, acc, starts, h0, OBS, NEXT)
    for r in sr + pr:
        r["path"] = str(path)
    tag = f"{cond}_{hd}_{seed}"
    write_csv(OUT / "jobs" / f"{tag}_single.csv", sr)
    write_csv(OUT / "jobs" / f"{tag}_pair.csv", pr)
    write_csv(OUT / "jobs" / f"{tag}_episodes.csv", ep)


def _agg(rows, keys, group):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[g] for g in group), []).append(r)
    out = []
    for gk, rs in sorted(groups.items()):
        row = dict(zip(group, gk), n_networks=len(rs), seeds=" ".join(sorted(str(r["seed"]) for r in rs)))
        for k in keys:
            v = np.array([float(r[k]) if r[k] != "" else np.nan for r in rs])
            row[f"{k}_mean"] = round(float(np.nanmean(v)), 4) if np.isfinite(v).any() else ""
            row[f"{k}_min"] = round(float(np.nanmin(v)), 4) if np.isfinite(v).any() else ""
            row[f"{k}_max"] = round(float(np.nanmax(v)), 4) if np.isfinite(v).any() else ""
        out.append(row)
    return out


def summarize():
    def read(suffix):
        rows = []
        for p in sorted((OUT / "jobs").glob(f"*_{suffix}.csv")):
            with open(p) as f:
                rows += list(csv.DictReader(f))
        return rows

    single, pair = read("single"), read("pair")
    write_csv(OUT / "u1b_networks_single.csv", single)
    write_csv(OUT / "u1b_networks_pair.csv", pair)
    ks = ["acc_set"] + [f"acc_j{j}" for j in range(1, PERIOD)] + [f"f_{k}" for k in ("true", "90", "180", "270", "none")] \
        + ["c2_consistent", "c4_consistent"]
    ss = _agg(single, ks, ("arena", "kind", "hd_mode"))
    ps = _agg(pair, ["f_both", "matched", "offset2", "indep_matched", "indep_offset2"] +
              [f"J{i}{j}" for i in range(4) for j in range(4)], ("arena", "kind", "hd_mode", "design"))
    write_csv(OUT / "u1b_summary_single.csv", ss)
    write_csv(OUT / "u1b_summary_pair.csv", ps)
    for r in ss:
        print(f"{r['arena']} {r['kind']:9s} {r['hd_mode']:6s} n={r['n_networks']:2d} acc={r['acc_set_mean']:.3f} "
              + " ".join(f"j{j}={r[f'acc_j{j}_mean']:.2f}" for j in range(1, PERIOD)) + " | "
              + " ".join(f"{k}={r[f'f_{k}_mean']:.3f}[{r[f'f_{k}_min']:.2f},{r[f'f_{k}_max']:.2f}]"
                         for k in ("true", "90", "180", "270", "none")), flush=True)
    for r in ps:
        print(f"{r['arena']} {r['kind']:9s} {r['hd_mode']:6s} {r['design']:4s} n={r['n_networks']:2d} "
              f"f_both={r['f_both_mean']} matched={r['matched_mean']}[{r['matched_min']},{r['matched_max']}] "
              f"offset2={r['offset2_mean']}[{r['offset2_min']},{r['offset2_max']}] "
              f"indep_matched={r['indep_matched_mean']} indep_offset2={r['indep_offset2_mean']}", flush=True)
    print(f"wrote u1b_networks_single.csv ({len(single)}), u1b_networks_pair.csv ({len(pair)}), "
          f"u1b_summary_single.csv ({len(ss)}), u1b_summary_pair.csv ({len(ps)}) in {OUT}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scan-pair-goals", action="store_true")
    ap.add_argument("--job")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.scan_pair_goals:
        scan_pair_goals()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.job:
        run_job(a.job)
    if a.summarize:
        summarize()


if __name__ == "__main__":
    main()
