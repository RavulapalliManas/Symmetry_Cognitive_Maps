#!/usr/bin/env python3
"""U1: does the fold produce rodent-like rotational errors in closed-loop navigation?

Disoriented rats in a rectangle choose the correct corner and its 180-degree image about equally
often (Margules & Gallistel 1988, via Cheng's review). Under the axis and const heading encodings
the trained pRNN_th hidden state is identical for a position and its rotated image (the fold).
This script asks whether the fold gives the same error pattern in closed-loop behaviour, and
whether the invariance group of the heading signal sets which goal images the agent confuses.

Declared predictions (fixed before any network was scored):
  full                 reaches the true goal
  s2 axis, s2 const    true goal or its 180-degree image, about half each
  s4 const             any of the four rotated images, about a quarter each
  s4 axis              true goal or its 180-degree image only; almost never 90/270
  s4 parity            mostly correct; some 90/270 errors

Method
  Environment. The real SymmetryArena (srsa_reference.make_env). OBS[s] and NEXT[s, a] are built
    by calling the env's own gen_obs() and step() at every (cell, heading) state and action
    0..3; the self-test checks both against stored dataset trajectories.
    State id s = ((col - 1) * 18 + (row - 1)) * 4 + heading, heading 0=E 1=S 2=W 3=N.
  Goal. GOAL = (col 2, row 1), next to a corner and off both diagonals, so its four C4 images
    are distinct cells. Among all off-diagonal cells it has the fewest exact optimal paths that
    enter another image first (2.81% of non-image starts; --scan-goals, u1_goal_scan.csv); that
    is the geometric floor for 'wrong image' outcomes. A first try that made decoy cells
    impassable removed the floor but made every C4-aliased policy refuse to enter any image.
    Image k = run_phase_decoding.rot90 applied k times: k=0 'true', 1 '90', 2 '180', 3 '270'.
    rot90 maps heading h to (h - 1) mod 4; the self-test checks that this maps views onto views.
  Optimal actions. Shortest path (number of actions) to the goal cell, any heading, over the
    env's moves {left, right, forward}. Stop is never optimal. Ties broken F > L > R for the single-label readout; accuracy is
    scored against the full optimal set (acc_set) and the single label (acc_label).
  Decision state ('probe'). The pRNN_th input at step t is (obs_t, [speed of action t, encoded
    heading_t]), so h_t already contains the action being chosen. The decision state is one cell
    step from h_{t-1} with obs_t, encoded heading_t and speed 0 (speed 0 is in-distribution:
    left, right and stop all carry it). After the action is chosen, h_t is recomputed with its
    real speed. The same probe is computed on the dataset trajectories to fit the readout.
  Readout data. N_TRAJ dataset trajectories (pos, heading, speed only), each with its three
    rotations (rot90^k of every state, same egocentric actions; views and actions rebuilt from
    the verified tables). A trajectory and its rotations share one initial hidden state, so the
    readout sees aliased states with exactly equal weight; without this, per-state visitation
    imbalance makes even the exact quotient policy loop (ground truth (b) reached 0.83).
    Train on 90 base trajectories x 4, test on 30 held-out base trajectories x 4. States on any
    goal image cell are excluded. StandardScaler first.
  Readouts.
    logit  multinomial logistic regression (C=1) to the optimal action (the specified readout).
    q      ridge regression (alpha=1) to the discounted value GAMMA**d(next(s, a)) of each action,
           GAMMA=0.9; act greedily. Under state aliasing a least-squares value averages over the
           aliased states, and the greedy policy on that average goes to the nearest image.
  Closed loop. N_BASE random base starts (cell not a goal image, any heading), each run from all
    four rotations of itself (4 x N_BASE episodes); the four share one initial hidden state
    U(0, 0.1). The network runs online on its own observations and actions; action = argmax of
    the readout; the env steps; the outcome is the first goal image the agent enters within
    T_MAX actions, else 'none'. Starts and initial states are identical for every network.
  Ground truth (--selftest). One-hot features of (a) the true state, (b) the C2-canonical state
    (run_phase_decoding.canonical, group c2), (c) the C4-canonical state, through the same
    readouts and loop. Thresholds are in GT_RULES and were declared before any run.

Peak memory per process: probe states 480 x 200 x 500 x 4 B = 192 MB (float32), a scaled copy of
the 360-trajectory training part (144 MB), plus one 50-trajectory batch of h_{t-1} (20 MB).
One-hot features are sparse. Measured peak RSS of one network job: 1.54 GB (sklearn's float64
copies inside the fits). One network per process; each process writes only its own two files.

Usage (repo root):
  python project5_symmetry/analysis/u1_closed_loop.py --selftest
  python project5_symmetry/analysis/u1_closed_loop.py --job s4/axis/20      (or s2/untrained/0)
  python project5_symmetry/analysis/u1_closed_loop.py --summarize
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import canonical, orbit_and_phase, rot90  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.srsa_reference import make_env  # noqa: E402
from project5_symmetry.environments.arena import FORWARD  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

N = 18
S = N * N * 4
GOAL = (2, 1)
GAMMA = 0.9
T_MAX = 60
N_BASE = 50
N_TRAJ, N_TEST = 120, 30
BATCH = 50
TRAJ_SEED, START_SEED, H0_SEED, PROBE_SEED = 12345, 2024, 777, 0
ROOT = Path.home() / "symm"
OUT = ROOT / "results" / "checks" / "u1"
NAMES = {-1: "none", 0: "true", 1: "90", 2: "180", 3: "270"}
GT_RULES = {  # declared before any run
    "oracle": "f_true >= 0.95",
    "c2": "f_true + f_180 >= 0.90 and 0.40 <= f_true / (f_true + f_180) <= 0.60",
    "c4": "reached >= 0.90 and every image share of reached in [0.15, 0.35]",
}
POSCTRL_RULE = "mean f_true of trained full networks >= 0.80 in each arena"

ALL = np.arange(S)
POS = np.stack([ALL // 4 // N + 1, ALL // 4 % N + 1], 1)      # (S, 2) MiniGrid (col, row)
HD = ALL % 4


def sid(c, r, h):
    return ((np.asarray(c) - 1) * N + (np.asarray(r) - 1)) * 4 + np.asarray(h)


def rot_pos(p, k):
    for _ in range(int(k) % 4):
        p = rot90(p, N)
    return p


def rot_state(s, k):
    """Rotate states by k quarter turns (rot90^k); k may be a scalar or per-state array."""
    s = np.asarray(s)
    k = np.broadcast_to(np.asarray(k) % 4, s.shape)
    out = np.empty_like(s)
    for kk in range(4):
        m = k == kk
        if m.any():
            p = rot_pos(POS[s[m]], kk)
            out[m] = sid(p[:, 0], p[:, 1], (HD[s[m]] - kk) % 4)
    return out


def goal_images(goal):
    """(4, 2) image cells of `goal` and (S,) image index of every state's cell (-1: none)."""
    img = np.array([rot_pos(np.array([goal]), k)[0] for k in range(4)])
    cell = np.full((N + 2, N + 2), -1)
    for k, (c, r) in enumerate(img):
        cell[c, r] = k
    return img, cell[POS[:, 0], POS[:, 1]]


IMG, IMG_OF = goal_images(GOAL)


def quotient_state(s, group):
    """Canonical representative of each state under group c1 / c2 / c4 (position and heading)."""
    if group == "c1":
        return np.asarray(s)
    _, phase = orbit_and_phase(POS[s], group, N)
    return rot_state(s, phase * (2 if group == "c2" else 1))


# ── environment tables ────────────────────────────────────────────────────────

def build_tables(cond):
    env = make_env(cond)
    inner = env.unwrapped
    env.reset(seed=0)
    OBS = np.empty((S, 147), np.float32)
    NEXT = np.empty((S, 4), np.int64)
    for s in range(S):
        c, r, h = int(POS[s, 0]), int(POS[s, 1]), int(HD[s])
        inner.agent_pos, inner.agent_dir = np.array([c, r]), h
        OBS[s] = env.observation(inner.gen_obs())["image"].reshape(-1).astype(np.float32) / 255.0
        for a in range(4):
            inner.agent_pos, inner.agent_dir, inner.step_count = np.array([c, r]), h, 0
            env.step(a)
            NEXT[s, a] = sid(int(inner.agent_pos[0]), int(inner.agent_pos[1]), int(inner.agent_dir))
    return OBS, NEXT


def goal_tables(NEXT, img_of=None):
    """Shortest path (number of actions) to the true goal cell over left/right/forward."""
    img_of = IMG_OF if img_of is None else img_of
    d = np.full(S, np.inf)
    d[img_of == 0] = 0
    while True:
        nd = np.minimum(d, 1 + d[NEXT[:, :3]].min(1))
        if np.array_equal(nd, d):
            break
        d = nd
    assert np.isfinite(d).all()
    dn = d[NEXT[:, :3]]
    opt = dn == (d[:, None] - 1)                                  # (S, 3) optimal-action set
    best = np.where(opt[:, 2], 2, np.where(opt[:, 0], 0, 1))      # ties: F > L > R
    return {"d": d, "opt": opt, "best": best, "q": GAMMA ** dn}


def exact_policy_outcomes(NEXT, tab, img_of):
    """Run the exact table policy (no readout) from every non-image state: first image entered."""
    st = np.where(img_of < 0)[0]
    s, out = st.copy(), np.full(len(st), -1)
    for _ in range(T_MAX):
        s = np.where(out >= 0, s, NEXT[s, tab["best"][s]])
        new = (out < 0) & (img_of[s] >= 0)
        out[new] = img_of[s][new]
    return out


def scan_goals():
    """Pass-through of the exact optimal policy for every candidate goal cell off both diagonals.
    Geometry only (the transition table is identical in s2 and s4); no network is involved."""
    _, NEXT = build_tables("s4")
    rows = []
    for c in range(1, N + 1):
        for r in range(1, N + 1):
            if c == r or c + r == N + 1:
                continue
            _, img_of = goal_images((c, r))
            out = exact_policy_outcomes(NEXT, goal_tables(NEXT, img_of), img_of)
            rows.append({"col": c, "row": r, "f_other_image_first": round(float((out > 0).mean()), 4),
                         "f_none": round(float((out < 0).mean()), 4)})
    write_csv(OUT / "u1_goal_scan.csv", rows)
    rows.sort(key=lambda x: (x["f_other_image_first"], x["f_none"]))
    for x in rows[:12]:
        print(x, flush=True)
    print("current GOAL", GOAL, [x for x in rows if (x["col"], x["row"]) == GOAL])


def load_trajs(cond, n):
    files = sorted((ROOT / "data" / "symmetry" / cond).glob("traj_*.npz"))
    idx = np.random.default_rng(TRAJ_SEED).choice(len(files), n, replace=False)
    out = []
    for i in idx:
        z = np.load(files[i])
        out.append({k: z[k] for k in ("obs", "act_enc", "pos", "heading")})
    return out


def aug_states(trajs):
    """(4 n, T) states: each dataset trajectory and its three rotations (rot90^k of every state,
    same egocentric actions). These are valid trajectories because the dynamics commute with
    rot90 (self-test). Speeds are unchanged; tid is the base trajectory, shared by rotations."""
    T = trajs[0]["act_enc"].shape[0]
    base = np.stack([sid(t["pos"][:T, 0], t["pos"][:T, 1], t["heading"][:T]) for t in trajs]).astype(np.int64)
    speed = np.stack([t["act_enc"][:, 0] for t in trajs]).astype(np.float32)
    states = np.concatenate([rot_state(base, k) for k in range(4)])
    return states, np.tile(speed, (4, 1)), np.tile(np.arange(len(trajs)), 4)


def act_enc(states, speed):
    """SpeedHD (..., 5) = [speed, onehot(heading)], as generate_trajectories._encode_speed_hd."""
    hd = torch.nn.functional.one_hot(torch.from_numpy(HD[states]), 4).float()
    return torch.cat([torch.from_numpy(speed)[..., None], hd], -1)


def check_trajs(trajs, OBS, NEXT):
    """Max view mismatch and number of transitions the table cannot explain."""
    dv, bad = 0.0, 0
    for t in trajs:
        T = t["act_enc"].shape[0]
        s = sid(t["pos"][:, 0], t["pos"][:, 1], t["heading"])
        dv = max(dv, float(np.abs(t["obs"] - OBS[s]).max()))
        fwd = t["act_enc"][:, 0] == 1
        nxt = s[1:T + 1]
        ok = np.where(fwd, NEXT[s[:T], 2] == nxt,
                      (NEXT[s[:T], 0] == nxt) | (NEXT[s[:T], 1] == nxt) | (NEXT[s[:T], 3] == nxt))
        bad += int((~ok).sum())
    return dv, bad


# ── features: network probes and one-hot states ──────────────────────────────

def onehot(idx):
    idx = np.asarray(idx)
    return sparse.csr_matrix((np.ones(len(idx), np.float32), (np.arange(len(idx)), idx)), shape=(len(idx), S))


@torch.no_grad()
def net_probes(model, hd_mode, states, speed, tid, OBS):
    """Probe states for every (trajectory, t). Rotated copies share their base trajectory's h0,
    so an exactly folded network gives bit-identical probes for a state and its image."""
    cell, H = model.rnn.cell, model.rnn.cell.hidden_size
    h0_all = torch.rand(int(tid.max()) + 1, H, generator=torch.Generator().manual_seed(PROBE_SEED))
    h0_all *= model.rnn.hidden_init_sigma
    out = []
    for b in range(0, len(states), BATCH):
        obs = torch.from_numpy(OBS[states[b:b + BATCH]])
        raw = act_enc(states[b:b + BATCH], speed[b:b + BATCH])
        h0 = h0_all[torch.from_numpy(tid[b:b + BATCH])]
        h_all = model._forward_main_trajectory(obs, apply_hd(raw, hd_mode), state=h0)
        h_prev = torch.cat([h0[:, None], h_all[:, :-1]], 1).reshape(-1, H)
        probe = raw.clone()
        probe[..., 0] = 0.0
        x = torch.cat([obs, apply_hd(probe, hd_mode)], -1).reshape(-1, obs.shape[-1] + 5)
        p, _ = cell(x, torch.zeros_like(h_prev), (h_prev, 0))
        out.append(p.numpy())
    return np.concatenate(out)


class NetPolicy:
    def __init__(self, model, hd_mode):
        self.cell, self.hd_mode = model.rnn.cell, hd_mode

    def _x(self, obs, hd, speed):
        a = torch.zeros(len(hd), 5)
        a[:, 0] = torch.from_numpy(np.asarray(speed, np.float32))
        a[torch.arange(len(hd)), 1 + torch.from_numpy(np.asarray(hd))] = 1.0
        return torch.cat([torch.from_numpy(obs), apply_hd(a, self.hd_mode)], -1)

    def reset(self, h0):
        self.h = h0.clone()

    @torch.no_grad()
    def probe(self, s, obs, hd):
        p, _ = self.cell(self._x(obs, hd, np.zeros(len(hd))), torch.zeros_like(self.h), (self.h, 0))
        return p.numpy()

    @torch.no_grad()
    def commit(self, s, obs, hd, a):
        self.h, _ = self.cell(self._x(obs, hd, a == FORWARD), torch.zeros_like(self.h), (self.h, 0))


class OneHotPolicy:
    def __init__(self, group):
        self.group = group

    def reset(self, h0):
        pass

    def probe(self, s, obs, hd):
        return onehot(quotient_state(s, self.group))

    def commit(self, s, obs, hd, a):
        pass


class Readout:
    def __init__(self, kind, tab):
        self.kind, self.tab = kind, tab

    def fit(self, X, s):
        self.sc = StandardScaler(with_mean=not sparse.issparse(X)).fit(X)
        Z = self.sc.transform(X)
        if self.kind == "logit":
            self.m = LogisticRegression(max_iter=2000, C=1.0).fit(Z, self.tab["best"][s])
        else:
            self.m = Ridge(alpha=1.0).fit(Z, self.tab["q"][s])
        return self

    def act(self, X):
        Z = self.sc.transform(X)
        if self.kind == "logit":
            return self.m.predict(Z).astype(np.int64)
        return self.m.predict(Z).argmax(1)


# ── closed loop ───────────────────────────────────────────────────────────────

def make_starts(H):
    rng = np.random.default_rng(START_SEED)
    base = rng.choice(np.where(IMG_OF < 0)[0], N_BASE, replace=False)
    starts = np.concatenate([rot_state(base, k) for k in range(4)])       # rotation-major
    h0 = torch.rand(N_BASE, H, generator=torch.Generator().manual_seed(H0_SEED)) * 0.1
    return starts, h0.repeat(4, 1)


def run_loop(policy, readout, starts, h0, OBS, NEXT):
    B = len(starts)
    s, out, steps, done = starts.copy(), np.full(B, -1), np.full(B, -1), np.zeros(B, bool)
    policy.reset(h0)
    for t in range(T_MAX):
        obs, hd = OBS[s], HD[s]
        a = readout.act(policy.probe(s, obs, hd))
        policy.commit(s, obs, hd, a)
        s = np.where(done, s, NEXT[s, a])
        k = IMG_OF[s]
        new = ~done & (k >= 0)
        out[new], steps[new] = k[new], t + 1
        done |= new
        if done.all():
            break
    return out, steps


def consistency(out, shift):
    """Among rotated start pairs (k, k+shift) that both reached an image, the fraction whose
    outcomes are rotated by the same shift. 1.0 for an exactly invariant policy."""
    O = out.reshape(4, N_BASE)
    ks = (0, 1) if shift == 2 else (0, 1, 2, 3)
    both = match = 0
    for k in ks:
        a, b = O[k], O[(k + shift) % 4]
        m = (a >= 0) & (b >= 0)
        both += int(m.sum())
        match += int((m & (b == (a + shift) % 4)).sum())
    return match / both if both else float("nan")


def evaluate(info, X, s, tid, policy, tab, OBS, NEXT, starts, h0):
    rng = np.random.default_rng(TRAJ_SEED)
    ids = rng.permutation(np.unique(tid))
    test = np.isin(tid, ids[:N_TEST])
    keep = IMG_OF[s] < 0
    tr, te = np.where(~test & keep)[0], np.where(test & keep)[0]   # keep: not on any image cell
    rows, eps = [], []
    for kind in ("logit", "q"):
        ro = Readout(kind, tab).fit(X[tr], s[tr])
        pred = ro.act(X[te])
        out, steps = run_loop(policy, ro, starts, h0, OBS, NEXT)
        n = len(out)
        cnt = {NAMES[k]: int((out == k).sum()) for k in NAMES}
        row = dict(info, readout=kind, n_train=len(tr), n_test=len(te),
                   acc_label=round(float((pred == tab["best"][s[te]]).mean()), 4),
                   acc_set=round(float(tab["opt"][s[te], pred].mean()), 4), n_ep=n)
        row.update({f"n_{k}": v for k, v in cnt.items()})
        row.update({f"f_{k}": round(v / n, 4) for k, v in cnt.items()})
        row["mean_steps"] = round(float(steps[out >= 0].mean()), 2) if (out >= 0).any() else ""
        row["c2_consistent"] = round(consistency(out, 2), 4)
        row["c4_consistent"] = round(consistency(out, 1), 4)
        rows.append(row)
        for e in range(n):
            st = starts[e]
            eps.append(dict(info, readout=kind, episode=e, base=e % N_BASE, rot_k=e // N_BASE,
                            start_col=int(POS[st, 0]), start_row=int(POS[st, 1]), start_hd=int(HD[st]),
                            outcome=NAMES[int(out[e])], steps=int(steps[e])))
        print(f"  {info} {kind:5s} acc_set={row['acc_set']:.3f} " + " ".join(
            f"{k}={row['f_' + k]:.3f}" for k in ("true", "90", "180", "270", "none"))
            + f" c2cons={row['c2_consistent']} c4cons={row['c4_consistent']}", flush=True)
    return rows, eps


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def gt_pass(group, r):
    reached = 1.0 - r["f_none"]
    if group == "c1":
        return r["f_true"] >= 0.95
    if group == "c2":
        tc = r["f_true"] + r["f_180"]
        return tc >= 0.90 and tc > 0 and 0.40 <= r["f_true"] / tc <= 0.60
    shares = [r[f"f_{k}"] / reached for k in ("true", "90", "180", "270")] if reached > 0 else [0]
    return reached >= 0.90 and all(0.15 <= x <= 0.35 for x in shares)


def untrained_model(seed):
    torch.manual_seed(seed)
    return pRNN_th(obs_size=147, act_size=5, k=5, hidden_size=500, cell=LayerNormRNNCellEager,
                   dropp=0.0, trunc=200, neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1).eval()


# ── self-test and ground truth ────────────────────────────────────────────────

@torch.no_grad()
def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
        ok &= bool(cond)

    check("goal images are four distinct cells", len({tuple(x) for x in IMG}) == 4, str(IMG.tolist()))
    gt_rows, gt_eps = [], []
    for cond, sym in (("s2", (2,)), ("s4", (1, 2, 3))):
        OBS, NEXT = build_tables(cond)
        for k in (1, 2, 3):
            dv = float(np.abs(OBS[rot_state(ALL, k)] - OBS).max())
            if k in sym:
                check(f"{cond}: views invariant under rot90^{k} (heading h -> h-{k})", dv == 0, f"max diff {dv}")
            else:
                print(f"INFO {cond}: rot90^{k} is not a symmetry; max view diff {dv:.3f}", flush=True)
            eq = all(np.array_equal(NEXT[rot_state(ALL, k), a], rot_state(NEXT[:, a], k)) for a in range(4))
            check(f"{cond}: dynamics commute with rot90^{k}", eq)
        for g in ("c2", "c4"):
            q = quotient_state(ALL, g)
            check(f"quotient_state({g}) position == run_phase_decoding.canonical",
                  np.array_equal(POS[q], canonical(POS[ALL], g, N)))
        trajs = load_trajs(cond, N_TRAJ)
        dv, bad = check_trajs(trajs, OBS, NEXT)
        check(f"{cond}: dataset views == env table views ({len(trajs)} trajectories)", dv == 0, f"max diff {dv}")
        check(f"{cond}: every dataset transition explained by env table", bad == 0, f"{bad} unexplained")
        tab = goal_tables(NEXT)
        # The exact table policy (no readout): does its path cross another image first?
        out = exact_policy_outcomes(NEXT, tab, IMG_OF)
        st = np.where(IMG_OF < 0)[0]
        f_true = float((out == 0).mean())
        print(f"INFO {cond}: exact optimal policy from all {len(st)} non-image states: max d = "
              f"{int(tab['d'].max())}, "
              f"first image true = {f_true:.4f}, other image = {float((out > 0).mean()):.4f}, "
              f"none = {float((out < 0).mean()):.4f}", flush=True)
        states, speed, ttid = aug_states(trajs)
        n0 = len(trajs)
        da = float(np.abs(act_enc(states[:n0], speed[:n0]).numpy() - np.stack([t["act_enc"] for t in trajs])).max())
        check(f"{cond}: rebuilt SpeedHD actions == dataset act_enc", da == 0, f"max diff {da}")
        s_all, tid = states.reshape(-1), np.repeat(ttid, states.shape[1])
        starts, h0 = make_starts(500)
        for g, kind in (("c1", "gt_oracle"), ("c2", "gt_c2"), ("c4", "gt_c4")):
            X = onehot(quotient_state(s_all, g))
            rows, eps = evaluate({"arena": cond, "kind": kind, "hd_mode": "", "seed": ""}, X, s_all, tid,
                                 OneHotPolicy(g), tab, OBS, NEXT, starts, h0)
            for r in rows:
                r["gt_rule"], r["gt_pass"] = GT_RULES["oracle" if g == "c1" else g], gt_pass(g, r)
                print(f"{'PASS' if r['gt_pass'] else 'FAIL'} ground truth {cond} {kind} readout={r['readout']}: "
                      f"{r['gt_rule']}", flush=True)
            gt_rows += rows
            gt_eps += eps
        if cond == "s2":
            # Network stepping: incremental cell steps == _forward_main_trajectory == model().
            ck = torch.load(ROOT / "runs_l40s/j1_main/s2/full/seed_20/ckpt_final.pt", map_location="cpu",
                            weights_only=False)
            model = model_from_checkpoint(ck, torch.device("cpu"))
            t = trajs[0]
            T = t["act_enc"].shape[0]
            obs = torch.from_numpy(t["obs"][:T])[None]
            act = torch.from_numpy(t["act_enc"])[None].float()
            h0n = torch.rand(1, 500, generator=torch.Generator().manual_seed(1)) * 0.1
            h_all = model._forward_main_trajectory(obs, act, state=h0n)[0]
            _, h_model, _ = model(torch.from_numpy(t["obs"])[None], act, state=h0n)
            pol = NetPolicy(model, "full")
            pol.reset(h0n)
            hs = []
            for i in range(T):
                spd = np.array([t["act_enc"][i, 0]])
                pol.commit(None, t["obs"][i:i + 1], np.array([t["heading"][i]]), np.where(spd == 1, FORWARD, 0))
                hs.append(pol.h[0])
            d1 = float((torch.stack(hs) - h_all).abs().max())
            d2 = float((h_model[0] - h_all[:h_model.shape[1]]).abs().max())
            check("incremental cell steps reproduce _forward_main_trajectory", d1 < 1e-5, f"max diff {d1:.2e}")
            check("_forward_main_trajectory reproduces model() hidden states", d2 < 1e-5, f"max diff {d2:.2e}")
            # Fold exactness in closed-loop stepping: a start and its half-turn image, same actions.
            for hd_mode, expect_zero in (("axis", True), ("full", False)):
                m = model_from_checkpoint(torch.load(ROOT / f"runs_l40s/j1_main/s2/{hd_mode}/seed_20/ckpt_final.pt",
                                                     map_location="cpu", weights_only=False), torch.device("cpu"))
                pol = NetPolicy(m, hd_mode)
                s0 = np.array([sid(5, 7, 1)])
                s = np.concatenate([s0, rot_state(s0, 2)])
                pol.reset(h0n.repeat(2, 1))
                rng = np.random.default_rng(0)
                dh = 0.0
                for _ in range(40):
                    a = np.full(2, rng.choice([0, 1, 2], p=[0.25, 0.25, 0.5]))
                    pol.commit(s, OBS[s], HD[s], a)
                    dh = max(dh, float((pol.h[0] - pol.h[1]).abs().max()))
                    s = NEXT[s, a]
                check(f"s2 {hd_mode}: hidden states of half-turn-paired starts "
                      f"{'identical' if expect_zero else 'differ'}", (dh == 0) == expect_zero, f"max diff {dh:.3e}")
                # Dataset probes: a trajectory and its half-turn copy share h0 -> identical if folded.
                P = net_probes(m, hd_mode, states[[0, 2 * n0]], speed[[0, 2 * n0]], ttid[[0, 2 * n0]], OBS)
                dp = float(np.abs(P[:T] - P[T:]).max())
                check(f"s2 {hd_mode}: dataset probes of a trajectory and its half-turn copy "
                      f"{'identical' if expect_zero else 'differ'}", (dp == 0) == expect_zero, f"max diff {dp:.3e}")
    write_csv(OUT / "u1_groundtruth.csv", gt_rows)
    write_csv(OUT / "u1_groundtruth_episodes.csv", gt_eps)
    gt_ok = {ro: all(r["gt_pass"] for r in gt_rows if r["readout"] == ro) for ro in ("logit", "q")}
    for ro, v in gt_ok.items():
        n_pass = sum(r["gt_pass"] for r in gt_rows if r["readout"] == ro)
        print(f"GROUND TRUTH readout={ro}: {'PASS' if v else 'FAIL'} ({n_pass} of 6 checks)", flush=True)
    ok &= any(gt_ok.values())
    print("SELFTEST", "PASS" if ok else "FAIL", f"(ground-truth rows: {OUT / 'u1_groundtruth.csv'})", flush=True)
    return ok


def run_job(spec):
    cond, hd, seed = spec.split("/")
    seed = int(seed)
    torch.set_num_threads(4)
    OBS, NEXT = build_tables(cond)
    tab = goal_tables(NEXT)
    trajs = load_trajs(cond, N_TRAJ)
    dv, bad = check_trajs(trajs, OBS, NEXT)
    if dv != 0 or bad != 0:
        raise SystemExit(f"dataset does not match env table (view diff {dv}, {bad} transitions)")
    if hd == "untrained":
        model, hd_mode, kind, path = untrained_model(seed), "full", "untrained", f"untrained(seed {seed})"
    else:
        path = ROOT / f"runs_l40s/j1_main/{cond}/{hd}/seed_{seed:02d}/ckpt_final.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["meta"].get("hd_mode") != hd or ck["meta"].get("condition") != cond:
            raise SystemExit(f"checkpoint meta {ck['meta']} does not match {spec}")
        model, hd_mode, kind = model_from_checkpoint(ck, torch.device("cpu")), hd, "trained"
    states, speed, ttid = aug_states(trajs)
    del trajs
    s_all, tid = states.reshape(-1), np.repeat(ttid, states.shape[1])
    X = net_probes(model, hd_mode, states, speed, ttid, OBS)
    starts, h0 = make_starts(model.rnn.cell.hidden_size)
    rows, eps = evaluate({"arena": cond, "kind": kind, "hd_mode": hd_mode, "seed": seed}, X, s_all, tid,
                         NetPolicy(model, hd_mode), tab, OBS, NEXT, starts, h0)
    for r in rows:
        r["path"] = str(path)
    tag = f"{cond}_{hd}_{seed}"
    write_csv(OUT / "jobs" / f"{tag}.csv", rows)
    write_csv(OUT / "jobs" / f"{tag}_episodes.csv", eps)


def summarize():
    rows = []
    for p in sorted((OUT / "jobs").glob("*.csv")):
        if not p.name.endswith("_episodes.csv"):
            with open(p) as f:
                rows += list(csv.DictReader(f))
    write_csv(OUT / "u1_networks.csv", rows)
    keys = ("acc_set", "f_true", "f_90", "f_180", "f_270", "f_none", "c2_consistent", "c4_consistent")
    groups = {}
    for r in rows:
        groups.setdefault((r["arena"], r["kind"], r["hd_mode"], r["readout"]), []).append(r)
    out = []
    for (arena, kind, hd, ro), rs in sorted(groups.items()):
        row = {"arena": arena, "kind": kind, "hd_mode": hd, "readout": ro, "n_networks": len(rs),
               "seeds": " ".join(sorted(r["seed"] for r in rs))}
        for k in keys:
            v = np.array([float(r[k]) for r in rs])
            row[f"{k}_mean"], row[f"{k}_min"], row[f"{k}_max"] = (round(float(np.nanmean(v)), 4),
                                                                round(float(np.nanmin(v)), 4),
                                                                round(float(np.nanmax(v)), 4))
        out.append(row)
    write_csv(OUT / "u1_summary.csv", out)
    for r in out:
        print(f"{r['arena']} {r['kind']:9s} {r['hd_mode']:6s} {r['readout']:5s} n={r['n_networks']:2d} "
              f"acc={r['acc_set_mean']:.3f} " + " ".join(
                  f"{k}={r[f'f_{k}_mean']:.3f}[{r[f'f_{k}_min']:.2f},{r[f'f_{k}_max']:.2f}]"
                  for k in ("true", "90", "180", "270", "none")), flush=True)
    print(f"wrote {OUT / 'u1_networks.csv'} ({len(rows)} rows), {OUT / 'u1_summary.csv'} ({len(out)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--job", help="cond/hd/seed, e.g. s4/axis/20 or s2/untrained/0")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--scan-goals", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.job:
        run_job(a.job)
    if a.summarize:
        summarize()
    if a.scan_goals:
        scan_goals()


if __name__ == "__main__":
    main()
