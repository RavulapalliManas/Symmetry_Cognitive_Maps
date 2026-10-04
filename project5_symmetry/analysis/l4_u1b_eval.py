#!/usr/bin/env python3
"""L4 / U1b: closed-loop paired-goal test for networks whose heading input comes from a module
(ring code, or angular velocity), with a per-trial heading frame.

Reuses analysis/u1b_blind_loop.py unchanged (blank views except every 6th step, q readout fitted
on blank-step probes of 120 base trajectories x 4 rotations, 50 base starts x 4 rotations, goal 1
then goal 2 'far' / 'near'). What differs is how the heading block is produced:

  fit frame   The readout is fitted with the module aligned to the true heading: ring phase at
              t = 0 is 9 * heading (offset 0) for all three arms. Ring noise for the probe
              trajectories is pre-drawn per base trajectory, so a trajectory and its rotations
              share it (as they share h0 in u1b).
  test frame  Each closed-loop trial draws its own frame: b ~ Bernoulli(0.5) (offset, ring_c2:
              phase 9 h0 + 18 b) or a uniform phase (ring). The ring is then stepped by the agent's
              own turns (RingStepper); 'learned' references get the turn one-hot.
  frame_follow  Among trials whose first outcome e1 is the true goal or its 180-degree image, the
              fraction with e1 == 2 b (binary frames) or, for the ring arm, the best half-circle
              split of the trial offset (72 boundaries). Null: 200 permutations of the frames.
              An anchoring agent navigates in its committed frame: e1 follows b (about 1). A folded
              agent ignores the frame: e1 independent of b (about 0.5).
  matched / offset2  u1b's paired-goal readouts ('far': fold -> offset2; anchoring -> matched).

Ground truth (--selftest, rules in GT_RULES, declared before any network was scored): one-hot
oracle features in an anchored frame (state rotated by 2 b per trial; readout fitted on true
states), C2-quotient features (frame-blind), and a stepping check that closed-loop RingStepper /
turn inputs reproduce the batch probes exactly for noise-free inputs.

Peak memory: probes 480 x 200 x 500 x 4 B = 192 MB plus sklearn float64 copies (u1b measured
1.54 GB for the same layout). One network per process.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import u1b_blind_loop as u1b  # noqa: E402
from project5_symmetry.analysis.l4_e4_eval import load  # noqa: E402
from project5_symmetry.analysis.u1_closed_loop import HD, S, build_tables, make_starts, quotient_state, rot_state  # noqa: E402
from project5_symmetry.environments.arena import FORWARD  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402
from project5_symmetry.experiments import l4_ring as ring  # noqa: E402

FRAME_SEED, NOISE_SEED, N_PERM, N_SPLIT = 31, 5150, 200, 72
GT_RULES = {  # declared before any network was scored
    "anchored_frame": "frame_follow >= 0.90 in the single test and in both pair designs",
    "c2_quotient": "0.35 <= frame_follow <= 0.65 and frame_follow <= frame_follow_null95 (single and pairs)",
    "stepping": "closed-loop stepping reproduces batch probes, max |diff| < 1e-5 (offset arm, learned)",
}


def trial_frames(n):
    rng = np.random.default_rng(FRAME_SEED)
    return rng.integers(0, 2, n), rng.uniform(0, ring.N_RING, n)


def head_code(mode, raw, phase0=None, noise=None, W=None):
    """raw (B, T, 5) SpeedHD -> (B, T, act_size) model input."""
    if mode in ring.ARMS:
        enc, _ = ring.encode_act(raw, [mode] * raw.shape[0], W, phase0=phase0, noise=noise)
        return enc
    return apply_hd(raw, mode)


@torch.no_grad()
def net_probes(model, mode, states, acts, tid, OBS, W):
    cell, H = model.rnn.cell, model.rnn.cell.hidden_size
    h0_all = torch.rand(int(tid.max()) + 1, H, generator=torch.Generator().manual_seed(u1b.PROBE_SEED))
    h0_all *= model.rnn.hidden_init_sigma
    vis = torch.from_numpy(u1b.VIS.astype(np.float32))[None, :, None]
    out = []
    for b in range(0, len(states), u1b.BATCH):
        st, ac, tb = states[b:b + u1b.BATCH], acts[b:b + u1b.BATCH], tid[b:b + u1b.BATCH]
        obs = torch.from_numpy(OBS[st]) * vis
        raw = u1b.raw_act(st, ac)
        phase0 = torch.from_numpy(ring.UNITS_PER_QUARTER * HD[st[:, 0]]).float()
        noise = torch.stack([torch.randn(raw.shape[1], ring.N_RING, generator=torch.Generator().manual_seed(
            NOISE_SEED * 1000 + int(t))) for t in tb])
        enc = head_code(mode, raw, phase0, noise, W)
        h0 = h0_all[torch.from_numpy(tb)]
        h_all = model._forward_main_trajectory(obs, enc, state=h0)
        h_prev = torch.cat([h0[:, None], h_all[:, :-1]], 1).reshape(-1, H)
        probe = enc.clone()
        probe[..., 0] = 0.0
        x = torch.cat([obs, probe], -1).reshape(-1, obs.shape[-1] + enc.shape[-1])
        p, _ = cell(x, torch.zeros_like(h_prev), (h_prev, 0))
        out.append(p.numpy())
    return np.concatenate(out)


class ModulePolicy:
    """u1b policy interface; the heading block comes from a per-trial module stepped by the agent's turns."""

    def __init__(self, model, mode, W, b, phi, seed=0):
        self.cell, self.mode, self.W = model.rnn.cell, mode, W
        self.b, self.phi = np.asarray(b), np.asarray(phi)
        self.gen = torch.Generator().manual_seed(seed)

    def reset(self, h0):
        self.h, self.enc, self.prev, self.need = h0.clone(), None, None, False
        if self.mode in ring.ARMS:
            self.stepper = ring.RingStepper(self.mode, self.W, self.gen)

    def _sync(self, s):
        hd = HD[s]
        if self.enc is None:
            if self.mode in ring.ARMS:
                if self.mode == "ring":
                    ph = torch.from_numpy(self.phi).float()
                else:
                    ph = torch.from_numpy(ring.UNITS_PER_QUARTER * hd + 2 * ring.UNITS_PER_QUARTER * self.b).float()
                self.stepper.reset(ph, torch.from_numpy(hd))
                self.enc = self.stepper.r
            else:
                self.enc = self._ref_code(hd, hd)             # first step: turn 0, as apply_hd
            self.prev = hd.copy()
        elif self.need:
            if self.mode in ring.ARMS:
                self.enc = self.stepper.advance(torch.from_numpy(hd))
            else:
                self.enc = self._ref_code(hd, self.prev)
            self.prev, self.need = hd.copy(), False

    def _ref_code(self, hd, prev):
        if self.mode == "learned":
            turn = (hd - prev) % 4
            return torch.nn.functional.one_hot(torch.from_numpy(turn), 4).float()
        a = torch.zeros(len(hd), 5)
        a[torch.arange(len(hd)), 1 + torch.from_numpy(hd)] = 1.0
        return apply_hd(a, self.mode)[:, 1:]

    def _x(self, obs, speed):
        sp = torch.from_numpy(np.asarray(speed, np.float32))[:, None]
        return torch.cat([torch.from_numpy(obs), sp, self.enc.float()], -1)

    @torch.no_grad()
    def probe(self, s, obs, hd, vis):
        self._sync(s)
        p, _ = self.cell(self._x(obs, np.zeros(len(s))), torch.zeros_like(self.h), (self.h, 0))
        return p.numpy()

    @torch.no_grad()
    def commit(self, s, obs, hd, a):
        self._sync(s)
        self.h, _ = self.cell(self._x(obs, (a == FORWARD).astype(np.float32)), torch.zeros_like(self.h), (self.h, 0))
        self.need = True


def frame_follow(e1, frame, kind, seed=0):
    m = (e1 == 0) | (e1 == 2)
    if m.sum() < 4:
        return {"frame_follow": "", "frame_follow_null95": "", "n_frame": int(m.sum())}
    y = (e1[m] == 2).astype(int)
    if kind == "binary":
        x = np.asarray(frame)[m]
        f = lambda xx: float(np.mean(y == xx))
    else:
        o = np.asarray(frame)[m] * 2 * np.pi / ring.N_RING
        cs = np.arange(N_SPLIT) * 2 * np.pi / N_SPLIT
        f = lambda oo: max(max(np.mean(y == (np.cos(oo - c) < 0)), np.mean(y != (np.cos(oo - c) < 0))) for c in cs)
        x = o
    rng = np.random.default_rng(seed)
    null = np.array([f(rng.permutation(x)) for _ in range(N_PERM)])
    return {"frame_follow": round(f(x), 4), "frame_follow_null95": round(float(np.quantile(null, 0.95)), 4),
            "frame_follow_null_mean": round(float(null.mean()), 4), "n_frame": int(m.sum())}


def run_all(info, policy, ro, acc, starts, h0, OBS, NEXT, frame, kind):
    srows, prows = [], []
    out, _ = u1b.run_loop(policy, [ro["g1"]], [u1b.OF1], starts, h0, OBS, NEXT, u1b.T_SINGLE)
    srows.append(dict(info, **acc, **u1b.single_metrics(out), **frame_follow(out[:, 0], frame, kind)))
    eps = [dict(info, test="single", episode=e, e1=int(out[e, 0]), e2="", frame=float(frame[e])) for e in range(len(out))]
    for design in ("far", "near"):
        out, _ = u1b.run_loop(policy, [ro["g1"], ro[design]], [u1b.OF1, u1b.OF2[design]], starts, h0, OBS, NEXT, u1b.T_PAIR)
        prows.append(dict(info, design=design, **u1b.pair_metrics(out), **frame_follow(out[:, 0], frame, kind)))
        eps += [dict(info, test=f"pair_{design}", episode=e, e1=int(out[e, 0]), e2=int(out[e, 1]), frame=float(frame[e]))
                for e in range(len(out))]
    r = srows[0]
    print(f"  {info} single f_true={r['f_true']} f_180={r['f_180']} frame_follow={r['frame_follow']} "
          f"(null95 {r['frame_follow_null95']})", flush=True)
    for p in prows:
        print(f"  {info} {p['design']} f_both={p['f_both']} matched={p['matched']} offset2={p['offset2']} "
              f"frame_follow={p['frame_follow']} (null95 {p['frame_follow_null95']})", flush=True)
    return srows, prows, eps


def setup(cond="s2"):
    OBS, NEXT = build_tables(cond)
    tabs = u1b.goal_tabs(NEXT)
    states, acts, tid = u1b.gen_trajs(NEXT)
    s_all, tid_all = states.ravel(), np.repeat(tid, u1b.T_TRAJ)
    t_all = np.tile(np.arange(u1b.T_TRAJ), len(states))
    return OBS, NEXT, tabs, states, acts, tid, s_all, tid_all, t_all


def selftest(out_dir):
    ok = True
    out_dir = Path(out_dir)
    OBS, NEXT, tabs, states, acts, tid, s_all, tid_all, t_all = setup()
    starts, h0 = make_starts(500)
    b, phi = trial_frames(len(starts))
    rows = []
    X = u1b.onehot_n(s_all, S)
    ro_or, acc = u1b.fit_readouts(X, s_all, tid_all, t_all, tabs)
    pol = u1b.OneHot(lambda s, vis, g=2 * b: rot_state(s, -g), S)
    sr, pr, _ = run_all({"kind": "gt_anchored_frame"}, pol, ro_or, acc, starts, h0, OBS, NEXT, b, "binary")
    hit = all(float(r["frame_follow"] or 0) >= 0.90 for r in sr + pr)
    rows += [dict(r, rule=GT_RULES["anchored_frame"], passed=hit) for r in sr + pr]
    print(("PASS" if hit else "FAIL"), "gt anchored_frame", flush=True)
    ok &= hit
    Xq = u1b.onehot_n(quotient_state(s_all, "c2"), S)
    ro_q, acc_q = u1b.fit_readouts(Xq, s_all, tid_all, t_all, tabs)
    pol = u1b.OneHot(lambda s, vis: quotient_state(s, "c2"), S)
    sr, pr, _ = run_all({"kind": "gt_c2_quotient"}, pol, ro_q, acc_q, starts, h0, OBS, NEXT, b, "binary")
    hit = all(r["frame_follow"] != "" and 0.35 <= r["frame_follow"] <= 0.65 and r["frame_follow"] <= r["frame_follow_null95"]
              for r in sr + pr)
    rows += [dict(r, rule=GT_RULES["c2_quotient"], passed=hit) for r in sr + pr]
    print(("PASS" if hit else "FAIL"), "gt c2_quotient", flush=True)
    ok &= hit
    # stepping check on untrained networks (noise-free heading inputs)
    from project5_symmetry.experiments.run_l4_anchoring import build_model
    from project5_symmetry.analysis.u1_closed_loop import untrained_model
    W = ring.ring_weights()
    dmax = {}
    for mode, model in (("offset", build_model(7000, "cpu").eval()), ("learned", untrained_model(0))):
        P = net_probes(model, mode, states[:1], acts[:1], tid[:1], OBS, W)
        h0n = torch.rand(1, 500, generator=torch.Generator().manual_seed(u1b.PROBE_SEED)) * model.rnn.hidden_init_sigma
        pol = ModulePolicy(model, mode, W, np.zeros(1, int), np.zeros(1))
        pol.reset(h0n)
        d = 0.0
        for t in range(u1b.T_TRAJ):
            s = states[0, t:t + 1]
            obs = OBS[s] if u1b.VIS[t] else np.zeros((1, OBS.shape[1]), np.float32)
            d = max(d, float(np.abs(pol.probe(s, obs, HD[s], u1b.VIS[t]) - P[t:t + 1]).max()))
            pol.commit(s, obs, HD[s], acts[0, t:t + 1])
        dmax[mode] = d
    hit = all(v < 1e-5 for v in dmax.values())
    rows.append({"kind": "stepping", "rule": GT_RULES["stepping"], "passed": hit,
                 "max_diff_offset": f"{dmax['offset']:.2e}", "max_diff_learned": f"{dmax['learned']:.2e}"})
    print(("PASS" if hit else "FAIL"), "stepping", dmax, flush=True)
    ok &= hit
    write(out_dir / "l4_u1b_groundtruth.csv", rows)
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_job(ckpt_path, out_prefix):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, mode = load(ck)
    W = ring.ring_weights()
    OBS, NEXT, tabs, states, acts, tid, s_all, tid_all, t_all = setup()
    X = net_probes(model, mode, states, acts, tid, OBS, W)
    ro, acc = u1b.fit_readouts(X, s_all, tid_all, t_all, tabs)
    del X
    starts, h0 = make_starts(model.rnn.cell.hidden_size)
    b, phi = trial_frames(len(starts))
    if mode == "ring":
        frame, kind = (phi - ring.UNITS_PER_QUARTER * HD[starts]) % ring.N_RING, "circular"
    else:
        frame, kind = 2 * ring.UNITS_PER_QUARTER * b, "binary"
    info = {"path": ckpt_path, "mode": mode, "seed": ck["meta"].get("seed", "")}
    pol = ModulePolicy(model, mode, W, b, phi, seed=FRAME_SEED)
    sr, pr, eps = run_all(info, pol, ro, acc, starts, h0, OBS, NEXT,
                          frame if kind == "circular" else b, kind)
    write(Path(f"{out_prefix}_single.csv"), sr)
    write(Path(f"{out_prefix}_pair.csv"), pr)
    write(Path(f"{out_prefix}_episodes.csv"), eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir")
    ap.add_argument("--checkpoint")
    ap.add_argument("--out-prefix")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.selftest:
        raise SystemExit(0 if selftest(a.out_dir) else 1)
    run_job(a.checkpoint, a.out_prefix)


if __name__ == "__main__":
    main()
