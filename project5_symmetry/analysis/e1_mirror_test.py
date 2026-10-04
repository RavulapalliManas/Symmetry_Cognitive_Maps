#!/usr/bin/env python3
"""E1: where does the residual above chance (0.552 against 0.5 in C2) come from?

Three tests, on one network (a checkpoint, or an untrained pRNN_th if none is given):

  1. Input identity. Each trajectory is replayed from the half-turn image of its start
     (position R^2 x, heading h + 2) with the same egocentric actions; the environment re-renders
     the views. We record the largest difference in views and in encoded actions.
  2. State identity. Both trajectories run from the SAME initial hidden state, with no noise. If
     the inputs are identical, the hidden states must be identical for any weights.
  3. Decoding. Orbit-phase decoding (the paper's decoder, analysis/run_phase_decoding.decode
     logic) under three cross-validation schemes:
       orbit      folds hold out whole orbits (the paper's scheme)
       block      trajectories and orbits both split in halves; train and test share neither
       mirror     every trajectory plus its mirror; folds hold out orbits
     If the residual is trajectory-identity leakage (a trajectory segment stays in one half of
     the arena, and its history fingerprint leaks phase to held-out orbits), it falls to chance
     under `block`. If states are identical for mirrored inputs, `mirror` is exactly at chance.

Peak memory: n_traj x 201 states x 500 units x 4 bytes (100 trajectories: 40 MB), twice for the
mirrors. Output: one CSV row per network.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import _balance, orbit_and_phase, rot180  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import decode as paper_decode  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.arena import PAPER_ACTION_PROBS, PixelObsWrapper, SymmetryArena  # noqa: E402
from project5_symmetry.environments.generate_trajectories import _encode_speed_hd  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

T = 200


def make_env(cond):
    return PixelObsWrapper(SymmetryArena(shape="square", size=18, U=0, F=7, seed=0, use_landmarks=True,
                                         symmetry_condition=cond), tile_size=1)


def replay(env, start_pos, start_dir, actions):
    inner = env.unwrapped
    env.reset()
    inner.agent_pos = np.array(start_pos)
    inner.agent_dir = int(start_dir)
    obs = [env.observation(inner.gen_obs())["image"].reshape(-1).astype(np.float32) / 255.0]
    pos, hd = [np.array(inner.agent_pos)], [inner.agent_dir]
    for a in actions:
        o, *_ = env.step(int(a))
        obs.append(o["image"].reshape(-1).astype(np.float32) / 255.0)
        pos.append(np.array(inner.agent_pos))
        hd.append(inner.agent_dir)
    hd = np.array(hd)
    return {"obs": np.stack(obs), "pos": np.stack(pos).astype(np.int64), "heading": hd,
            "act_enc": _encode_speed_hd(np.asarray(actions), hd)}


def mirror_pairs(cond, n_traj, seed):
    env = make_env(cond)
    rng = np.random.default_rng(seed)
    passable = env.unwrapped.passable_positions
    probs = np.array(PAPER_ACTION_PROBS[:env.action_space.n], float)
    probs /= probs.sum()
    pairs = []
    for _ in range(n_traj):
        c, r = passable[int(rng.integers(len(passable)))]
        d = int(rng.integers(4))
        acts = rng.choice(len(probs), size=T, p=probs)
        a = replay(env, (c, r), d, acts)
        b = replay(env, tuple(rot180(np.array([[c, r]]))[0]), (d + 2) % 4, acts)
        pairs.append((a, b))
    return pairs


@torch.no_grad()
def hidden(model, traj, hd_mode, state):
    obs = torch.from_numpy(traj["obs"]).unsqueeze(0)
    act = apply_hd(torch.from_numpy(traj["act_enc"]).float(), hd_mode).unsqueeze(0)
    _, h, _ = model(obs, act, state=state)
    h = h.squeeze(0).cpu().numpy()
    if h.ndim == 3:            # (theta+1, T, H): keep the theta=0 sweep
        h = h[0]
    return h


def decode_scheme(H, pos, traj_id, scheme, n_splits=5, seed=0):
    """orbit: the paper's own decoder (run_phase_decoding.decode, GroupKFold over orbits).
    block: trajectories AND orbits split in halves; train on (traj half i, orbit half j), test on
    (the other traj half, the other orbit half); averaged over the four assignments. No test
    trajectory and no test orbit is ever seen in training."""
    if scheme == "orbit":
        acc, _, _ = paper_decode(H, pos, "c2", n_splits=n_splits, seed=seed)
        return float(acc), n_splits
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(pos, "c2")
    keep = _balance(phase, rng)
    H, y, g, tid = H[keep], phase[keep], orbit[keep], traj_id[keep]
    trajs, orbs = np.unique(tid), np.unique(g)
    rng.shuffle(trajs); rng.shuffle(orbs)
    th, oh = np.array_split(trajs, 2), np.array_split(orbs, 2)
    accs = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.isin(tid, th[i]) & np.isin(g, oh[j])
            te = np.isin(tid, th[1 - i]) & np.isin(g, oh[1 - j])
            if tr.sum() < 50 or te.sum() < 50 or len(np.unique(y[tr])) < 2:
                continue
            sc = StandardScaler().fit(H[tr])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(H[tr]), y[tr])
            accs.append(clf.score(sc.transform(H[te]), y[te]))
    return float(np.mean(accs)), len(accs)


def selftest():
    pairs = mirror_pairs("s2", 5, seed=0)
    ok = True
    for a, b in pairs:
        ok &= bool(np.array_equal(b["pos"], rot180(a["pos"])))
        ok &= bool(np.array_equal(b["heading"], (a["heading"] + 2) % 4))
    print(("PASS" if ok else "FAIL"), "mirror trajectories: positions are half-turn images, headings + 2", flush=True)
    dv = max(np.abs(a["obs"] - b["obs"]).max() for a, b in pairs)
    print(("PASS" if dv == 0 else "INFO"), f"C2 arena: max view difference across mirrored pairs = {dv}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None, help="ckpt_final.pt; omit for an untrained network")
    ap.add_argument("--hd-mode", default="axis")
    ap.add_argument("--cond", default="s2")
    ap.add_argument("--n-traj", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=False)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.checkpoint:
        model = model_from_checkpoint(torch.load(a.checkpoint, map_location="cpu"), torch.device("cpu"))
        label = a.checkpoint
    else:
        torch.manual_seed(a.seed)
        model = pRNN_th(obs_size=147, act_size=5, k=5, hidden_size=500, cell=LayerNormRNNCellEager, dropp=0.0,
                        trunc=T, neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1).eval()
        label = f"untrained(seed {a.seed})"
    pairs = mirror_pairs(a.cond, a.n_traj, a.seed + 7)
    H = model.hidden_size if hasattr(model, "hidden_size") else 500
    g = torch.Generator().manual_seed(a.seed)
    dv = da = dh = 0.0
    HA, HB, PA, PB, TA = [], [], [], [], []
    for i, (ta, tb) in enumerate(pairs):
        state = torch.rand(1, 1, H, generator=g) * 0.1
        dv = max(dv, float(np.abs(ta["obs"] - tb["obs"]).max()))
        ea = apply_hd(torch.from_numpy(ta["act_enc"]).float(), a.hd_mode)
        eb = apply_hd(torch.from_numpy(tb["act_enc"]).float(), a.hd_mode)
        da = max(da, float((ea - eb).abs().max()))
        ha, hb = hidden(model, ta, a.hd_mode, state), hidden(model, tb, a.hd_mode, state)
        dh = max(dh, float(np.abs(ha - hb).max()))
        n = min(len(ha), len(ta["pos"]))
        HA.append(ha[:n]); HB.append(hb[:n]); PA.append(ta["pos"][:n]); PB.append(tb["pos"][:n])
        TA.append(np.full(n, i))
    HA, HB, PA, PB, TA = map(np.concatenate, (HA, HB, PA, PB, TA))
    row = {"network": label, "hd_mode": a.hd_mode, "cond": a.cond, "n_traj": a.n_traj,
           "max_view_diff": dv, "max_act_diff": da, "max_hidden_diff": dh}
    for scheme in ("orbit", "block"):
        row[f"acc_{scheme}"], row[f"folds_{scheme}"] = decode_scheme(HA, PA, TA, scheme)
    Hm = np.concatenate([HA, HB]); Pm = np.concatenate([PA, PB]); Tm = np.concatenate([TA, TA + a.n_traj])
    row["acc_mirror"], row["folds_mirror"] = decode_scheme(Hm, Pm, Tm, "orbit")
    print(row, flush=True)
    if a.out:
        new = not Path(a.out).exists()
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
