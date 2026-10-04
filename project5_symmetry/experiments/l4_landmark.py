#!/usr/bin/env python3
"""L4 landmark-reset ring: Phase A (Hebbian view-to-ring weights) and the ring-only commitment test.

Design: ~/symm/results/checks/L4/DESIGN_landmark.txt (accepted 2026-10-04). No pRNN is involved here.

Phase A (oriented exposure, per arena). The ring is clamped to the true heading,
r_t = settled noise-free bump at 9 h_t units (l4_ring.init_state), and landmark cells are the
147-d egocentric view v_t (= obs[t], the view at the state whose heading is h_t). Instar rule:
    W_v[i, :] += ETA * r_i(t) * (v_t - W_v[i, :]),   W_v(0) = 0,   ETA = 0.01,
over N_EXPOSE = 500 trajectories x 200 steps, in dataset order of a fixed permutation (seed 2026).
One W_v per arena, shared by all seeds.

Phase B (disoriented). Initial phase uniform on [0, 36) units; for t = 1..199:
    u = roll(W r, 9 turn_t) + g c_t,   c_t = W_v v_t - mean_i(W_v v_t),   r = relu(u + 0.1 xi)^2 / ||.||
(l4_ring.ring_step with drive = g c_t). g = 0 is the W_v = 0 baseline.

Ring-only readouts on N_TEST = 400 held-out trajectories (the next 400 of the same permutation), per
episode, with d0_t / d180_t the angular distance (deg) of the ring's population-vector phase from
theta_t = 90 h_t and from theta_t + 180 (definitions fixed before the run):
    commit     median over t = 150..199 of min(d0, d180) <= 20
    side       theta if median d0 <= 20 over t = 150..199, theta+180 if median d180 <= 20
    flip       the episode holds one side for >= 10 consecutive steps and later the other side for
               >= 10 consecutive steps (side_t = theta if d0_t <= 20, theta+180 if d180_t <= 20)
Pass criteria (declared in the design): s2 commit >= 0.80, split (theta share of committed) in
[0.30, 0.70], flips <= 0.10; s1 at theta >= 0.80 and at theta+180 <= 0.10. g = smallest passing
value of {0.02, 0.05, 0.1, 0.2, 0.5}. Chance commit with W_v = 0 is about 80/360 = 0.22.

Peak memory: 900 trajectories x 201 x 147 float32 = 106 MB per arena.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.l4_e4_eval import LazyTrajectories  # noqa: E402
from project5_symmetry.experiments import l4_ring as ring  # noqa: E402

ETA, N_EXPOSE, N_TEST, PERM_SEED = 0.01, 500, 400, 2026
G_GRID = (0.02, 0.05, 0.1, 0.2, 0.5)
T = 200


def split_indices(n):
    perm = np.random.default_rng(PERM_SEED).permutation(n)
    return perm[:N_EXPOSE], perm[N_EXPOSE:N_EXPOSE + N_TEST]


def load(ds, idx):
    obs, hd = [], []
    for i in idx:
        o, a, _, h = ds[int(i)]
        obs.append(o[:T]); hd.append(h[:T].long())
    return torch.stack(obs), torch.stack(hd)                  # (n, T, 147), (n, T)


def phase_a(obs, hd, W):
    """Instar learning with the ring clamped to the true heading. Returns W_v (36, 147)."""
    bumps = ring.init_state(torch.arange(4).float() * ring.UNITS_PER_QUARTER, W)   # (4, 36)
    Wv = torch.zeros(ring.N_RING, obs.shape[-1], dtype=torch.float64)
    b64, o64 = bumps.double(), obs.double()
    for n in range(obs.shape[0]):
        for t in range(T):
            r = b64[hd[n, t]]
            Wv += ETA * r[:, None] * (o64[n, t][None, :] - Wv)
    return Wv.float()


def phase_a_covariance(obs, hd, W):
    """Variant 2 (declared after variant 1 failed the gate): dW_v[i,:] = ETA * r_i(t) * (v_t - vbar),
    vbar = mean Phase A view. The rule has no decay term, so the sum is order-independent:
    W_v = ETA * sum_t r_t (v_t - vbar)^T, computed in float64."""
    bumps = ring.init_state(torch.arange(4).float() * ring.UNITS_PER_QUARTER, W).double()   # (4, 36)
    V = obs.reshape(-1, obs.shape[-1]).double()
    R = bumps[hd.reshape(-1)]
    vbar = V.mean(0)
    return (ETA * R.T @ (V - vbar)).float(), vbar.float()


def phase_b(obs, hd, W, Wv, g, seed=0):
    """Disoriented ring with landmark drive g * c_t. Returns decoded phase (n, T) in units."""
    gen = torch.Generator().manual_seed(seed)
    n = obs.shape[0]
    phase0 = torch.rand(n, generator=gen) * ring.N_RING
    turns = ring.turns_from_heading(hd)
    r = ring.init_state(phase0, W)
    out = [ring.ring_phase(r)]
    for t in range(1, T):
        c = obs[:, t] @ Wv.T
        c = c - c.mean(1, keepdim=True)
        r = ring.ring_step(r, turns[:, t], W, ring.SIGMA, gen, drive=g * c)
        out.append(ring.ring_phase(r))
    return torch.stack(out, 1), phase0


def readouts(ph, hd):
    theta = ring.UNITS_PER_QUARTER * hd.float()
    wrap = lambda x: ((x + ring.N_RING / 2) % ring.N_RING - ring.N_RING / 2).abs() * 360 / ring.N_RING
    d0, d180 = wrap(ph - theta), wrap(ph - theta - ring.N_RING / 2)
    last = slice(150, 200)
    m0, m180 = d0[:, last].median(1).values, d180[:, last].median(1).values
    mmin = torch.minimum(d0, d180)[:, last].median(1).values
    commit = mmin <= 20
    at0, at180 = m0 <= 20, m180 <= 20
    side = torch.where(d0 <= 20, 0, torch.where(d180 <= 20, 1, -1)).numpy()
    flips = np.array([_flipped(s) for s in side])
    n = len(commit)
    nc = int(commit.sum())
    return {"n_episodes": n, "commit": round(nc / n, 4),
            "split_theta_of_committed": round(float(at0.sum()) / nc, 4) if nc else float("nan"),
            "at_theta": round(float(at0.float().mean()), 4), "at_theta180": round(float(at180.float().mean()), 4),
            "flips": round(float(flips.mean()), 4),
            "median_final_err_deg": round(float(mmin.median()), 2)}


def _flipped(side, run=10):
    """True if a run of >= `run` steps on one side is later followed by such a run on the other."""
    first = None
    k, cur = 0, -2
    for s in side:
        k = k + 1 if s == cur else 1
        cur = s
        if s >= 0 and k == run:
            if first is None:
                first = s
            elif s != first:
                return True
    return False


def wv_symmetry(Wv):
    """Mean correlation of W_v rows 180 deg apart and 90 deg apart (two-peak check)."""
    Z = Wv - Wv.mean(1, keepdim=True)
    Z = Z / Z.norm(dim=1, keepdim=True)
    C = Z @ Z.T
    i = torch.arange(ring.N_RING)
    return (round(float(C[i, (i + 18) % 36].mean()), 4), round(float(C[i, (i + 9) % 36].mean()), 4),
            round(float(C[i, (i + 1) % 36].mean()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="dir holding s1/ and s2/")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rule", default="instar", choices=["instar", "covariance"],
                    help="instar = variant 1 (design); covariance = variant 2 (declared after variant 1 failed)")
    a = ap.parse_args()
    sfx = "" if a.rule == "instar" else "_v2"
    torch.manual_seed(0)
    torch.set_num_threads(4)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    W = ring.ring_weights()
    rows, wvrows = [], []
    res = {}
    for arena in ("s2", "s1"):
        ds = LazyTrajectories(str(Path(a.data_root) / arena))
        ia, it = split_indices(len(ds))
        assert not set(ia) & set(it)
        oa, ha = load(ds, ia)
        if a.rule == "instar":
            Wv, vbar = phase_a(oa, ha, W), None
        else:
            Wv, vbar = phase_a_covariance(oa, ha, W)
        torch.save({"W_v": Wv, "vbar": vbar, "rule": a.rule, "eta": ETA, "n_expose": N_EXPOSE, "perm_seed": PERM_SEED,
                    "arena": arena, "expose_idx": ia.tolist(), "test_idx": it.tolist()}, out / f"W_v{sfx}_{arena}.pt")
        c180, c90, c10 = wv_symmetry(Wv)
        wvrows.append({"arena": arena, "rule": a.rule, "corr_rows_180deg": c180, "corr_rows_90deg": c90,
                       "corr_rows_10deg": c10, "W_v_min": round(float(Wv.min()), 4), "W_v_max": round(float(Wv.max()), 4)})
        print(wvrows[-1], flush=True)
        del oa, ha
        ot, ht = load(ds, it)
        for g in (0.0,) + G_GRID:
            ph, _ = phase_b(ot, ht, W, Wv, g)
            r = {"arena": arena, "rule": a.rule, "g": g,
                 "condition": "W_v=0 baseline" if g == 0 else "landmark"} | readouts(ph, ht)
            res[(arena, g)] = r
            rows.append(r)
            print(r, flush=True)
    for r in rows:
        g = r["g"]
        s2, s1 = res[("s2", g)], res[("s1", g)]
        r["pass_s2"] = bool(s2["commit"] >= 0.80 and 0.30 <= s2["split_theta_of_committed"] <= 0.70 and s2["flips"] <= 0.10)
        r["pass_s1"] = bool(s1["at_theta"] >= 0.80 and s1["at_theta180"] <= 0.10)
        r["pass_all"] = r["pass_s2"] and r["pass_s1"] and g > 0
    passing = [g for g in G_GRID if next(r for r in rows if r["g"] == g)["pass_all"]]
    chosen = min(passing) if passing else None
    for f, rr in ((f"l4_ring_landmark_test{sfx}.csv", rows), (f"l4_W_v_symmetry{sfx}.csv", wvrows)):
        with open(out / f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    print("CHOSEN g:", chosen if chosen is not None else "NONE PASSES", flush=True)
    with open(out / f"l4_ring_landmark_choice{sfx}.txt", "w") as fh:
        fh.write(f"chosen g = {chosen}\npassing g = {passing}\n")


if __name__ == "__main__":
    main()
