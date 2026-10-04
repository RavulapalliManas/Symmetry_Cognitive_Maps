#!/usr/bin/env python3
"""E4: with a learned compass in the C2 arena, does the map fold, or anchor one orientation per episode?

Keinath et al. (2017) found rat maps in a symmetric enclosure rotating by 180 degrees between
sessions [TO VERIFY wording against the paper before any text cites it]. The model analogue: a
network given angular velocity (hd_mode 'learned') must infer absolute heading from C2-symmetric
views, so it can only (a) fold, writing x and its half-turn image Rx as one state, or (b) anchor,
committing to one of the two orientations per episode.

Per network, 100 episodes (200 steps each). For each episode, the mean population vector at each
visited cell. For each pair of episodes (e, f):
    D(e, f) = mean over cells x seen in both of corr(h_e(x), h_f(x))
            - mean over cells x with x in e and Rx in f of corr(h_e(x), h_f(Rx))
Readouts:
    med_abs_D    median |D| over pairs: 0 for a fold, large for anchoring or a fixed orientation
    frac_neg     fraction of pairs with D < 0: 0 for a fixed orientation, about 0.5 for anchoring
    consistency  with s_e = sign D(e, ref), the fraction of pairs with sign D(e, f) = s_e s_f, over
                 all choices of ref: 1 for anchoring or a fixed orientation, about 0.5 for a fold
Also computed on the first and second halves of each episode (early / late).

Ground truth (--selftest): noisy ideal place codes on real trajectories, (i) fixed orientation,
(ii) a random half-turn per episode (anchoring), (iii) folded onto X/C2.

Peak memory: 100 episodes x 324 cells x 500 units x 4 bytes (65 MB) per network.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.srsa_reference import half_turn, place_code, trajectories  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402

N_SIDE, N_EP = 18, 100


def cidx(pos):
    return (pos[:, 1].astype(int) - 1) * N_SIDE + (pos[:, 0].astype(int) - 1)   # (col, row)


ROT = cidx(half_turn(np.array([(c, r) for r in range(1, 19) for c in range(1, 19)])))   # cell -> R cell


def episode_pvs(episodes):
    """episodes: list of (H (T, U), pos (T, 2)) -> Z (E, cells, U) row-z-scored PVs, seen (E, cells)."""
    E, U = len(episodes), episodes[0][0].shape[1]
    Z, seen = np.zeros((E, N_SIDE ** 2, U), np.float32), np.zeros((E, N_SIDE ** 2), bool)
    for e, (H, pos) in enumerate(episodes):
        idx = cidx(pos)
        n = np.bincount(idx, minlength=N_SIDE ** 2)
        S = np.zeros((N_SIDE ** 2, U)); np.add.at(S, idx, H)
        ok = n > 0
        M = S[ok] / n[ok, None]
        sd = M.std(1, keepdims=True)
        good = sd[:, 0] > 0
        Zc = np.zeros_like(M); Zc[good] = (M[good] - M[good].mean(1, keepdims=True)) / sd[good]
        cells = np.where(ok)[0]
        Z[e, cells], seen[e, cells] = Zc, good
    return Z, seen


def pair_D(Z, seen):
    E, C, U = Z.shape
    same, rot = np.zeros((E, E)), np.zeros((E, E))
    ns, nr = np.zeros((E, E)), np.zeros((E, E))
    for c in range(C):
        a = seen[:, c]
        if not a.any():
            continue
        Zc = Z[:, c]
        m = np.outer(a, a)
        same += (Zc @ Zc.T / U) * m; ns += m
        b = seen[:, ROT[c]]
        mr = np.outer(a, b)
        rot += (Zc @ Z[:, ROT[c]].T / U) * mr; nr += mr
    D = np.divide(same, ns, out=np.full((E, E), np.nan), where=ns > 0) - np.divide(rot, nr, out=np.full((E, E), np.nan), where=nr > 0)
    return D


def readouts(D):
    iu = np.triu_indices(len(D), 1)
    d = D[iu]
    ok = np.isfinite(d)
    S = np.sign(np.nan_to_num(D))
    cons = []
    for ref in range(len(D)):
        s = S[:, ref].copy(); s[ref] = 1
        pred = np.outer(s, s)[iu]
        valid = ok & (S[iu] != 0) & (pred != 0)          # pred is 0 where e and ref share no cell
        if valid.any():
            cons.append(np.mean((S[iu] == pred)[valid]))
    return {"med_abs_D": round(float(np.median(np.abs(d[ok]))), 4), "frac_neg": round(float(np.mean(d[ok] < 0)), 4),
            "consistency": round(float(np.mean(cons)), 4), "n_pairs": int(ok.sum())}


def analyse(episodes):
    out = {}
    for tag, sl in (("", slice(None)), ("early_", slice(0, 100)), ("late_", slice(100, None))):
        r = readouts(pair_D(*episode_pvs([(H[sl], p[sl]) for H, p in episodes])))
        out |= {tag + k: v for k, v in r.items()}
    return out


def selftest():
    trajs, _ = trajectories("s2", N_EP, seed=11)
    rng = np.random.default_rng(0)
    centres = rng.uniform(1, 18, size=(500, 2))
    flips = rng.integers(0, 2, size=N_EP)
    noisy = lambda X: np.maximum(X + rng.normal(0, 0.1, X.shape), 0)
    eps = {"fixed": [], "anchoring": [], "folded": []}
    for t, f in zip(trajs, flips):
        p = t["pos"].astype(int)
        eps["fixed"].append((noisy(place_code(p, centres, 2.4)), p))
        eps["anchoring"].append((noisy(place_code(half_turn(p) if f else p, centres, 2.4)), p))
        eps["folded"].append((noisy(place_code(p, centres, 2.4, "C2")), p))
    want = {"fixed": lambda r: r["frac_neg"] < 0.05 and r["med_abs_D"] > 0.2,
            "anchoring": lambda r: 0.3 < r["frac_neg"] < 0.7 and r["consistency"] > 0.95 and r["med_abs_D"] > 0.2,
            "folded": lambda r: r["med_abs_D"] < 0.05 and r["consistency"] < 0.7}
    ok = True
    for name, ep in eps.items():
        r = analyse(ep)
        hit = bool(want[name](r))
        print("PASS" if hit else "FAIL", name, r, flush=True); ok &= hit
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


@torch.no_grad()
def network_episodes(model, ds, hd_mode, seed=0):
    out = []
    for i in torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:N_EP]:
        obs, act, pos, _ = ds[int(i)]
        _, h, _ = model(obs.unsqueeze(0), apply_hd(act, hd_mode).unsqueeze(0))
        h = h.squeeze(0).numpy()
        if h.ndim == 3:
            h = h[0]
        n = min(len(h), len(pos))
        out.append((h[:n].astype(np.float32), pos.numpy()[:n].astype(int)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs", help="root with */ckpt_final.pt (learned-compass and reference s2 nets)")
    ap.add_argument("--data-root", help="dir holding s2/ trajectories")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    from project5_symmetry.training.dataset import TrajectoryDataset
    ds = TrajectoryDataset(str(Path(a.data_root) / "s2"))
    for ck in sorted(Path(a.runs).rglob("ckpt_final.pt")):
        payload = torch.load(ck, map_location="cpu")
        cond, hd, seed = identify(ck, payload.get("meta", {}))
        if cond != "s2":
            continue
        row = {"path": str(ck), "hd_mode": hd, "seed": seed} | analyse(
            network_episodes(model_from_checkpoint(payload, torch.device("cpu")), ds, hd))
        print(row, flush=True)
        new = not Path(a.out).exists()
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
