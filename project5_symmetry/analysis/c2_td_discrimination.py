#!/usr/bin/env python3
"""C2: does a folded map slow value learning that must tell two identical rooms apart?

Model analogue of the compartment experiments (Grieves et al. 2016 recorded place fields in the
parallel and radial arrangements; whether and how the rats' task learning differed is [TO VERIFY]
against the paper before any text cites it). A readout on a FROZEN map, in the arena it learned.
No behaving agent and no development: those stay in the next paper.

Readout: linear TD(0) value function V(h) = w . h on standardized hidden states, gamma 0.9, step
0.1 / n_features (normalized LMS, so codes of different width learn at comparable rates). Reward 1
while the agent is in a 3x3 goal zone of room A (local cells rows 0-2, cols 3-5, centre (1, 4)).
Episodes are the dataset's trajectories, presented once each in a fixed random order.

At episodes 1, 2, 3, 5, 8, 12, 18 and then every 25, on held-out trajectories:
  cross   AUC of V, goal zone in A (1) against the partner zone in B (0). Needs room identity.
  within  AUC of V, goal zone in A (1) against far cells in A (Chebyshev distance >= 3) (0).
          Positive control: needs only position within a room; must succeed in both arrangements.
Episodes to criterion: the first evaluation with AUC >= 0.8 (censored at --max-eps).

Codes: trained checkpoints (run_multi --groups compartment), untrained pRNN_th (A1 constructor),
raw views (obs + action). Ground truth (--selftest): ideal place codes on the dataset's positions,
unfolded (must reach), folded so a room-B cell takes its room-A partner's code (cross must stay at
0.5, within must reach), and a dose series: folded code + Gaussian noise (sd 0.05 per unit) + a
room-B offset of size eps in {0, 0.001, 0.003, 0.01} (final cross AUC must rise with eps). The
noise is required: on a noiseless code AUC is 1.0 for ANY consistent offset (measured: eps 0.01,
0.03 and 0.1 all gave 1.0), so the dose series could not show grading without it.

Peak memory: (max_eps + n_eval) x T x n_features x 4 bytes (1,200 x 200 x 500: 480 MB) per code.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_compartments import label_rooms  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.srsa_reference import place_code  # noqa: E402
from project5_symmetry.environments.compartment_arenas import A0  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

GOAL = np.array([1, 4])
GAMMA, ALPHA0, CRIT = 0.9, 0.1, 0.8
EARLY = (1, 2, 3, 5, 8, 12, 18)


def zones(pos, mode):
    room, loc = label_rooms(pos, mode)
    d = np.abs(loc - GOAL).max(1)
    return room, (room == 0) & (d <= 1), (room == 1) & (d <= 1), (room == 0) & (d >= 3)


def trajectories(ds, n, seed):
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n]
    return [ds[int(i)] for i in order]


@torch.no_grad()
def hidden(model, trajs, lesion_p=0.0, seed=0):
    """lesion_p > 0: the in-silico head-direction lesion of analysis/lesion_compartments.collect_lesioned
    ('silence': zero the 4-d heading block on a fraction lesion_p of steps), applied at test time to a
    network trained with an intact compass. Added 2026-10-03 for the lesion -> value-learning prediction."""
    out, rng = [], np.random.default_rng(seed)
    for obs, act, pos, _ in trajs:
        if lesion_p > 0:
            act = act.clone()
            hit = torch.from_numpy(rng.random(act.shape[0]) < lesion_p)
            act[hit, 1:] = 0.0
        _, h, _ = model(obs.unsqueeze(0), act.unsqueeze(0))
        h = h.squeeze(0).numpy()
        if h.ndim == 3:
            h = h[0]
        n = min(len(h), len(pos))
        out.append((h[:n].astype(np.float32), pos.numpy()[:n].astype(int)))
    return out


def views(trajs):
    out = []
    for obs, act, pos, _ in trajs:
        n = min(len(obs), len(act), len(pos))
        out.append((np.concatenate([obs[:n].reshape(n, -1).numpy(), act[:n].numpy()], 1).astype(np.float32),
                    pos.numpy()[:n].astype(int)))
    return out


def untrained(meta, seed):
    torch.manual_seed(seed)
    return pRNN_th(obs_size=meta["obs_size"], act_size=5, k=meta["k"], hidden_size=meta["hidden_size"],
                   cell=LayerNormRNNCellEager, dropp=0.0, trunc=meta["trunc"], neuralTimescale=2,
                   predOffset=meta.get("pred_offset", 0), hidden_init_sigma=meta.get("hidden_init_sigma", 0.1)).eval()


def dwell_of(ev, mode):
    """Steps since the path entered its current room, per eval state (-1 outside rooms)."""
    out = []
    for _, p in ev:
        room = label_rooms(p, mode)[0]
        d, prev, k = np.full(len(room), -1), -2, 0
        for i, r in enumerate(room):
            k = k + 1 if r == prev else 0
            prev = r
            d[i] = k if r >= 0 else -1
        out.append(d)
    return np.concatenate(out)


def leak(V, gA, gB, farA):
    """Goal value carried into the partner zone of room B: 0 = kept in room A, 1 = equal to A's goal."""
    den = V[gA].mean() - V[farA].mean()
    return float((V[gB].mean() - V[farA].mean()) / den) if abs(den) > 1e-12 else float("nan")


def td_curve(train, ev, mode, max_eps, seed=0, mask_b=False):
    """train / ev: lists of (H (T, F), pos (T, 2)). Returns the learning curve and summary.
    Added 2026-10-03: value leakage into room B (per evaluation) and final cross AUC by steps since entry."""
    sc = StandardScaler().fit(np.concatenate([h for h, _ in train[:200]], 0))
    Hev = sc.transform(np.concatenate([h for h, _ in ev], 0))
    _, gA, gB, farA = zones(np.concatenate([p for _, p in ev], 0), mode)
    ycross, ywithin = np.r_[np.ones(gA.sum()), np.zeros(gB.sum())], np.r_[np.ones(gA.sum()), np.zeros(farA.sum())]
    w = np.zeros(Hev.shape[1])
    alpha = ALPHA0 / Hev.shape[1]
    curve = []
    for ep, (h, p) in enumerate(train[:max_eps], 1):
        X = sc.transform(h)
        room_t, gA_t = zones(p, mode)[:2]
        r = gA_t.astype(float)
        for t in range(len(X) - 1):
            if mask_b and room_t[t] == 1:     # interference test (2026-10-03): never learn from room-B states
                continue
            w += alpha * (r[t] + GAMMA * X[t + 1] @ w - X[t] @ w) * X[t]
        if ep in EARLY or ep % 25 == 0:
            V = Hev @ w
            curve.append((ep, roc_auc_score(ycross, np.r_[V[gA], V[gB]]), roc_auc_score(ywithin, np.r_[V[gA], V[farA]]),
                          leak(V, gA, gB, farA)))
    first = lambda k: next((c[0] for c in curve if c[k] >= CRIT), None)
    summ = {"eps_to_crit_cross": first(1), "eps_to_crit_within": first(2),
            "auc_cross_final": round(curve[-1][1], 4), "auc_within_final": round(curve[-1][2], 4),
            "n_goalA": int(gA.sum()), "n_partnerB": int(gB.sum()), "n_farA": int(farA.sum()),
            "leak_final": round(curve[-1][3], 4), "leak_max": round(float(np.nanmax([c[3] for c in curve])), 4)}
    # Cross AUC by steps since entry, STRATIFIED by local cell: within each goal-zone cell, room A states
    # against room B states, then a count-weighted mean. Unstratified, a memoryless folded code read 0.34
    # in the first bin (the bins hold different cell mixes per room); stratified it must read 0.5.
    V, dw = Hev @ w, dwell_of(ev, mode)
    loc = label_rooms(np.concatenate([p for _, p in ev], 0), mode)[1]
    cell = loc[:, 0] * 100 + loc[:, 1]
    for lo, hi in ((0, 2), (3, 9), (10, 10 ** 6)):
        inb = (dw >= lo) & (dw <= hi)
        aucs, ns = [], []
        for c in np.unique(cell[(gA | gB) & inb]):
            a, b = gA & inb & (cell == c), gB & inb & (cell == c)
            if a.sum() >= 3 and b.sum() >= 3:
                aucs.append(roc_auc_score(np.r_[np.ones(a.sum()), np.zeros(b.sum())], np.r_[V[a], V[b]]))
                ns.append(a.sum() + b.sum())
        summ[f"auc_cross_dwell_{lo}_{min(hi, 99)}"] = round(float(np.average(aucs, weights=ns)), 4) if aucs else float("nan")
        summ[f"n_dwell_{lo}_{min(hi, 99)}"] = int(sum(ns))
    return curve, summ


def ideal_codes(trajs, mode, seed=0):
    """Ideal place codes on the trajectories' positions: global, folded (room B -> A partner)."""
    centres = np.random.default_rng(seed).uniform(1, 23, size=(500, 2))
    off = np.random.default_rng(seed + 1).choice([-1.0, 1.0], size=500)
    noise = np.random.default_rng(seed + 2)
    out = {"ideal": [], "ideal_folded": [], "eps0": [], "eps0.001": [], "eps0.003": [], "eps0.01": []}
    for _, _, pos, _ in trajs:
        p = pos.numpy().astype(int)
        room, loc = label_rooms(p, mode)
        pf = p.copy()
        pf[room == 1] = np.stack([A0[1] + loc[room == 1, 1], A0[0] + loc[room == 1, 0]], 1)   # (col, row)
        out["ideal"].append((place_code(p, centres, 2.4).astype(np.float32), p))
        folded = place_code(pf, centres, 2.4)
        out["ideal_folded"].append((folded.astype(np.float32), p))
        z = noise.normal(0.0, 0.05, size=folded.shape)
        for e in (0, 0.001, 0.003, 0.01):
            out[f"eps{e}"].append(((folded + z + e * off * (room == 1)[:, None]).astype(np.float32), p))
    return out


def selftest(data_root, max_eps):
    ds = TrajectoryDataset(str(Path(data_root) / "translation"))
    trajs = trajectories(ds, max_eps + 100, seed=0)
    codes = ideal_codes(trajs, "translation")
    res = {}
    for name, c in codes.items():
        _, s = td_curve(c[:max_eps], c[max_eps:], "translation", max_eps)
        res[name] = s
        print(name, s, flush=True)
    checks = {
        "ideal reaches cross": res["ideal"]["eps_to_crit_cross"] is not None,
        "ideal reaches within": res["ideal"]["eps_to_crit_within"] is not None,
        "folded cross at 0.5": abs(res["ideal_folded"]["auc_cross_final"] - 0.5) < 0.02
                               and res["ideal_folded"]["eps_to_crit_cross"] is None,
        "folded reaches within": res["ideal_folded"]["eps_to_crit_within"] is not None,
        "cross AUC rises with eps": res["eps0"]["auc_cross_final"] < res["eps0.001"]["auc_cross_final"]
                                    < res["eps0.003"]["auc_cross_final"] < res["eps0.01"]["auc_cross_final"],
    }
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k, flush=True)
    ok = all(checks.values())
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def write(path, rows):
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data-root", required=True, help="dir holding translation/ and rotation/ trajectories")
    ap.add_argument("--code", choices=["network", "untrained", "views"], default="network")
    ap.add_argument("--checkpoint", help="ckpt_final.pt (network); for untrained, any compartment ckpt for its meta")
    ap.add_argument("--mode", choices=["translation", "rotation"], help="arrangement, for untrained / views")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-eps", type=int, default=1000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", help="summary CSV; the curve goes to <out stem>_curve.csv")
    ap.add_argument("--mask-room-b", action="store_true", help="skip TD updates at room-B states")
    ap.add_argument("--lesion-p", type=float, default=0.0, help="test-time HD lesion dose (network code only)")
    ap.add_argument("--use-store", action="store_true",
                    help="network code: read data from <data-root>/<meta store> (weak-break sweep)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.selftest:
        raise SystemExit(0 if selftest(a.data_root, a.max_eps) else 1)
    if a.code == "network":
        payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        mode, seed = payload["meta"]["mode"], payload["meta"]["seed"]
    else:
        mode, seed = a.mode, a.seed
    sub = payload["meta"]["store"] if (a.code == "network" and a.use_store) else mode
    trajs = trajectories(TrajectoryDataset(str(Path(a.data_root) / sub)), a.max_eps + a.n_eval, seed=1000 + seed)
    if a.code == "network":
        data = hidden(model_from_checkpoint(payload, torch.device("cpu")), trajs, lesion_p=a.lesion_p, seed=seed)
    elif a.code == "untrained":
        meta = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["meta"]
        data = hidden(untrained(meta, seed), trajs)
    else:
        data = views(trajs)
    curve, summ = td_curve(data[:a.max_eps], data[a.max_eps:], mode, a.max_eps, mask_b=a.mask_room_b)
    row = {"code": a.code, "mode": mode, "seed": seed, "checkpoint": a.checkpoint or ""} | summ
    print(row, flush=True)
    write(a.out, [row])
    write(str(Path(a.out).with_name(Path(a.out).stem + "_curve.csv")),
          [{"code": a.code, "mode": mode, "seed": seed, "episodes": e, "auc_cross": round(c, 4), "auc_within": round(w, 4),
            "leak": round(l, 4)} for e, c, w, l in curve])


if __name__ == "__main__":
    main()
