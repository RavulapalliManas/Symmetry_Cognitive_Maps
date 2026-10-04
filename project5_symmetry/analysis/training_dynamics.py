#!/usr/bin/env python3
"""How does the geometry of the code change while the networks train?

Per checkpoint (spectral_learning.py machinery, at the readout ridge lambda_rel 1e-3):
  xhalf, full  centred non-invariant variance fraction of the cell means (C2; C4 in s4; room partner map in j3),
               cross-half (even/odd path index) and all-state estimates
  phase        phase_decoding_block.block_decode (paths and orbits held out), s1/s2/s4
  eff_dim      participation ratio of the uncentered kernel spectrum; C_inv_10, C_spec_10: task-model alignment
  Pth, Pmeas   P*(0.1) for the invariant goal target: Canatar Eq. 4 (theory) and kernel ridge (20 draws)
  room         j3 only: room decoding with paths held out (room_decoding_block logic: path_logit, block_logit),
               repetition (run_compartments.repetition_index)
  loss_at, loss_win  training loss at the logged step nearest the checkpoint; mean over the logged steps in
               (step - 1000, step]
Init: j1 has no step-0 checkpoint. Step 0 there is an untrained network from the same constructor
(c2_td_discrimination.untrained, torch seed = run seed): a PROXY (is_proxy = 1, a different random draw). j3 has the
true ckpt_0; its proxy is computed as well, to check the proxy.
Fixed choices: 60,000 states per checkpoint, trajectory draw of run_spectrum.collect (seed 0) for every checkpoint;
cell means need >= 8 states and >= 1 per half; j3 goal target = Gaussian, sigma 1.5 cells, at local (1, 4) (the
c2_td_discrimination goal centre); ckpt_final is skipped (bit-identical to ckpt_80000).

Peak memory: 60,000 x 500 x 4 bytes (120 MB) of states, + standardized copies for logistic decoding (~250 MB),
+ the model; about 0.7 GB per process.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import project5_symmetry.analysis.spectral_learning as SL  # noqa: E402
from project5_symmetry.analysis.c2_td_discrimination import GOAL, untrained  # noqa: E402
from project5_symmetry.analysis.phase_decoding_block import block_decode  # noqa: E402
from project5_symmetry.analysis.phase_decoding_block import collect_with_ids as collect_j1  # noqa: E402
from project5_symmetry.analysis.room_decoding_block import collect_with_ids as collect_j3  # noqa: E402
from project5_symmetry.analysis.room_decoding_block import fit_score  # noqa: E402
from project5_symmetry.analysis.run_compartments import _balance, label_rooms, repetition_index  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment_arenas import SIZE  # noqa: E402

RUNS = Path.home() / "symm/runs_l40s"
DATA = Path.home() / "symm/data"
J1_STEPS = (5000, 10000, 20000, 40000, 60000, 80000)
J3_STEPS = (0, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 80000)
LAM_REL = 1e-3
SIGMA_J3 = 1.5


def cell_means(H, pos, tid):
    S, C = np.zeros((2, SL.GRID, SL.GRID, H.shape[1])), np.zeros((2, SL.GRID, SL.GRID), np.int64)
    for k in (0, 1):
        m = tid % 2 == k
        np.add.at(S[k], (pos[m, 0], pos[m, 1]), H[m].astype(np.float64))
        np.add.at(C[k], (pos[m, 0], pos[m, 1]), 1)
    tot = C.sum(0)
    cells = np.argwhere((tot >= SL.MIN_COUNT) & (C[0] >= 1) & (C[1] >= 1))
    i, j = cells[:, 0], cells[:, 1]
    return cells, (S[0, i, j] + S[1, i, j]) / tot[i, j][:, None], [S[k, i, j] / C[k, i, j][:, None] for k in (0, 1)]


def spectral(H, O, tg, hv, prefix):
    """H (N, D) cell means on complete orbits O (N, |G|); tg: {'inv', 'spec'} targets; hv: the two half means."""
    N, D = H.shape
    Hc = H - H.mean(0)
    c0, c1 = hv[0] - hv[0].mean(0), hv[1] - hv[1].mean(0)
    a0, a1 = c0 - c0[O].mean(1), c1 - c1[O].mean(1)
    out = {"full": SL.nontriv(Hc, O), "xhalf": float((a0 * a1).sum() / (c0 * c1).sum()), "n_cells": N}
    K = H @ H.T / D
    eta, U = np.linalg.eigh(K / N)
    eta, U = np.clip(eta[::-1], 0, None), U[:, ::-1]
    out["eff_dim"] = float(eta.sum() ** 2 / (eta ** 2).sum())
    lam = LAM_REL * eta.sum()
    for tn, f in tg.items():
        a2 = (U.T @ f) ** 2 / N
        out[f"C_{tn}_10"] = float(np.cumsum(a2)[9] / a2.sum())
        if tn == "inv":
            pw = float(np.mean(f ** 2))
            Ef = np.array([SL.theory(eta, a2, P, lam) for P in SL.P_FINE]) / pw
            out["Pth"] = SL.p_star(SL.P_FINE, Ef, 0.1)
            out["Pmeas"] = SL.p_star(SL.P_GRID, SL.measured(K, f, lam).mean(1) / pw, 0.1)
    return {f"{prefix}_{k}": v for k, v in out.items()}


def metrics_j1(H, pos, tid, arena):
    cells, M, hv = cell_means(H, pos, tid)
    row = {}
    for g in SL.GROUPS[arena]:
        sub, O = SL.orbit_index(cells, g)
        row.update(spectral(M[sub], O, SL.targets(cells[sub], g), [x[sub] for x in hv], g))
        row[f"{g}_phase"], row[f"{g}_phase_folds"] = block_decode(H, pos, tid, g)
    return row


def room_orbits(cells, mode):
    room, loc = label_rooms(cells, mode)
    idx = {(int(r), int(a), int(b)): i for i, (r, (a, b)) in enumerate(zip(room, loc)) if r >= 0}
    pairs = [(i, idx[(1, a, b)]) for (r, a, b), i in idx.items() if r == 0 and (1, a, b) in idx]
    sub = np.array([p for pr in pairs for p in pr])              # A0, B0, A1, B1, ...
    k = np.arange(len(pairs))
    O = np.zeros((2 * len(pairs), 2), int)
    O[0::2] = np.stack([2 * k, 2 * k + 1], 1)                    # each row: the cell, then its partner
    O[1::2] = np.stack([2 * k + 1, 2 * k], 1)
    return sub, O


def metrics_j3(H, pos, tid, mode, seed=0):
    cells, M, hv = cell_means(H, pos, tid)
    sub, O = room_orbits(cells, mode)
    room, loc = label_rooms(cells[sub], mode)
    f_inv = np.exp(-((loc - GOAL) ** 2).sum(1) / (2 * SIGMA_J3 ** 2))
    row = spectral(M[sub], O, {"inv": f_inv, "spec": f_inv * (room == 0)}, [x[sub] for x in hv], "room")
    # room decoding with paths held out: the logic of room_decoding_block.main
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    room_s, loc_s = label_rooms(pos, mode)
    rng = np.random.default_rng(seed)
    m = room_s >= 0
    Hm, y, L, t = H[m], room_s[m], loc_s[m], tid[m]
    keep = _balance(y, rng)
    Hm, y, L, t = Hm[keep], y[keep], L[keep], t[keep]
    cl = L[:, 0] * SIZE + L[:, 1]
    logit = lambda: LogisticRegression(max_iter=2000)
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(Hm, y, groups=t):
        pred[te] = fit_score(logit, Hm, y, tr, te)
    paths, cs = np.unique(t), np.unique(cl)
    rng.shuffle(paths); rng.shuffle(cs)
    ph, chh = np.array_split(paths, 2), np.array_split(cs, 2)
    blk = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.where(np.isin(t, ph[i]) & np.isin(cl, chh[j]))[0]
            te = np.where(np.isin(t, ph[1 - i]) & np.isin(cl, chh[1 - j]))[0]
            blk.append(np.mean(fit_score(logit, Hm, y, tr, te) == y[te]))
    row.update(room_path_logit=float(np.mean(pred == y)), room_block_logit=float(np.mean(blk)),
               repetition=float(repetition_index(H, room_s, loc_s)[0]), n_room_states=int(len(y)))
    return row


def losses(run_dir, step):
    L = json.load(open(run_dir / "training_log.json"))
    s, l = np.array(L["steps"]), np.array(L["loss"])
    w = (s > step - 1000) & (s <= step)
    return float(l[np.abs(s - step).argmin()]), float(l[w].mean()) if w.any() else float(l[np.abs(s - step).argmin()])


def run_net(a):
    torch.set_num_threads(a.threads)
    j3 = a.arena in ("translation", "rotation")
    run_dir = (RUNS / "j3_comp/compartment" / a.arena if j3 else RUNS / "j1_main" / a.arena / a.hd) / f"seed_{a.seed}"
    ds = SL.LazyTrajectories(DATA / ("compartment" if j3 else "symmetry") / a.arena)
    steps = [("proxy", 0)] + [(f"ckpt_{s}.pt", s) for s in (J3_STEPS if j3 else J1_STEPS)]
    rows = []
    for name, step in steps:
        if name == "proxy":
            meta = torch.load(run_dir / f"ckpt_{(J3_STEPS if j3 else J1_STEPS)[-1]}.pt", map_location="cpu",
                              weights_only=False)["meta"]
            model, is_proxy = untrained(meta, a.seed), 1
        else:
            ck = torch.load(run_dir / name, map_location="cpu", weights_only=False)
            assert int(ck["step"]) == step, (name, ck["step"])
            model, is_proxy = model_from_checkpoint(ck, torch.device("cpu")), 0
        if j3:
            H, pos, tid = collect_j3(model, ds, a.n_states, seed=0)
            row = metrics_j3(H, pos, tid, a.arena)
        else:
            H, pos, tid = collect_j1(model, ds, a.hd, a.n_states)
            row = metrics_j1(H, pos, tid, a.arena)
        la, lw = losses(run_dir, max(step, 1))
        rows.append(dict(arena=a.arena, hd=("full" if j3 else a.hd), seed=a.seed, step=step, is_proxy=is_proxy,
                         ckpt=name, loss_at=la, loss_win=lw, n_states=int(len(pos))) | row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        del model, H, pos, tid
    SL.write_csv(a.out, rows)


def groundtruth(a):
    """Ideal place codes (+ N(0, 0.05) per state and unit, as c1_group_transfer) on the real trajectories, through
    the same metric functions. Known answers: folded -> xhalf 0, phase / room at chance, repetition 1."""
    from project5_symmetry.analysis.c2_td_discrimination import ideal_codes
    rows = []
    for arena, folds in (("s2", (None, "C2")), ("s4", (None, "C2", "C4"))):
        ds = SL.LazyTrajectories(DATA / "symmetry" / arena)
        g = torch.Generator().manual_seed(0)
        pos, tid, tot = [], [], 0
        for idx in torch.randperm(len(ds), generator=g):
            p = ds[int(idx)][2].numpy()[:195].astype(np.int64)
            take = min(len(p), a.n_states - tot)
            pos.append(p[:take]); tid.append(np.full(take, int(idx))); tot += take
            if tot >= a.n_states:
                break
        pos, tid = np.concatenate(pos), np.concatenate(tid)
        centres = np.random.default_rng(0).uniform(1, 18, size=(500, 2))
        for f in folds:
            H = (SL.place_code(pos, centres, 2.4, f) + np.random.default_rng(1).normal(0, 0.05, (len(pos), 500))).astype(np.float32)
            rows.append(dict(arena=arena, code="ideal" if f is None else f"ideal_fold{f}") | metrics_j1(H, pos, tid, arena))
            print(rows[-1], flush=True)
            del H
    for mode in ("translation", "rotation"):
        ds = SL.LazyTrajectories(DATA / "compartment" / mode)
        g = torch.Generator().manual_seed(0)
        trajs, tid, tot = [], [], 0
        for idx in torch.randperm(len(ds), generator=g):
            t = ds[int(idx)]
            take = min(195, a.n_states - tot)
            trajs.append((t[0][:take], t[1][:take], t[2][:take], t[3][:take])); tid.append(np.full(take, int(idx)))
            tot += take
            if tot >= a.n_states:
                break
        tid = np.concatenate(tid)
        for name in ("ideal", "ideal_folded"):
            parts = [ideal_codes([t], mode)[name][0] for t in trajs]
            H = np.concatenate([h for h, _ in parts]) + np.random.default_rng(1).normal(0, 0.05, (len(tid), 500))
            pos = np.concatenate([p for _, p in parts]).astype(np.int64)
            rows.append(dict(arena=mode, code=name) | metrics_j3(H.astype(np.float32), pos, tid, mode))
            print(rows[-1], flush=True)
            del H, parts
    SL.write_csv(a.out, rows)


# -------------------------------------------------------------------------------------------- summary
def summarize(a):
    import pandas as pd
    d = Path(a.out_dir)
    df = pd.concat([pd.read_csv(f) for f in sorted(d.glob("net_*.csv"))], ignore_index=True)
    df.to_csv(d / "all_checkpoints.csv", index=False)
    j3 = df.arena.isin(["translation", "rotation"])
    # per-checkpoint table: mean, min, max, n over seeds
    mcols = [c for c in df.columns if c.endswith(("_xhalf", "_full", "_phase", "_eff_dim", "_C_inv_10", "_C_spec_10",
                                                    "_Pth", "_Pmeas", "_path_logit", "_block_logit"))] + \
            ["repetition", "loss_win"]
    mcols = [c for c in mcols if c in df.columns]
    t = df.groupby(["arena", "hd", "is_proxy", "step"])[mcols].agg(["mean", "min", "max", "count"]).reset_index()
    t.columns = ["_".join(c).strip("_") for c in t.columns]
    t.to_csv(d / "summary_by_step.csv", index=False)
    # timing: t90 (first crossing), t90_stay, max_jump; init = proxy (j1) or true ckpt_0 (j3)
    rows = []
    for (arena, hd, seed), x in df.groupby(["arena", "hd", "seed"]):
        x = x[(x.is_proxy == 0) | (~x.arena.isin(["translation", "rotation"]))].sort_values("step")
        steps = x.step.to_numpy()
        for m in mcols:
            v = x[m].to_numpy(float)
            if np.isnan(v).all():
                continue
            delta = v[-1] - v[0]
            ok = np.isfinite(delta) and delta != 0 and np.isfinite(v).all()   # censored values (nan) -> no timing
            frac = (v - v[0]) / delta if ok else np.full_like(v, np.nan)
            hit = np.where(frac >= 0.9)[0]
            stay = [i for i in range(len(v)) if np.all(frac[i:] >= 0.9)] if ok else []
            rows.append(dict(arena=arena, hd=hd, seed=seed, metric=m, init=v[0], final=v[-1], delta=delta,
                             rel_delta=delta / abs(v[0]) if v[0] != 0 else np.nan,
                             t90=steps[hit[0]] if len(hit) else np.nan, t90_stay=steps[stay[0]] if stay else np.nan,
                             max_jump=float(np.max(np.diff(frac))) if ok else np.nan,
                             jump_at=steps[1:][np.argmax(np.diff(frac))] if ok else np.nan))
    tm = pd.DataFrame(rows)
    tm.to_csv(d / "timing_per_net.csv", index=False)
    # a timing is reported only where the metric moved: |delta| >= 0.01 (fractions, accuracies, C) or >= 10 percent
    # of the init value (Pth, Pmeas, eff_dim, loss)
    rel = tm.metric.str.endswith(("_Pth", "_Pmeas", "_eff_dim", "loss_win"))
    tm["moved"] = np.where(rel, tm.rel_delta.abs() >= 0.10, tm.delta.abs() >= 0.01)
    g = tm[tm.moved].groupby(["arena", "hd", "metric"])[["t90", "t90_stay", "max_jump", "delta"]] \
        .agg(["mean", "min", "max", "count"]).reset_index()
    g.columns = ["_".join(c).strip("_") for c in g.columns]
    n_all = tm.groupby(["arena", "hd", "metric"]).size().rename("n_nets").reset_index()
    g.merge(n_all, on=["arena", "hd", "metric"]).to_csv(d / "summary_timing.csv", index=False)
    # order of emergence: map (Pth) vs partner separation (phase / room block_logit), per network
    order = []
    for (arena, hd, seed), x in tm[tm.moved].groupby(["arena", "hd", "seed"]):
        x = x.set_index("metric")
        for mp, sp in (("c2_Pth", "c2_phase"), ("c4_Pth", "c4_phase"), ("c2_Pth", "c2_xhalf"), ("c4_Pth", "c4_xhalf"),
                       ("room_Pth", "room_block_logit"), ("room_Pth", "room_xhalf")):
            if mp in x.index and sp in x.index:
                order.append(dict(arena=arena, hd=hd, seed=seed, map=mp, sep=sp, t90_map=x.t90[mp], t90_sep=x.t90[sp],
                                  map_first=int(x.t90[mp] < x.t90[sp]), sep_first=int(x.t90[sp] < x.t90[mp]),
                                  same=int(x.t90[sp] == x.t90[mp])))
    od = pd.DataFrame(order)
    od.to_csv(d / "order_per_net.csv", index=False)
    if len(od):
        od.groupby(["arena", "hd", "map", "sep"])[["map_first", "sep_first", "same"]].agg(["sum", "count"]) \
            .reset_index().to_csv(d / "summary_order.csv", index=False)
    score_predictions(df, d)
    print("wrote summaries to", d, flush=True)


def score_predictions(df, d):
    import pandas as pd
    out = []
    j1 = df[~df.arena.isin(["translation", "rotation"])]
    init = lambda x: x[x.step == 0]
    fin = lambda x: x[x.step == 80000]
    # P1
    for arena in ("s2", "s4"):
        for hd, grp in (("axis", "c2"), ("const", "c2"), ("const", "c4")):
            if f"{grp}_xhalf" not in j1.columns:
                continue
            x = j1[(j1.arena == arena) & (j1.hd == hd)]
            if not len(x) or x[f"{grp}_xhalf"].isna().all():
                continue
            ch = 0.5 if grp == "c2" else 0.25
            out.append(dict(pred="P1", arena=arena, hd=hd, group=grp, n_nets=x.seed.nunique(), n_ckpts=len(x),
                            max_abs_xhalf=x[f"{grp}_xhalf"].abs().max(), max_phase_dev=(x[f"{grp}_phase"] - ch).abs().max(),
                            held=int((x[f"{grp}_xhalf"].abs() < 0.001).all() and ((x[f"{grp}_phase"] - ch).abs() <= 0.03).all())))
    # P2
    for arena in ("s2", "s4"):
        for hd in ("full", "parity"):
            for grp in ("c2", "c4"):
                x = j1[(j1.arena == arena) & (j1.hd == hd)]
                if not len(x) or f"{grp}_xhalf" not in x or x[f"{grp}_xhalf"].isna().all():
                    continue
                i0, f0 = init(x).set_index("seed")[f"{grp}_xhalf"], fin(x).set_index("seed")[f"{grp}_xhalf"]
                dlt = (f0 - i0).dropna()
                half = 2 * dlt.std(ddof=1) / np.sqrt(len(dlt))
                out.append(dict(pred="P2", arena=arena, hd=hd, group=grp, n_nets=len(dlt), init_mean=i0.mean(),
                                init_min=i0.min(), final_mean=f0.mean(), delta_mean=dlt.mean(), delta_ci_half=half,
                                held=int(i0.mean() > 0.01 and (i0 > 0.01).all() and abs(dlt.mean()) > 0.01
                                         and abs(dlt.mean()) > half)))
    # P3
    for arena in ("s2", "s4", "translation", "rotation"):
        for hd in ("full", "parity", "axis", "const"):
            x = df[(df.arena == arena) & (df.hd == hd) & ((df.is_proxy == 0) | (df.step > 0) | (~df.arena.isin(["translation", "rotation"])))]
            for grp in (("room",) if arena in ("translation", "rotation") else SL.GROUPS[arena]):
                c = f"{grp}_Pth"
                if not len(x) or c not in x or x[c].isna().all():
                    continue
                i0, f0 = init(x).set_index("seed")[c], fin(x).set_index("seed")[c]
                out.append(dict(pred="P3", arena=arena, hd=hd, group=grp, n_nets=len(f0), init_mean=i0.mean(),
                                final_mean=f0.mean(), n_improved=int((f0 < i0).sum()), held=int((f0 < i0).all())))
    # P4
    for mode in ("rotation", "translation"):
        x = df[(df.arena == mode) & (df.is_proxy == 0)]
        if not len(x):
            continue
        i0, f0 = init(x).set_index("seed").room_block_logit, fin(x).set_index("seed").room_block_logit
        if mode == "rotation":
            held = int(((f0 - i0) > 0.10).all() and (f0 > 0.75).all())
        else:
            held = int(x.room_block_logit.between(0.45, 0.55).all())
        out.append(dict(pred="P4", arena=mode, hd="full", group="room", n_nets=len(f0), init_mean=i0.mean(),
                        final_mean=f0.mean(), min_any=x.room_block_logit.min(), max_any=x.room_block_logit.max(),
                        held=held))
    pd.DataFrame(out).to_csv(d / "predictions_scored.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["net", "groundtruth", "summarize"], required=True)
    ap.add_argument("--arena", choices=["s1", "s2", "s4", "translation", "rotation"])
    ap.add_argument("--hd", default="full")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n-states", type=int, default=60_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--out-dir")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    {"net": run_net, "groundtruth": groundtruth, "summarize": summarize}[a.stage](a)


if __name__ == "__main__":
    main()
