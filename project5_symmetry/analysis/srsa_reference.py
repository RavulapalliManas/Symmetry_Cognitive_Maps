#!/usr/bin/env python3
"""A1: the sRSA reference scale. What sRSA does an IDEAL place code reach in these arenas,
under the project's own srsa() and the same trajectory statistics and subsampling as
run_map_quality.py? Without these references a value such as 0.6 has no scale.

Codes, per arena (s1 = C1, s2 = C2, s4 = C4):
  ideal        500 Gaussian place fields, centres uniform over the arena, width sigma (cells),
               heading-independent and noiseless. sigma in {1.5, 2.4, 3.5}; 2.4 matches the
               networks' measured field width (autocorrelation half-width 4.0 cells, per
               environments/topology_arenas.py).
  folded_C2    the same fields defined on X/C2: r(x) = exp(-min_g ||x - g c||^2 / 2 sigma^2),
               g in {identity, half-turn}. A position and its half-turn image get one code.
  folded_C4    the same on X/C4 (s4 only).
  shuffle      the ideal code with positions permuted: the floor.
  views        the raw egocentric observation (7 x 7 x 3 = 147 values).
  untrained    pRNN_th at random initialisation (k = 5, hidden 500), full heading encoding,
               driven through run_spectrum.collect(), the path the trained networks use.

Peak memory: srsa() on n = 5000 timepoints builds a 5000 x 5000 cosine matrix (200 MB) and
three 12.5 M-pair vectors (100 MB each), about 1 GB at peak. One (arena, code, seed) at a time.
Output: Report/data/srsa_reference.csv (one writer).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_spectrum import collect  # noqa: E402
from project5_symmetry.environments.arena import PixelObsWrapper, SymmetryArena  # noqa: E402
from project5_symmetry.environments.generate_trajectories import collect_trajectory  # noqa: E402
from project5_symmetry.evaluation.metrics import srsa  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

N_SIDE = 18          # arena interior is 1..18 in MiniGrid (col, row); half-turn: (19-c, 19-r)
N_UNITS = 500
N_SUB = 5000         # run_map_quality.map_quality subsamples min(len, 5000) with rng(0)
N_STATES = 20_000    # run_map_quality default
T = 200


def half_turn(p):
    return (N_SIDE + 1) - p


def quarter_turn(p):
    c, r = p[..., 0], p[..., 1]
    return np.stack([(N_SIDE + 1) - r, c], axis=-1)


def group(name):
    if name == "C2":
        return [lambda p: p, half_turn]
    if name == "C4":
        return [lambda p: p, quarter_turn, lambda p: quarter_turn(quarter_turn(p)),
                lambda p: quarter_turn(quarter_turn(quarter_turn(p)))]
    return [lambda p: p]


def place_code(pos, centres, sigma, fold=None):
    """(T, 2) positions -> (T, U) rates. fold = 'C2'/'C4' defines the fields on X/G."""
    pos = pos.astype(float)
    best = None
    for g in group(fold):
        gc = g(centres)
        d2 = ((pos[:, None, :] - gc[None, :, :]) ** 2).sum(-1)
        best = d2 if best is None else np.minimum(best, d2)
    return np.exp(-best / (2.0 * sigma ** 2))


def make_env(cond):
    return PixelObsWrapper(SymmetryArena(shape="square", size=N_SIDE, U=0, F=7, seed=0,
                                         use_landmarks=True, symmetry_condition=cond), tile_size=1)


def trajectories(cond, n_traj, seed):
    env = make_env(cond)
    rng = np.random.default_rng(seed)
    out = [collect_trajectory(env, T, rng=rng) for _ in range(n_traj)]
    passable = np.array(env.unwrapped.passable_positions)
    return out, passable


def subsample(h, p):
    n = min(len(h), N_SUB)
    idx = np.random.default_rng(0).choice(len(h), n, replace=False)
    return h[idx], p[idx].astype(float), n


def score(h, p):
    hs, ps, n = subsample(h, p)
    return float(srsa(hs, ps, space_metric="euclidean", max_n=n)), float(
        srsa(hs, ps, space_metric="cityblock", max_n=n))


def untrained_hidden(trajs, seed):
    torch.manual_seed(seed)
    model = pRNN_th(obs_size=147, act_size=5, k=5, hidden_size=500, cell=LayerNormRNNCellEager,
                    dropp=0.0, trunc=T, neuralTimescale=2, predOffset=0,
                    hidden_init_sigma=0.1).eval()
    ds = [(torch.from_numpy(t["obs"]), torch.from_numpy(t["act_enc"]),
           torch.from_numpy(t["pos"].astype(np.float32)), torch.from_numpy(t["heading"]))
          for t in trajs]
    with torch.no_grad():
        return collect(model, ds, "full", N_STATES, torch.device("cpu"), seed=0)


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
        ok &= bool(cond)

    rng = np.random.default_rng(1)
    p = rng.integers(1, N_SIDE + 1, size=(3000, 2))
    # 1. Plumbing: a code equal to position, Euclidean neural metric, gives exactly 1.
    r = srsa(p.astype(float), p.astype(float), neural_metric="euclidean", max_n=3000)
    check("srsa(pos, pos, euclidean) == 1", abs(r - 1.0) < 1e-9, f"{r:.6f}")
    # 2. Floor: an ideal code against permuted positions is near 0.
    centres = rng.uniform(1, N_SIDE, size=(N_UNITS, 2))
    h = place_code(p, centres, 2.4)
    r0 = srsa(h, p[rng.permutation(len(p))].astype(float), max_n=3000)
    check("shuffle near 0", abs(r0) < 0.03, f"{r0:.4f}")
    # 3. Positive control: the ideal code scores well above the floor.
    r1 = srsa(h, p.astype(float), max_n=3000)
    check("ideal code > 0.3", r1 > 0.3, f"{r1:.4f}")
    # 4. Folded code: a position and its half-turn image get identical codes.
    hf, hg = place_code(p, centres, 2.4, "C2"), place_code(half_turn(p), centres, 2.4, "C2")
    check("folded C2 partners identical", np.abs(hf - hg).max() < 1e-12, f"{np.abs(hf - hg).max():.2e}")
    # 5. The group maps the arena's passable cells onto themselves (s2: C2, s4: C4).
    for cond, gname in (("s2", "C2"), ("s4", "C4")):
        P = {tuple(x) for x in np.array(make_env(cond).unwrapped.passable_positions)}
        imgs = all({tuple(x) for x in g(np.array(sorted(P)))} == P for g in group(gname))
        check(f"{gname} maps {cond} passable set onto itself", imgs)
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-traj", type=int, default=110)   # 110 x 201 states > N_STATES
    ap.add_argument("--out", default="project5_symmetry/Report/data/srsa_reference.csv")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if not selftest():
        raise SystemExit("self-test failed; not running")

    rows = []
    for cond, folds in (("s1", []), ("s2", ["C2"]), ("s4", ["C2", "C4"])):
        for seed in range(a.seeds):
            trajs, _ = trajectories(cond, a.n_traj, seed=1000 + seed)
            pos = np.concatenate([t["pos"] for t in trajs], 0)
            obs = np.concatenate([t["obs"] for t in trajs], 0)
            centres = np.random.default_rng(seed).uniform(1, N_SIDE, size=(N_UNITS, 2))

            def add(code, sigma, h, p):
                e, c = score(h, p)
                rows.append({"arena": cond, "code": code, "sigma": sigma, "seed": seed,
                             "srsa_e": round(e, 4), "srsa_c": round(c, 4), "n_sub": min(len(h), N_SUB)})
                print(f"{cond} {code:10s} sigma={sigma} seed={seed} srsa_e={e:+.4f} srsa_c={c:+.4f}", flush=True)

            for sigma in (1.5, 2.4, 3.5):
                add("ideal", sigma, place_code(pos, centres, sigma), pos)
                for f in folds:
                    add(f"folded_{f}", sigma, place_code(pos, centres, sigma, f), pos)
            perm = np.random.default_rng(seed).permutation(len(pos))
            add("shuffle", 2.4, place_code(pos, centres, 2.4), pos[perm])
            add("views", "", obs, pos)
            hu, pu = untrained_hidden(trajs, seed)
            add("untrained", "", hu, pu)
            del trajs, pos, obs, hu, pu

    out = Path(a.out)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
