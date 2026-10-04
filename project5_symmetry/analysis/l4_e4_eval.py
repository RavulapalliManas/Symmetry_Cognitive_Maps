#!/usr/bin/env python3
"""L4 / E4: anchoring vs folding for networks with a ring-coded heading input (and references).

e4_anchoring.analyse is reused unchanged (same 100 episodes: randperm(seed 0)[:100] of s2). Three
additions, each validated on synthetic codes in --selftest before any network is scored:

1. res_*  e4 readouts on hidden states with the linear effect of the heading-input block (ring
          activity, or the 4-d heading code for references) regressed out over all 100 x 200 states
          (least squares with intercept). Why: a heading input that differs between episodes by a
          half turn enters the hidden state directly, and at the same visited cell this embedding
          alone makes D(e, f) change sign with the offset -- the anchoring signature -- even when the
          spatial code is folded. The self-test builds exactly that case.
2. follow agreement between each episode's map orientation and its heading-module offset.
          Orientation: sign of the leading eigenvector of D (NaN -> 0). Offset: b in {0, 1} (offset,
          ring_c2 arms) or the continuous offset o (ring arm), split into two half circles at the best
          of 72 boundaries. follow = max(agree, 1 - agree). Null: 200 permutations of the offsets
          across episodes; follow_null95 = 95th percentile.
3. dcos   Pearson correlation of D(e, f) with cos(o_e - o_f) over episode pairs (continuous offsets).

Episode heading input: offset / ring_c2 / ring arms from experiments/l4_ring.encode_act with a
per-episode generator (seed 1000 + episode index), so every network sees the same offsets.
References: hd_mode 'learned' (turn one-hot), 'full' / 'axis' (true-heading codes) via apply_hd.

Peak memory: 100 x 200 x 500 float32 hidden states (40 MB) + residual copy + e4's PV tensor
(100 x 324 x 500 x 4 B = 65 MB). One network per process.
Usage:
  l4_e4_eval.py --selftest --out-dir ~/symm/results/checks/L4
  l4_e4_eval.py --checkpoint <ckpt_final.pt> --data-root ~/symm/data/symmetry --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.e4_anchoring import N_EP, analyse, episode_pvs, pair_D  # noqa: E402
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.srsa_reference import half_turn, place_code, trajectories  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402
from project5_symmetry.experiments import l4_ring as ring  # noqa: E402
from utils.Architectures import load_prnn_state_dict, pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402

N_PERM, N_SPLIT = 200, 72
GT_RULES = {  # declared before any network was scored
    "anchor_b": "res_consistency >= 0.95 and 0.30 <= res_frac_neg <= 0.70 and follow >= 0.95",
    "anchor_o": "res_consistency >= 0.95 and 0.30 <= res_frac_neg <= 0.70 and follow >= 0.95 and follow > follow_null95",
    "fold_b": "res_consistency <= 0.70 and res_follow <= res_follow_null95",
    "fold_o": "res_consistency <= 0.70 and res_follow <= res_follow_null95",
    "fold_none": "res_consistency <= 0.70",
    "fixed": "res_frac_neg <= 0.05 and res_consistency >= 0.95",
}


class LazyTrajectories:
    """TrajectoryDataset's file order and item format, loading each file only when indexed.
    TrajectoryDataset preloads all 10,000 files (1.2 GB of observations); the analyses touch
    100-210 of them. Items are produced by TrajectoryDataset._load itself, so they are identical."""

    def __init__(self, data_dir):
        import glob
        from project5_symmetry.training.dataset import TrajectoryDataset
        from utils.data_schema import TRAJECTORY_FMT
        self.files = sorted(glob.glob(str(Path(data_dir) / TRAJECTORY_FMT.replace("{i:05d}", "*"))))
        if not self.files:
            raise FileNotFoundError(f"No .npz files in {data_dir}")
        self._load = TrajectoryDataset._load

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return self._load(None, self.files[idx])


# ── readouts ─────────────────────────────────────────────────────────────────

def D_matrix(episodes):
    return pair_D(*episode_pvs(episodes))


def orientation(D):
    M = np.nan_to_num(D)
    M = (M + M.T) / 2
    w, V = np.linalg.eigh(M)
    v = V[:, -1]
    return np.where(v >= 0, 1, -1)


def _agree_binary(s, b):
    a = np.mean(s == (1 - 2 * b))
    return max(a, 1 - a)


def _agree_split(s, o):
    best = 0.0
    for c in np.arange(N_SPLIT) * 2 * np.pi / N_SPLIT:
        best = max(best, _agree_binary(s, (np.cos(o - c) < 0).astype(int)))
    return best


def follow_stats(D, offset_units, kind, seed=0):
    """kind 'binary' (offsets 0 / 18 units) or 'circular'. Returns follow, null mean, null 95th pct."""
    if kind is None:
        return {"follow": "", "follow_null_mean": "", "follow_null95": ""}
    s = orientation(D)
    if kind == "binary":
        x = (np.round(offset_units) % ring.N_RING == 2 * ring.UNITS_PER_QUARTER).astype(int)
        f = _agree_binary
    else:
        x = np.asarray(offset_units) * 2 * np.pi / ring.N_RING
        f = _agree_split
    rng = np.random.default_rng(seed)
    null = np.array([f(s, rng.permutation(x)) for _ in range(N_PERM)])
    return {"follow": round(float(f(s, x)), 4), "follow_null_mean": round(float(null.mean()), 4),
            "follow_null95": round(float(np.quantile(null, 0.95)), 4)}


def dcos(D, offset_units):
    if offset_units is None:
        return ""
    o = np.asarray(offset_units) * 2 * np.pi / ring.N_RING
    C = np.cos(o[:, None] - o[None, :])
    iu = np.triu_indices(len(D), 1)
    d, c = D[iu], C[iu]
    ok = np.isfinite(d)
    if np.std(c[ok]) < 1e-9:
        return ""
    return round(float(np.corrcoef(d[ok], c[ok])[0, 1]), 4)


def residualize(episodes, inputs):
    """Regress each unit on [inputs, 1] over all states; return episodes with residual H."""
    H = np.concatenate([h for h, _ in episodes]).astype(np.float64)
    X = np.concatenate(inputs).astype(np.float64)
    X = np.concatenate([X, np.ones((len(X), 1))], 1)
    beta, *_ = np.linalg.lstsq(X, H, rcond=None)
    R = (H - X @ beta).astype(np.float32)
    out, i = [], 0
    for h, p in episodes:
        out.append((R[i:i + len(h)], p))
        i += len(h)
    return out


def score(episodes, inputs, offset_units, kind):
    row = analyse(episodes)
    D = D_matrix(episodes)
    row |= follow_stats(D, offset_units, kind)
    row["dcos"] = dcos(D, offset_units) if kind == "circular" else ""
    res = residualize(episodes, inputs)
    r2 = analyse(res)
    row |= {"res_" + k: v for k, v in r2.items()}
    Dr = D_matrix(res)
    row |= {"res_" + k: v for k, v in follow_stats(Dr, offset_units, kind).items()}
    row["res_dcos"] = dcos(Dr, offset_units) if kind == "circular" else ""
    return row


# ── ground truth ─────────────────────────────────────────────────────────────

def selftest(out_dir):
    trajs, _ = trajectories("s2", N_EP, seed=11)
    rng = np.random.default_rng(0)
    centres = rng.uniform(1, 18, size=(500, 2))
    E = rng.normal(0, 1, size=(500, ring.N_RING))          # input embedding of the ring code
    W = ring.ring_weights()
    b = rng.integers(0, 2, size=N_EP)
    o_cont = rng.uniform(0, ring.N_RING, size=N_EP)          # ring units
    c0 = 0.7                                                 # boundary (rad) of the rule-based anchor
    noisy = lambda X: X + rng.normal(0, 0.1, X.shape)
    cases = {k: [] for k in ("anchor_b", "anchor_o", "fold_b", "fold_o", "fold_none", "fixed")}
    inputs = {k: [] for k in cases}
    offs = {"anchor_b": 2 * ring.UNITS_PER_QUARTER * b, "fold_b": 2 * ring.UNITS_PER_QUARTER * b,
            "anchor_o": o_cont, "fold_o": o_cont, "fold_none": o_cont, "fixed": 2 * ring.UNITS_PER_QUARTER * b}
    for e, t in enumerate(trajs):
        p = t["pos"].astype(int)
        hd = torch.from_numpy(np.asarray(t["heading"], np.int64))[None]
        turns = ring.turns_from_heading(hd)
        for name in cases:
            ph = torch.tensor([ring.UNITS_PER_QUARTER * float(hd[0, 0]) + offs[name][e]])
            R = ring.run_ring(ph, turns, 0.0, W)[0].numpy()   # ideal ring code, heading + offset
            if name in ("anchor_b", "anchor_o"):
                flip = b[e] == 1 if name == "anchor_b" else np.cos(o_cont[e] * 2 * np.pi / ring.N_RING - c0) < 0
                code = place_code(half_turn(p) if flip else p, centres, 2.4)
            elif name == "fixed":
                code = place_code(p, centres, 2.4)
            else:
                code = place_code(p, centres, 2.4, "C2")
            emb = 0.0 if name == "fold_none" else 0.5 * (R @ E.T)
            cases[name].append((np.maximum(noisy(code + emb), 0).astype(np.float32), p))
            inputs[name].append(R)
    rows, ok = [], True
    for name, eps in cases.items():
        kind = "binary" if name in ("anchor_b", "fold_b", "fixed") else "circular"
        r = {"case": name, "rule": GT_RULES[name]} | score(eps, inputs[name], offs[name], kind)
        env = {k: (float(v) if v != "" else float("nan")) for k, v in r.items() if k not in ("case", "rule")}
        hit = bool(eval(GT_RULES[name], {}, env))
        r["pass"] = hit
        ok &= hit
        rows.append(r)
        print("PASS" if hit else "FAIL", name, {k: r[k] for k in ("consistency", "frac_neg", "follow", "res_consistency",
                                                                   "res_frac_neg", "res_follow", "res_follow_null95")},
              flush=True)
    write(Path(out_dir) / "l4_e4_groundtruth.csv", rows)
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


# ── networks ─────────────────────────────────────────────────────────────────

def load(ck):
    meta = ck["meta"]
    if meta.get("runner") == "run_l4_anchoring":
        m = pRNN_th(obs_size=meta["obs_size"], act_size=meta["act_size"], k=meta["k"], hidden_size=meta["hidden_size"],
                    cell=LayerNormRNNCellEager, dropp=meta.get("dropout_p", 0.0), trunc=meta["trunc"],
                    neuralTimescale=2, predOffset=meta.get("pred_offset", 0),
                    hidden_init_sigma=meta.get("hidden_init_sigma", 0.1))
        load_prnn_state_dict(m, ck["model"])
        return m.eval(), meta["arm"]
    return model_from_checkpoint(ck, torch.device("cpu")), meta.get("hd_mode", "full")


@torch.no_grad()
def network_episodes(model, mode, ds, seed=0):
    W = ring.ring_weights()
    eps, inputs, offs = [], [], []
    for e, i in enumerate(torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:N_EP]):
        obs, act, pos, _ = ds[int(i)]
        if mode in ring.ARMS:
            g = torch.Generator().manual_seed(1000 + e)
            a, off = ring.encode_act(act[None], [mode], W, g)
            offs.append(float(off[0]))
        else:
            a = apply_hd(act, mode)[None]
        _, h, _ = model(obs[None], a)
        h = h[0].numpy()
        n = min(len(h), len(pos))
        eps.append((h[:n].astype(np.float32), pos.numpy()[:n].astype(int)))
        inputs.append(a[0, :n, 1:].numpy())
    return eps, inputs, (np.array(offs) if offs else None)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir")
    ap.add_argument("--checkpoint")
    ap.add_argument("--data-root")
    ap.add_argument("--out")
    ap.add_argument("--torch-seed", type=int, default=0,
                    help="seeds torch's global RNG (initial hidden state inside model()); e4_anchoring leaves it unseeded")
    a = ap.parse_args()
    torch.manual_seed(a.torch_seed)
    torch.set_num_threads(4)
    if a.selftest:
        raise SystemExit(0 if selftest(a.out_dir) else 1)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, mode = load(ck)
    ds = LazyTrajectories(str(Path(a.data_root) / "s2"))
    eps, inputs, offs = network_episodes(model, mode, ds)
    kind = None if offs is None else ("circular" if mode == "ring" else "binary")
    meta = ck["meta"]
    row = {"path": a.checkpoint, "mode": mode, "seed": meta.get("seed", ""), "step": ck.get("step", "")}
    row |= score(eps, inputs, offs, kind)
    print(row, flush=True)
    write(Path(a.out), [row])


if __name__ == "__main__":
    main()
