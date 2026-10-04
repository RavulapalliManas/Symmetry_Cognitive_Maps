#!/usr/bin/env python3
"""Why does parity leak partially into the 90-degree copies of the C4 arena (0.21 / 0.08)?

Parity encodes heading as {E,S} vs {W,N} (environments/hd_encodings.py; order E,S,W,N = 0..3). A 90-degree
turn h -> h+1 keeps the parity bit for E and W and flips it for S and N; h -> h-1 keeps it for S and N;
a 180-degree turn flips every heading. So parity is HALF-invariant under 90-degree rotations and fully
broken under 180. A state in copy 0 and its image in copy k receive identical encoded inputs only while
the recent headings are ones that the rotation leaves in the same parity class.

Prediction (declared before data): the leak of a copy-0 goal into a 90-degree copy is carried by test
states whose recent headings are preserved under that rotation ({E,W} for one direction, {S,N} for the
other) and grows with the fraction of the last 5 steps with preserved headings; the 180-degree copy gets
~0 at every heading. Controls: axis -> 180-degree leak at all headings, ~0 at 90; full -> ~0 everywhere.

Method: the leak readout of analysis/c1_group_transfer.py (ridge, goal in copy 0 only, trained on all
copies; paths AND orbits held out, 2 x 2 x 3 splits), with the test predictions broken down by the current
heading and by the fraction of the last 5 steps whose heading the rotation preserves.

Peak memory: 20,000 x 500 x 8 bytes (80 MB).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import canonical, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402

PARITY = np.array([0, 0, 1, 1])        # E, S, W, N
SIGMA = 3.0


@torch.no_grad()
def collect(model, ds, hd_mode, n_states, seed=0):
    hs, ps, ids, hds, tot = [], [], [], [], 0
    for idx in torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed)):
        obs, act, pos, _ = ds[int(idx)]
        heading = act[:, 1:5].argmax(1).numpy()                     # raw compass, before encoding
        _, h, _ = model(obs.unsqueeze(0), apply_hd(act, hd_mode).unsqueeze(0))
        h = h.squeeze(0).numpy()
        if h.ndim == 3:
            h = h[0]
        n = min(len(h), len(pos), len(heading), n_states - tot)
        hs.append(h[:n]); ps.append(pos.numpy()[:n]); ids.append(np.full(n, int(idx))); hds.append(heading[:n])
        tot += n
        if tot >= n_states:
            break
    return (np.concatenate(hs).astype(float), np.concatenate(ps).astype(np.int64),
            np.concatenate(ids), np.concatenate(hds))


def preserved_fraction(hd, tid, shift, window=5):
    """Fraction of the last `window` steps (same path) whose heading keeps its parity under h -> h+shift."""
    keep = (PARITY[hd] == PARITY[(hd + shift) % 4]).astype(float)
    out = np.zeros(len(hd))
    for t in np.unique(tid):
        ix = np.where(tid == t)[0]
        c = np.convolve(keep[ix], np.ones(window), "full")[:len(ix)]
        n = np.minimum(np.arange(1, len(ix) + 1), window)
        out[ix] = c / n
    return out


def analyse(H, pos, tid, hd, n_splits=3):
    orbit, phase = orbit_and_phase(pos, "c4")
    canon = canonical(pos, "c4").astype(float)
    goal = np.exp(-((canon - np.median(canon, 0)) ** 2).sum(1) / (2 * SIGMA ** 2))
    in_goal = goal > 0.5
    y = goal * (phase == 0)
    frac = {s: preserved_fraction(hd, tid, s) for s in (1, 3)}
    acc = {}
    for s in range(n_splits):
        rng = np.random.default_rng(s)
        paths, orbs = np.unique(tid), np.unique(orbit)
        rng.shuffle(paths); rng.shuffle(orbs)
        ph, oh = np.array_split(paths, 2), np.array_split(orbs, 2)
        for i in (0, 1):
            for j in (0, 1):
                trm = np.isin(tid, ph[i]) & np.isin(orbit, oh[j])
                tem = np.isin(tid, ph[1 - i]) & np.isin(orbit, oh[1 - j])
                sc = StandardScaler().fit(H[trm])
                p = np.full(len(y), np.nan)
                p[tem] = Ridge(alpha=1.0).fit(sc.transform(H[trm]), y[trm]).predict(sc.transform(H[tem]))
                ref = np.nanmean(p[tem & (phase == 0) & in_goal])
                for k in (1, 2, 3):
                    base = tem & (phase == k) & in_goal
                    for h in range(4):
                        acc.setdefault((k, f"hd{h}"), []).append(np.nanmean(p[base & (hd == h)]) / ref if (base & (hd == h)).sum() > 5 else np.nan)
                    for s_, f in frac.items():
                        for lo, hi, tag in ((0, 0.4, "lo"), (0.6, 1.01, "hi")):
                            sel = base & (f >= lo) & (f < hi)
                            acc.setdefault((k, f"pres{s_}_{tag}"), []).append(np.nanmean(p[sel]) / ref if sel.sum() > 5 else np.nan)
    return {f"leak{k}_{key}": round(float(np.nanmean(v)), 4) for (k, key), v in sorted(acc.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n-states", type=int, default=20_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    from project5_symmetry.training.dataset import TrajectoryDataset
    payload = torch.load(a.checkpoint, map_location="cpu")
    cond, hd_mode, seed = identify(Path(a.checkpoint), payload.get("meta", {}))
    H, pos, tid, hd = collect(model_from_checkpoint(payload, torch.device("cpu")),
                              TrajectoryDataset(str(Path(a.data_root) / cond)), hd_mode, a.n_states)
    row = {"checkpoint": a.checkpoint, "condition": cond, "hd_mode": hd_mode, "seed": seed} | analyse(H, pos, tid, hd)
    print(row, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)


if __name__ == "__main__":
    main()
