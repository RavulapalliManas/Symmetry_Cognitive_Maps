#!/usr/bin/env python3
"""Is the four-room room-decoding excess (0.262 / 0.268 against 0.25; compartments4.csv) path identity?

run_compartments4.decode_room scores room identity with two decoders that both let one path supply
training AND test states: `gen` holds out local cells, `seen` splits at random. A path stays in one
room for long stretches, so either decoder can learn path identity. In the two-room maze the excess
was path identity (room_decoding_block.py: 0.497 with whole paths held out). This is the same test at
four rooms (C4R, RESULTS_AND_IDEAS.md section 9). Chance is 0.25 for every decoder.

Per network (one checkpoint), on the same balanced room-interior states as decode_room:
  gen, seen, within_r2  run_compartments4.decode_room unchanged (the paper's two decoders)
  repetition            run_compartments4.repetition_index unchanged
  path_logit            4-way logistic, GroupKFold(5) by PATH (cells may repeat; paths never do)
  path_knn              15-NN (distance), GroupKFold(5) by path
  block_logit           logistic, paths AND local cells both split in halves, 2 x 2
  path_logit_dwell_*    path_logit accuracy by steps since entering the current room: 0-2, 3-9, 10+
                        (room_decoding_block.dwell: a path that starts inside a room counts from t = 0)

--selftest (no checkpoint) runs three synthetic codes through the same pipeline, on the path sample
of seed --seed (same permutation as a network; default 0). By default each path gives 200 states
(room_dwell_control.positions_only). A k = 5 network gives 195 hidden states per path, so it reaches
40,000 states over ~206 paths, not 200; --steps-per-path 195 reproduces a network's states exactly:
  memoryless   one-hot local cell + N(0, 0.05)              no room information   path_logit 0.25 +- 0.02
  path_id      memoryless + a random 16-d vector per path   room only via path    path_logit 0.25 +- 0.02
  room         memoryless + one-hot room + N(0, 0.05)       room information      path_logit >= 0.90
The memoryless bar is the declared ground truth (C4R item 6). The other two are added checks: path_id
must lift gen or seen while path_logit stays at chance, or the test cannot separate the hypotheses.

Seeding: torch.manual_seed(seed) before collection. pRNN_th draws its initial hidden state
(hidden_init_sigma 0.1) from the global RNG; unseeded reruns move the decoders by ~0.01-0.03.

Peak memory: trajectories are read lazily (~200 of 10,000 files; the cached TrajectoryDataset would
hold ~1.2 GB); hidden states 40,000 x 500 x 4 bytes (80 MB); StandardScaler float64 copies of the
~22,000 balanced room states, 22,000 x 500 x 8 bytes (88 MB), at most ~4 alive at once (350 MB);
k-NN distance blocks capped by sklearn working_memory = 256 MB. Expected peak < 1 GB; one network
per call.

usage: room_decoding_block4.py --checkpoint <ckpt> --data-root ~/symm/data/compartment4 --out <csv>
       room_decoding_block4.py --selftest --data-root ~/symm/data/compartment4 --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.room_decoding_block import BINS, collect_with_ids, dwell, fit_score  # noqa: E402
from project5_symmetry.analysis.room_dwell_control import positions_only  # noqa: E402
from project5_symmetry.analysis.run_compartments4 import (_balance, decode_room, label_rooms,  # noqa: E402
                                                          repetition_index)
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.compartment4 import N_ROOMS, SIZE  # noqa: E402
from project5_symmetry.training.dataset import TrajectoryDataset  # noqa: E402
from utils.data_schema import TRAJECTORY_FMT  # noqa: E402

STORE = 'parallel'
logit = lambda: LogisticRegression(max_iter=2000)  # noqa: E731
knn = lambda: KNeighborsClassifier(n_neighbors=15, weights='distance')  # noqa: E731


class LazyTrajectoryDataset(TrajectoryDataset):
    """TrajectoryDataset (same sorted files, same index order, same tensors) that reads a file only
    when indexed. The parent caches all 10,000 trajectories (~1.2 GB); the analyses touch ~200."""

    def __init__(self, data_dir: str):
        self.files = sorted(glob.glob(str(Path(data_dir) / TRAJECTORY_FMT.replace('{i:05d}', '*'))))
        if not self.files:
            raise FileNotFoundError(f'No .npz files in {data_dir}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return self._load(self.files[idx])


def prepare(H, P, tid, seed):
    """Balanced room-interior states, as decode_room draws them (same rng, same `keep`)."""
    room, loc = label_rooms(P)
    d_all = dwell(room, tid)
    rng = np.random.default_rng(seed)
    m = room >= 0
    Hm, y, L, t, d = H[m], room[m], loc[m], tid[m], d_all[m]
    keep = _balance(y, rng)
    Hm, y, L, t, d = Hm[keep], y[keep], L[keep], t[keep], d[keep]
    return Hm, y, L[:, 0] * SIZE + L[:, 1], t, d, rng, room, loc


def path_predictions(Hm, y, t, make):
    """Predictions for every state with GroupKFold(5) by path: no path is in train and test."""
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(Hm, y, groups=t):
        pred[te] = fit_score(make, Hm, y, tr, te)
    return pred


def positions_per_path(ds, n_states, seed, steps):
    """positions_only, but each path gives its first `steps` states, as collect_with_ids keeps for a
    network that returns `steps` hidden states per path (pRNN_th, k = 5: 195)."""
    ps, ids, tot = [], [], 0
    g = torch.Generator().manual_seed(seed)
    for idx in torch.randperm(len(ds), generator=g):
        _, _, pos, _ = ds[int(idx)]
        take = min(steps, n_states - tot)
        ps.append(pos.numpy()[:take].astype(int)); ids.append(np.full(take, int(idx)))
        tot += take
        if tot >= n_states:
            break
    return np.concatenate(ps, 0), np.concatenate(ids)


def memoryless_code(P, seed):
    """One-hot local cell + N(0, 0.05), exactly as room_dwell_control builds it."""
    room, loc = label_rooms(P)
    oh = np.zeros((len(P), SIZE * SIZE), dtype=np.float32)
    inside = room >= 0
    oh[np.where(inside)[0], (loc[inside, 0] * SIZE + loc[inside, 1])] = 1.0
    oh += np.random.default_rng(seed).normal(0, 0.05, oh.shape).astype(np.float32)
    return oh


def score4(H, P, tid, seed):
    gen, seen, r2 = decode_room(H, *label_rooms(P), seed=seed)
    Hm, y, cells, t, d, rng, room, loc = prepare(H, P, tid, seed)
    pred_l = path_predictions(Hm, y, t, logit)
    pred_k = path_predictions(Hm, y, t, knn)
    ok_l = pred_l == y

    paths, cs = np.unique(t), np.unique(cells)
    rng.shuffle(paths); rng.shuffle(cs)
    ph, chh = np.array_split(paths, 2), np.array_split(cs, 2)
    blk = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.where(np.isin(t, ph[i]) & np.isin(cells, chh[j]))[0]
            te = np.where(np.isin(t, ph[1 - i]) & np.isin(cells, chh[1 - j]))[0]
            blk.append(np.mean(fit_score(logit, Hm, y, tr, te) == y[te]))

    rep, ncells = repetition_index(H, room, loc)
    row = {'n_states_rooms': int(len(y)), 'n_per_room': int(len(y) // N_ROOMS), 'n_paths': int(len(paths)),
           'gen': round(gen, 4), 'seen': round(seen, 4), 'within_r2': round(r2, 4),
           'repetition': round(float(rep), 4), 'rep_cells': ncells,
           'path_logit': round(float(ok_l.mean()), 4), 'path_knn': round(float(np.mean(pred_k == y)), 4),
           'block_logit': round(float(np.mean(blk)), 4)}
    for lo, hi in BINS:
        sel = (d >= lo) & (d <= hi)
        tag = f'{lo}_{min(hi, 99)}'
        row[f'path_logit_dwell_{tag}'] = round(float(ok_l[sel].mean()), 4) if sel.any() else float('nan')
        row[f'n_dwell_{tag}'] = int(sel.sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--data-root', required=True, help='dir holding parallel/ (the compartment4 store)')
    ap.add_argument('--n-states', type=int, default=40_000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--seed', type=int, default=0,
                    help='selftest only: path sample and noise seed (a network uses its own seed)')
    ap.add_argument('--steps-per-path', type=int, default=None,
                    help='selftest only: states per path (195 = a k=5 network); default: positions_only (200)')
    a = ap.parse_args()
    torch.set_num_threads(4)
    sklearn.set_config(working_memory=256)
    ds = LazyTrajectoryDataset(str(Path(a.data_root) / STORE))
    rows = []
    if a.selftest:
        seed = a.seed
        P, tid = (positions_only(ds, a.n_states, seed) if a.steps_per_path is None
                  else positions_per_path(ds, a.n_states, seed, a.steps_per_path))
        room, _ = label_rooms(P)
        rng = np.random.default_rng(seed + 100)
        ml = memoryless_code(P, seed)
        pv = rng.normal(0, 1, (int(tid.max()) + 1, 16)).astype(np.float32)
        room_oh = np.zeros((len(P), N_ROOMS), dtype=np.float32)
        room_oh[np.where(room >= 0)[0], room[room >= 0]] = 1.0
        room_oh += rng.normal(0, 0.05, room_oh.shape).astype(np.float32)
        codes = {'memoryless': ml, 'path_id': np.concatenate([ml, pv[tid]], 1),
                 'room': np.concatenate([ml, room_oh], 1)}
        for name, Hc in codes.items():
            rows.append({'code': name, 'seed': seed, **score4(Hc, P, tid, seed)})
            print(rows[-1], flush=True)
    else:
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        meta = ck['meta']
        if meta.get('group') != 'compartment4' or meta.get('store') != 'compartment4/parallel':
            raise SystemExit(f"not a four-room checkpoint: group={meta.get('group')} store={meta.get('store')}")
        seed = meta['seed']
        torch.manual_seed(seed)
        H, P, tid = collect_with_ids(model_from_checkpoint(ck, torch.device('cpu')), ds, a.n_states, seed)
        rows.append({'code': 'network', 'checkpoint': a.checkpoint, 'seed': seed,
                     'step': ck.get('step'), **score4(H, P, tid, seed)})
        print(rows[-1], flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if a.selftest:
        r = {x['code']: x for x in rows}
        checks = [('memoryless path_logit in 0.25 +- 0.02 (declared ground truth)',
                   abs(r['memoryless']['path_logit'] - 0.25) <= 0.02),
                  ('path_id path_logit in 0.25 +- 0.02', abs(r['path_id']['path_logit'] - 0.25) <= 0.02),
                  ('path_id lifts gen or seen above 0.30', max(r['path_id']['gen'], r['path_id']['seen']) > 0.30),
                  ('room path_logit >= 0.90', r['room']['path_logit'] >= 0.90)]
        for msg, ok in checks:
            print('PASS' if ok else 'FAIL', msg)


if __name__ == '__main__':
    main()
