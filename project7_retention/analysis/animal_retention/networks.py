"""The same estimator on trained two-room networks (project5 j3 compartment runs, translation and rotation, seeds 20-27,
80,000 steps, and step 0), with units turned into Poisson spike trains at the rats' cell yield, rates and session sizes.

    python -I networks.py --runs DIR --data DIR --prep DIR --out DIR --mode translation|rotation [--seeds 20,21] [--step 80000|0]
One session: N_VISITS visits (room visits that start inside the path, drawn in path order), N units drawn from those that
pass the rats' spatial-information criterion (harland_partner.skaggs_si > 0.5 on the two room maps), mean rates drawn from
the rats' place cells. One step lasts DT_STEP s, so a session has the rats' seconds in compartments. Time since entry in
steps: BINS. State = local cell of the room (36, paired by the world symmetry) x local heading (4). Zones: distance to
the entry cell (4 classes) x heading. Conditions: 'rat' yield; 'high' (60 units, rates x 20);
'rat_plant_const' and 'rat_plant_half14': the network's own rates times a planted room code (sd 0.7, constant or with a
half-life of 14 steps) at rat yield, the recovery check on network trajectories.
Peak memory: batch of 100 paths x 200 x 500 x 4 B = 40 MB, hidden of the visits kept 80 x 8 x 40 steps x 60 units; under 1.5 GB."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project5_symmetry.analysis import harland_partner as HP  # noqa: E402
from project7_retention.analysis.animal_retention import core, session as S  # noqa: E402

BINS = (0, 4, 8, 16, 32, 10 ** 6)
DT_STEP = 0.25
N_VISITS, N_SESS = 80, 12
DELTA = {'translation': 0, 'rotation': 2}


def collect(model, ds, mode, n_visits, max_paths=1500, seed=0):
    """Room visits (entered within the path): list of (room, tau steps, local cell, local heading, hidden states)."""
    import torch
    from project5_symmetry.analysis.run_compartments import label_rooms
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(ds), generator=g)[:max_paths].numpy()
    torch.manual_seed(seed)
    out = []
    for lo in range(0, len(order), 100):
        ids = order[lo:lo + 100]
        items = [ds[int(j)] for j in ids]
        T = items[0][1].shape[0]
        O = torch.stack([x[0][:T] for x in items]); A = torch.stack([x[1] for x in items])
        with torch.no_grad():
            H = model._forward_main_trajectory(O, A)[:, :T - model.k].numpy()
        for x, h in zip(items, H):
            p = x[2].numpy().astype(int)[:len(h)]; hd = x[3].numpy().astype(int)[:len(h)]
            room, loc = label_rooms(p, mode)
            e = np.flatnonzero(np.diff(room) != 0) + 1
            for a, b in zip(e, np.r_[e[1:], len(h)]):
                if room[a] < 0 or b - a < 2:
                    continue
                lh = (hd[a:b] + (DELTA[mode] if room[a] == 1 else 0)) % 4
                out.append((int(room[a]), np.arange(b - a), loc[a:b, 0] * 6 + loc[a:b, 1], lh, h[a:b].copy()))
        if len(out) >= n_visits:
            return out[:n_visits]
    return out


def entry_cell(visits):
    c = np.array([v[2][0] for v in visits])
    return np.bincount(c, minlength=36).argmax()


def zones(door):
    i, j = np.divmod(np.arange(36), 6)
    d = np.abs(i - door // 6) + np.abs(j - door % 6)
    z = np.digitize(d, (2, 4, 6))
    return z


def make_session(visits, units, rates, rng, dt, door, train_bins=None, plant=None):
    V, N = len(visits), len(units)
    K = np.zeros((V, 5, 144, N), np.float32); D = np.zeros((V, 5, 144))
    mean = np.concatenate([v[4][:, units] for v in visits]).mean(0)
    eta = rng.normal(0, 0.7, (2, N)) if plant else None
    for i, (room, tau, cell, lh, h) in enumerate(visits):
        st = cell * 4 + lh; b = np.digitize(tau, BINS) - 1
        lam = h[:, units] / np.maximum(mean, 1e-9) * rates
        if plant:
            lam = lam * np.exp((np.ones(len(tau)) if plant == 'const' else 0.5 ** (tau / 14.0))[:, None] * eta[room])
        k = rng.poisson(lam * dt)
        np.add.at(K, (i, b, st), k); np.add.at(D, (i, b, st), dt)
    pos_of, dir_of = np.repeat(np.arange(36), 4), np.tile(np.arange(4), 36)
    zone = zones(door)[pos_of] * 4 + dir_of
    return core.Session(K, D, np.array([v[0] for v in visits]), pos_of, dir_of, zone, core.smooth_matrix(6, 6), 2, 4, train_bins=train_bins)


def place_like(visits):
    H = np.concatenate([v[4] for v in visits]); room = np.concatenate([np.full(len(v[1]), v[0]) for v in visits]); cell = np.concatenate([v[2] for v in visits])
    ok = []
    dw = [np.bincount(cell[room == c], minlength=36).astype(float) * DT_STEP for c in (0, 1)]
    M = [np.stack([np.bincount(cell[room == c], H[room == c, u], minlength=36) for u in range(H.shape[1])], 1) / np.maximum(dw[c][:, None] / DT_STEP, 1) for c in (0, 1)]
    for u in range(H.shape[1]):
        if H[:, u].std() > 0 and HP.skaggs_si([M[0][:, u], M[1][:, u]], dw) > 0.5:
            ok.append(u)
    maps = np.stack([M[0], M[1]], 1)                      # cell, room, unit
    return np.array(ok, int), maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--data', required=True); ap.add_argument('--prep', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--mode', required=True); ap.add_argument('--seeds', default='20,21,22,23,24,25,26,27'); ap.add_argument('--step', default='80000'); ap.add_argument('--perms', type=int, default=20)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    from project5_symmetry.analysis.room_decoding_block4 import LazyTrajectoryDataset
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    files = S.sessions(a.prep, ['5409', '5414'], 'Parallel' if a.mode == 'translation' else 'Radial')
    pool, yields = [], []
    for f in files:                                       # spike counts only: mean rates and yields of the sham rats
        r = S.Rat(f); dur = (r.vid >= 0).sum() * S.DT
        pool.append(np.bincount(r.sc, minlength=r.N) / dur); yields.append(r.N)
    pool = np.concatenate(pool)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in map(int, a.seeds.split(',')):
        t0 = time.time()
        ck = torch.load(Path(a.runs) / a.mode / f'seed_{seed}' / f'ckpt_{a.step}.pt', map_location='cpu', weights_only=False)
        model = model_from_checkpoint(ck, torch.device('cpu')); model.eval()
        vis = collect(model, LazyTrajectoryDataset(str(Path(a.data) / 'compartment' / a.mode)), a.mode, N_VISITS * N_SESS, seed=seed)
        door = entry_cell(vis)
        units, maps = place_like(vis)
        rng = np.random.default_rng([seed, 41])
        corr = [np.corrcoef(maps[:, 0, u], maps[:, 1, u])[0, 1] for u in units if maps[:, 0, u].std() > 0 and maps[:, 1, u].std() > 0]
        for cond in ('rat', 'high', 'rat_plant_const', 'rat_plant_half14'):
            T = {tr: [0, 0] for tr in ('all', 'early')}
            for s in range(len(vis) // N_VISITS):
                vv = vis[s * N_VISITS:(s + 1) * N_VISITS]
                n = 60 if cond == 'high' else int(rng.choice(yields))
                u = rng.choice(units, min(n, len(units)), replace=False)
                rate = rng.choice(pool, len(u)) * (20 if cond == 'high' else 1)
                state = rng.bit_generator.state
                for tr in T:                                    # the same spikes for both readouts
                    rng.bit_generator.state = state
                    sess = make_session(vv, u, np.maximum(rate, 0.02), rng, DT_STEP, door, None if tr == 'all' else (0, 1), 'const' if cond.endswith('const') else 'half' if cond.endswith('half14') else None)
                    T[tr][0] = T[tr][0] + core.loglik_terms(sess, sess.label, core.ALPHAS).sum(-1)
                    T[tr][1] = T[tr][1] + np.stack([core.loglik_terms(sess, core.permuted(sess.label, rng), core.ALPHAS).sum(-1) for _ in range(a.perms)])
            for tr, (LL, PL) in T.items():
                al = core.alpha_curve([LL]); nl = np.array([core.alpha_curve([p]) for p in PL])
                rows.append(dict(mode=a.mode, step=a.step, seed=seed, cond=cond, train=tr, n_units=len(units), n_visits=len(vis), repetition=float(np.nanmean(corr)), stay_mean=float(np.mean([len(v[1]) for v in vis])),
                                 **{f'a{b}': al[b] for b in range(5)}, **{f'null{b}': float(np.nanmean(nl[:, b])) for b in range(5)}, **{f'nhi{b}': float(np.nanquantile(nl[:, b], .975)) for b in range(5)},
                                 early_late=core.peak(LL[:2].sum(0)) - core.peak(LL[3:].sum(0))))
                print({k: (round(float(x), 2) if isinstance(x, (float, np.floating)) else x) for k, x in rows[-1].items()}, flush=True)
        print(seed, round(time.time() - t0, 1), 's', flush=True)
    with open(out / f'net_{a.mode}_{a.step}.csv', 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
