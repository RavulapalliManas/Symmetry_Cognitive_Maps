"""L6 diagnostics: repetition, path-held-out room decoding, rate asymmetry, CCGP and SD.

One network (or one synthetic code) per invocation; one CSV row out. Every metric is computed
on the 72 room x local-cell conditions of the two-room translation maze.

  repetition        run_compartments.repetition_index, unchanged
  gen, seen, within_r2   run_compartments.decode_room, unchanged
  path_logit, path_knn, block_logit
                    room_decoding_block.py logic, unchanged (same rng sequence): logistic and
                    k-NN with GroupKFold(5) by path; block = paths AND cells split in halves, 2x2
  rate_asymmetry    run_weakbreak_snr.rate_asymmetry, unchanged (no position matching)
  rate_asym_matched the same ratio on occupancy-matched means: each unit's mean over the
                    matched cells' rate maps (cells with >= 5 samples in both rooms), so unequal
                    occupancy of the two rooms cannot produce it
  ccgp_room         Bernardi et al. 2020 CCGP for the room dichotomy across positions: train a
                    linear room decoder on half the local cells, test on the other half. Paths
                    are split too (train half i, test half 1-i), so path identity cannot leak.
  ccgp_pos          CCGP for balanced dichotomies of the 36 local cells across rooms: train in
                    room A, test in room B, and the reverse; paths split as above.
  sd                shattering dimensionality: mean held-out accuracy over random balanced
                    dichotomies of the 72 conditions; train on one path half, test on the other.
  ctx_block_logit   (gated nets) block_logit computed on the context units c instead of h.

Bernardi metrics use n_per states per condition (random subsample), StandardScaler fitted on
the training set, LogisticRegression(max_iter=2000), balanced accuracy.

Synthetic codes (--synthetic): built on the REAL positions and path ids of a store, so occupancy
and dwell are realistic. 500 units, Gaussian place fields on the 6x6 local grid, rectified, with
iid noise and a per-(path, unit) offset (path identity that a non-path-held-out decoder could use).
  fold    room B uses room A's fields
  global  room B draws new, independent fields
  rate    room B uses room A's fields times a per-unit gain exp(N(0, gain_sd)), gain_sd 0.4
  rate_weak  the same with gain_sd 0.1

Peak memory: n_states x 500 x 4 bytes (80 MB at 40,000) for H, a float64 copy per fit; the
dataset is read lazily (one .npz per trajectory used), never all 10,000 at once.
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_compartments import (_balance, decode_room,  # noqa: E402
                                                          label_rooms, repetition_index)
from project5_symmetry.analysis.run_weakbreak_snr import rate_asymmetry  # noqa: E402
from project5_symmetry.environments.compartment_arenas import SIZE  # noqa: E402

N_COND = 2 * SIZE * SIZE


class LazyTrajectoryDataset:
    """TrajectoryDataset's file order and item tuple, loaded on demand."""

    def __init__(self, data_dir):
        self.files = sorted(glob.glob(str(Path(data_dir) / 'traj_*.npz')))
        if not self.files:
            raise FileNotFoundError(f'no traj_*.npz in {data_dir}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        return (torch.from_numpy(d['obs']), torch.from_numpy(d['act_enc']),
                torch.from_numpy(d['pos'].astype(np.float32)), torch.from_numpy(d['heading']))


class TintedLazyDataset(LazyTrajectoryDataset):
    """L6 redesign eval data: an untinted base store with the room-B tint added in float, by the
    same rule as training/float_tint_store.FloatTintStore (no pixel noise, as every other eval)."""

    def __init__(self, data_dir, tint):
        super().__init__(data_dir)
        self.tint = float(tint)

    def __getitem__(self, i):
        from project5_symmetry.training.float_tint_store import room_b_mask
        obs, act, pos, hd = super().__getitem__(i)
        if self.tint:
            m = torch.from_numpy(room_b_mask(pos.numpy().astype(int))).to(obs.dtype)
            obs = obs + self.tint * m.unsqueeze(-1)
        return obs, act, pos, hd


@torch.no_grad()
def collect(model, ds, n_states, seed=0, with_ctx=False):
    """room_decoding_block.collect_with_ids (lesion_p=0), plus the context units if asked."""
    hs, ps, ids, cs, tot = [], [], [], [], 0
    g = torch.Generator().manual_seed(seed)
    for idx in torch.randperm(len(ds), generator=g):
        obs, act, pos, _ = ds[int(idx)]
        if with_ctx:
            _, h, _, c = model(obs.unsqueeze(0), act.unsqueeze(0), return_ctx=True)
        else:
            _, h, _ = model(obs.unsqueeze(0), act.unsqueeze(0))
        h = h.squeeze(0).numpy()
        take = min(h.shape[0], n_states - tot)
        hs.append(h[:take]); ps.append(pos.numpy()[:h.shape[0]][:take].astype(int))
        ids.append(np.full(take, int(idx)))
        if with_ctx:
            cs.append(c.squeeze(0).numpy()[:take])
        tot += take
        if tot >= n_states:
            break
    C = np.concatenate(cs, 0) if with_ctx else None
    return np.concatenate(hs, 0), np.concatenate(ps, 0), np.concatenate(ids), C


def collect_positions(ds, n_states, seed=0):
    """The positions and path ids collect() would visit, without a model (T_k = 195 per path)."""
    ps, ids, tot = [], [], 0
    g = torch.Generator().manual_seed(seed)
    for idx in torch.randperm(len(ds), generator=g):
        _, act, pos, _ = ds[int(idx)]
        n = act.shape[0] - 5
        take = min(n, n_states - tot)
        ps.append(pos.numpy()[:n][:take].astype(int)); ids.append(np.full(take, int(idx)))
        tot += take
        if tot >= n_states:
            break
    return np.concatenate(ps, 0), np.concatenate(ids)


def _fit_predict(X, y, tr, te, knn=False):
    sc = StandardScaler().fit(X[tr])
    clf = (KNeighborsClassifier(n_neighbors=15, weights='distance') if knn
           else LogisticRegression(max_iter=2000))
    return clf.fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))


def room_block(H, room, loc, tid, seed):
    """room_decoding_block.main, lines from `rng = ...` to `blk`, unchanged."""
    rng = np.random.default_rng(seed)
    m = room >= 0
    Hm, y, L, t = H[m], room[m], loc[m], tid[m]
    keep = _balance(y, rng)
    Hm, y, L, t = Hm[keep], y[keep], L[keep], t[keep]
    cells = L[:, 0] * SIZE + L[:, 1]
    pred_l, pred_k = np.empty_like(y), np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(Hm, y, groups=t):
        pred_l[te] = _fit_predict(Hm, y, tr, te)
        pred_k[te] = _fit_predict(Hm, y, tr, te, knn=True)
    paths, cs = np.unique(t), np.unique(cells)
    rng.shuffle(paths); rng.shuffle(cs)
    ph, chh = np.array_split(paths, 2), np.array_split(cs, 2)
    blk = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.where(np.isin(t, ph[i]) & np.isin(cells, chh[j]))[0]
            te = np.where(np.isin(t, ph[1 - i]) & np.isin(cells, chh[1 - j]))[0]
            blk.append(np.mean(_fit_predict(Hm, y, tr, te) == y[te]))
    return float(np.mean(pred_l == y)), float(np.mean(pred_k == y)), float(np.mean(blk)), int(len(y))


def rate_asym_matched(H, room, loc, top_n=100, min_count=5):
    maps = np.full((2, SIZE * SIZE, H.shape[1]), np.nan)
    for rm in (0, 1):
        for i in range(SIZE):
            for j in range(SIZE):
                sel = (room == rm) & (loc[:, 0] == i) & (loc[:, 1] == j)
                if sel.sum() >= min_count:
                    maps[rm, i * SIZE + j] = H[sel].mean(0)
    ok = np.isfinite(maps[0]).all(1) & np.isfinite(maps[1]).all(1)
    if ok.sum() < 8:
        return float('nan')
    ra, rb = maps[0][ok].mean(0), maps[1][ok].mean(0)
    top = np.argsort(H.var(0))[-top_n:]
    den = np.abs(ra[top]) + np.abs(rb[top])
    good = den > 1e-8
    return float(np.median(np.abs(ra[top][good] - rb[top][good]) / den[good])) if good.any() else float('nan')


def bernardi(H, room, loc, tid, seed, n_per=60, n_sd=100, n_pos=30, n_rep=5, min_count=20):
    """CCGP (room across cells; position dichotomies across rooms) and SD over 72 conditions."""
    rng = np.random.default_rng(seed + 7)
    m = room >= 0
    X, t = H[m], tid[m]
    cell = loc[m, 0] * SIZE + loc[m, 1]
    rm = room[m]
    cond = rm * SIZE * SIZE + cell
    idx, n_missing = [], 0
    for c in range(N_COND):
        ix = np.where(cond == c)[0]
        if len(ix) < min_count:
            n_missing += 1
            continue
        idx.append(rng.choice(ix, min(n_per, len(ix)), replace=False))
    idx = np.concatenate(idx)
    X, t, cell, rm, cond = X[idx], t[idx], cell[idx], rm[idx], cond[idx]
    present = np.unique(cond)

    def acc(y, tr, te):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            return np.nan
        return balanced_accuracy_score(y[te], _fit_predict(X, y, tr, te))

    def path_halves():
        p = rng.permutation(np.unique(t))
        h = np.array_split(p, 2)
        return np.isin(t, h[0]), np.isin(t, h[1])

    P = path_halves()
    sd = []
    for _ in range(n_sd):
        pos_set = rng.choice(present, len(present) // 2, replace=False)
        y = np.isin(cond, pos_set).astype(int)
        sd.append(np.nanmean([acc(y, np.where(P[i])[0], np.where(P[1 - i])[0]) for i in (0, 1)]))

    cr = []
    for _ in range(n_rep):
        Pr = path_halves()
        cs = rng.permutation(SIZE * SIZE)
        ch = np.array_split(cs, 2)
        for i in (0, 1):
            for j in (0, 1):
                tr = np.where(Pr[i] & np.isin(cell, ch[j]))[0]
                te = np.where(Pr[1 - i] & np.isin(cell, ch[1 - j]))[0]
                cr.append(acc(rm, tr, te))

    cp = []
    for _ in range(n_pos):
        s = rng.choice(SIZE * SIZE, SIZE * SIZE // 2, replace=False)
        y = np.isin(cell, s).astype(int)
        for src in (0, 1):
            for i in (0, 1):
                tr = np.where((rm == src) & P[i])[0]
                te = np.where((rm == 1 - src) & P[1 - i])[0]
                cp.append(acc(y, tr, te))
    return {'ccgp_room': float(np.nanmean(cr)), 'ccgp_pos': float(np.nanmean(cp)),
            'sd': float(np.nanmean(sd)), 'n_cond': int(len(present)), 'n_cond_missing': n_missing,
            'n_bernardi_states': int(len(idx))}


def all_metrics(H, P, tid, seed, C=None):
    room, loc = label_rooms(P, 'translation')
    rep, ncells = repetition_index(H, room, loc)
    gen, seen, r2 = decode_room(H, room, loc, seed=seed)
    pl, pk, blk, n_rooms = room_block(H, room, loc, tid, seed)
    row = {'repetition': rep, 'n_cells_matched': ncells, 'gen': gen, 'seen': seen, 'within_r2': r2,
           'path_logit': pl, 'path_knn': pk, 'block_logit': blk, 'n_states_rooms_balanced': n_rooms,
           'rate_asymmetry': rate_asymmetry(H, room), 'rate_asym_matched': rate_asym_matched(H, room, loc)}
    row |= bernardi(H, room, loc, tid, seed)
    if C is not None:
        row['ctx_block_logit'] = room_block(C, room, loc, tid, seed)[2]
        row['ctx_sd_over_states'] = float(C.std(0).mean())
    return row


def synthetic_code(P, tid, kind, seed, n_units=500, field_sd=1.0, noise_sd=0.1, path_sd=0.05):
    rng = np.random.default_rng(seed)
    room, loc = label_rooms(P, 'translation')
    ca = rng.uniform(-0.5, SIZE - 0.5, (n_units, 2)); amp = rng.uniform(0.5, 1.5, n_units)
    cb = rng.uniform(-0.5, SIZE - 0.5, (n_units, 2)); amp_b = rng.uniform(0.5, 1.5, n_units)
    gain = {'rate': np.exp(rng.normal(0, 0.4, n_units)),
            'rate_weak': np.exp(rng.normal(0, 0.1, n_units))}.get(kind, np.ones(n_units))

    def fields(L, c, a):
        d2 = ((L[:, None, :].astype(float) - c[None]) ** 2).sum(-1)
        return a * np.exp(-d2 / (2 * field_sd ** 2))

    H = np.zeros((len(P), n_units))
    a_ = room == 0
    b_ = room == 1
    H[a_] = fields(loc[a_], ca, amp)
    if kind == 'global':
        H[b_] = fields(loc[b_], cb, amp_b)
    else:
        H[b_] = gain * fields(loc[b_], ca, amp)
    paths = np.unique(tid)
    off = rng.normal(0, path_sd, (len(paths), n_units))
    H += off[np.searchsorted(paths, tid)]
    H += rng.normal(0, noise_sd, H.shape)
    return np.maximum(H, 0.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint')
    ap.add_argument('--arch', choices=['prnn', 'ctx', 'arms'], default='prnn')
    ap.add_argument('--eval-base', default=None,
                    help='L6 redesign: untinted base store (e.g. weakbreak/d0p00); tint added in float')
    ap.add_argument('--eval-tint', type=float, default=None,
                    help='L6 redesign: room-B tint for --eval-base (arms default: the checkpoint tint)')
    ap.add_argument('--synthetic', choices=['fold', 'global', 'rate', 'rate_weak'])
    ap.add_argument('--synthetic-store', default='weakbreak/d0p00')
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--n-states', type=int, default=40_000)
    ap.add_argument('--seed', type=int, default=0, help='synthetic only')
    ap.add_argument('--label', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)

    if a.synthetic:
        ds = LazyTrajectoryDataset(Path(a.data_root) / a.synthetic_store)
        P, tid = collect_positions(ds, a.n_states, a.seed)
        H = synthetic_code(P, tid, a.synthetic, a.seed)
        row = {'label': a.label or f'synthetic_{a.synthetic}', 'kind': a.synthetic, 'seed': a.seed,
               'store': a.synthetic_store} | all_metrics(H, P, tid, a.seed)
    else:
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        meta = ck['meta']
        if a.arch == 'ctx':
            from project5_symmetry.training.context_gain import context_model_from_checkpoint
            model = context_model_from_checkpoint(ck, torch.device('cpu'))
        elif a.arch == 'arms':
            from project5_symmetry.training.context_arms import arm_model_from_checkpoint
            model = arm_model_from_checkpoint(ck, torch.device('cpu'))
        else:
            from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
            model = model_from_checkpoint(ck, torch.device('cpu'))
        if a.arch == 'arms' or a.eval_base is not None:
            base = a.eval_base or meta['store']
            tint = a.eval_tint if a.eval_tint is not None else meta['tint']
            ds = TintedLazyDataset(Path(a.data_root) / base, tint)
        else:
            base, tint = None, None
            ds = LazyTrajectoryDataset(Path(a.data_root) / meta['store'])
        H, P, tid, C = collect(model, ds, a.n_states, meta['seed'], with_ctx=(a.arch in ('ctx', 'arms')))
        row = {'label': a.label, 'arch': a.arch, 'checkpoint': a.checkpoint, 'step': ck.get('step'),
               'store': meta['store'], 'd_prime': meta.get('d_prime'), 'seed': meta['seed']}
        if base is not None:
            row |= {'arm': meta.get('arm', 'none'), 'eval_base': base, 'eval_tint': tint}
        row |= all_metrics(H, P, tid, meta['seed'], C)
    row = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}
    print(row, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)


if __name__ == '__main__':
    main()
