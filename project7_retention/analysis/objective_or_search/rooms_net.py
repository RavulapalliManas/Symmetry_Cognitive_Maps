#!/usr/bin/env python3
"""Workstream Q: one network of the room arms on the shared bank (rooms_bank.npz). Two evaluations, kept apart:
  clean    no input dropout, no hidden noise; initial state U(0, sigma) from a fixed draw per path, the same for every network
  trained  the training evaluation: view dropout 0.15 (pRNN droplayer), hidden noise N(0, 0.03) on the main trajectory and the rollout;
           one fixed draw per path and anchor, the same for every network (paired)
Loss: the training loss's squared error in view units, per anchor: th = 0 (current view) and the mean over th = 1..5 (next five views). The
training loss is their weighted mean (1 and 5 of 6). Training uses no mask and no weights on views.
Room part of the prediction at rollout-affected steps: D = e - f (exact minus forgetful observer), g = <p - f, D> / <D, D>.
Q1 states: h after the input of step t (clean pass) at a fixed subset of known room steps (quota per lag, seeded, network-independent);
path-held-out logistic decoder as stage2_retention (5 folds by path, StandardScaler, training balanced per cell between rooms). Saved:
decision value and correctness per state.

Peak memory: chunk 150 paths x 200 x 500 x 4 B (60 MB) x 2, rollouts at most 6,000 anchors x 500 x 4 B x 3, H 55,000 x 500 x 4 B = 110 MB plus
float64 copies of one training fold (26,000 x 500 x 8 = 104 MB, two alive), torch 350 MB, bank 60 MB. Bound 1.5 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

Q = Path('~/symm/results/project7/coverage_20261124/Q').expanduser()
K, CH = 5, 150
QUOTA, LAG_SINGLE, LONG = 500, 60, ((61, 80), (81, 110), (111, 200))


def decode_subset(bank):
    """Fixed state subset for the decoder: anchor indices of known steps, quota per lag cell."""
    rng = np.random.default_rng(11)
    kn = np.flatnonzero(bank['known'])
    lag = bank['lag'][kn]
    out = []
    for lo, hi in [(k, k) for k in range(LAG_SINGLE + 1)] + list(LONG):
        ix = kn[(lag >= lo) & (lag <= hi)]
        q = QUOTA if lo == hi else 2 * QUOTA
        out.append(ix if len(ix) <= q else rng.choice(ix, q, replace=False))
    return np.sort(np.concatenate(out))


def local_cell(bank, ix):
    """Twin-paired local cell id (the smaller of the state and its twin, heading removed)."""
    st = bank['state'][ix]
    c = bank['states'][np.minimum(st, bank['twin'][st])]
    return c[:, 0].astype(int) * 64 + c[:, 1].astype(int)


WIN = ((4, 7, 3000), (8, 10, 3000), (11, 14, 3000), (15, 20, 3000), (21, 30, 4000), (31, 60, 7000))


def window_subset(bank):
    """Fixed known states per lag window (anchor indices, window index): the windowed decoder's own states (amendment 2 to the planted checks)."""
    rng = np.random.default_rng(23)
    kn = np.flatnonzero(bank['known'])
    lag = bank['lag'][kn]
    ix, wi = [], []
    for w, (lo, hi, n) in enumerate(WIN):
        c = kn[(lag >= lo) & (lag <= hi)]
        c = np.sort(c if len(c) <= n else rng.choice(c, n, replace=False))
        ix.append(c); wi.append(np.full(len(c), w))
    return np.concatenate(ix), np.concatenate(wi)


def decode_windows(H, room, cell, path, win, seed):
    """Decision values from one decoder per lag window (each path-held-out, as decode)."""
    dv = np.full(len(room), np.nan)
    for w in np.unique(win):
        m = np.flatnonzero(win == w)
        dv[m] = decode(H[m], room[m], cell[m], path[m], seed)
    return dv


def decode(H, room, cell, path, seed):
    """Path-held-out decision values and predictions (stage2_retention.path_predictions, logistic, plus decision_function)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from project5_symmetry.analysis.stage2_retention import balanced
    rng = np.random.default_rng(seed)
    dv = np.full(len(room), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(room, groups=path):
        tr = tr[balanced(room[tr], cell[tr], rng)]
        sc = StandardScaler().fit(H[tr])
        m = LogisticRegression(max_iter=2000).fit(sc.transform(H[tr]), room[tr])
        dv[te] = m.decision_function(sc.transform(H[te]))
    return dv


def roll(model, h, act_next, noise=None):
    """Views th = 0..K from states h (n, H), actions act_next (n, K, 5), zeroed views (pRNN_th._rollout_from_anchors)."""
    import torch
    out = [model.outlayer(h)]
    z = torch.zeros(len(h), 147)
    nz = torch.zeros(len(h), h.shape[1])
    for j in range(K):
        h, _ = model.rnn.cell(torch.cat([z, act_next[:, j]], 1), nz if noise is None else noise[:, j], (h, 0))
        out.append(model.outlayer(h))
    return torch.stack(out, 1)


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', default=str(Q / 'rooms_bank.npz'))
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', default=str(Q / 'rooms'))
    ap.add_argument('--modes', nargs='+', default=['clean', 'trained'])
    ap.add_argument('--no-decode', action='store_true')
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    from project7_retention.analysis.weights import jacobian_retention as jr
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fz = out / f'{a.name}.npz'
    if fz.exists():
        raise FileExistsError(fz)
    bank = dict(np.load(a.bank))
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    assert meta['mode'] == 'translation' and meta['k'] == K and meta.get('pred_offset', 0) == 0
    model = model_from_checkpoint(ck, torch.device('cpu'))
    sig = meta['hidden_init_sigma']
    tab = torch.from_numpy(bank['obs_table'].astype(np.float32) / 255.0)
    hd = torch.from_numpy(bank['states'][:, 2].astype(np.int64))
    ids = bank['path_ids']
    row = np.searchsorted(ids, bank['path'])
    t_ = bank['t']
    nA = len(t_)
    sub = decode_subset(bank)
    wsub, wwin = window_subset(bank)
    uni = np.unique(np.r_[sub, wsub])
    in_sub = np.full(nA, -1); in_sub[uni] = np.arange(len(uni))
    in_aff = np.full(nA, -1); in_aff[bank['Eix']] = np.arange(len(bank['Eix']))
    D = torch.from_numpy(bank['E'] - bank['F'])
    Ft = torch.from_numpy(bank['F'])
    H = np.zeros((len(uni), 500), np.float32)
    arr, gate = {}, None
    with torch.no_grad():
        for mode in a.modes:
            l0, l5 = np.zeros(nA, np.float32), np.zeros(nA, np.float32)
            pD, lyD = np.zeros(len(D), np.float32), np.zeros(len(D), np.float32)
            model.train(mode == 'trained')
            for c in range(0, len(ids), CH):
                g = torch.Generator().manual_seed(1000 + c)
                S = torch.from_numpy(bank['S'][c:c + CH].astype(np.int64))
                sp = torch.from_numpy(bank['speed'][c:c + CH].astype(np.float32))
                obs = tab[S]
                act = torch.cat([sp[..., None], torch.nn.functional.one_hot(hd[S], 4).float()], -1)
                n = len(S)
                h0 = torch.rand(n, 500, generator=g) * sig
                ix = np.flatnonzero((row >= c) & (row < c + CH))
                r, t = torch.from_numpy(row[ix] - c), torch.from_numpy(t_[ix].astype(np.int64))
                an = torch.stack([act[r, t + j] for j in range(1, K + 1)], 1)
                nm = nr = None
                xo = obs
                if mode == 'trained':
                    torch.manual_seed(5000 + c)
                    xo = model.droplayer(obs)
                    nm = meta['noise_std'] * torch.randn(n, 200, 500, generator=g)
                    nr = meta['noise_std'] * torch.randn(len(ix), K, 500, generator=g)
                h = model._forward_main_trajectory(xo, act, noise_main=nm if nm is not None else torch.tensor([]), state=h0)
                del nm
                ha = h[r, t]
                p = roll(model, ha, an, nr)
                if gate is None and mode == 'clean':
                    full = model._rollout_from_anchors(h, act, torch.arange(195))
                    gate = float((full[r, :, t] - p).abs().max())
                    if gate > 1e-5:
                        raise SystemExit(f'rollout gate {gate}')
                    del full
                y = torch.stack([obs[r, t + j] for j in range(K + 1)], 1)
                se = ((p - y) ** 2).mean(2).numpy()
                l0[ix], l5[ix] = se[:, 0], se[:, 1:].mean(1)
                k = in_aff[ix]
                m = np.flatnonzero(k >= 0)
                if len(m):
                    P, kk = p[m, 1:].reshape(len(m), -1), torch.from_numpy(k[m])
                    pD[k[m]] = ((P - Ft[kk]) * D[kk]).sum(1).numpy()
                    lyD[k[m]] = ((y[m, 1:].reshape(len(m), -1) - Ft[kk]) * D[kk]).sum(1).numpy()
                if mode == 'clean':
                    s = in_sub[ix]
                    H[s[s >= 0]] = ha[np.flatnonzero(s >= 0)].numpy()
                del h, p, y, obs, xo
            arr |= {f'{mode}_l0': l0, f'{mode}_l5': l5, f'{mode}_pD': pD}
            arr['yD'] = lyD
    arr['DD'] = (D ** 2).sum(1).numpy()
    t1 = time.time()
    if not a.no_decode and 'clean' in a.modes:
        ks, kw = np.searchsorted(uni, sub), np.searchsorted(uni, wsub)
        arr['dv'] = decode(H[ks], bank['room'][sub], local_cell(bank, sub), bank['path'][sub], meta['seed']).astype(np.float32)
        arr['dvw'] = decode_windows(H[kw], bank['room'][wsub], local_cell(bank, wsub), bank['path'][wsub], wwin, meta['seed']).astype(np.float32)
    np.savez_compressed(fz, **arr)
    doc = dict(name=a.name, checkpoint=a.checkpoint, step=str(ck['step']), seed=meta['seed'], arm=meta.get('arm'), meta={k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))},
               rollout_gate=gate, n_anchors=nA, n_decode=len(sub), sec_forward=round(t1 - t0), sec_total=round(time.time() - t0),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, checkpoint_sha256=jr._sha(a.checkpoint), script_sha256=jr._sha(__file__))
    (out / f'{a.name}.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc), flush=True)


if __name__ == '__main__':
    main()
