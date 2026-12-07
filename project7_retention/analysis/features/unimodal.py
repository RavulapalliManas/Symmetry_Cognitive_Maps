#!/usr/bin/env python3
"""F3 (EXPERIMENT_LEDGER.md section 40): the map with one channel kept, or one channel replaced, per network.

Channels: every observation channel and every action channel whose input is not constant on the held-out inputs.
Replacement of a channel's block of input columns, three modes:
  other   the block of another path at the same step (path i reads path i + SHIFT, one shift for every replaced channel)
  time    the path's own block in a permuted step order (one permutation per path, the same for every replaced channel)
  state   the block at a random step of any path with the same world state (within-state permutation; a deterministic
          observation channel is unchanged; the efference copy is not: the action is not a function of the state)
Conditions: full; per mode, keep_<c> (every other channel replaced), drop_<c> (only <c> replaced), all (every channel
replaced). All inputs outside the training distribution (a stated limit): the loss under each condition is reported.
Readouts, states at steps 0 .. read - 1 in steps of STRIDE, even paths fit, odd paths test:
  acc        nearest-centroid decoding of the cell (symmetry_part1.centroid_decoder), fit and test under the condition
  acc_xfer   the decoder fitted on the full condition, tested under the condition
  xy_r2      ridge regression of (x, y) on the z-scored states, mean R2 over the two coordinates
  maps       cell-mean rate maps per unit from all steps; rel = per-unit correlation of even-path and odd-path maps;
             sim[a,b] = per-unit correlation of the maps of two conditions (even paths of a, odd paths of b, averaged with
             the reverse: independent noise); sim_ratio = sim / sqrt(rel_a rel_b); medians over the active units
  loss       squared error per predicted channel of the 5-step rollout against the true observations, horizons 1..5
             (and horizon 0, the current observation) from anchors every ANCHOR_LOSS steps
Peak memory (stated before launch): inputs 200 x 201 x 160 x 4 B = 26 MB; hidden 200 x 195 x 500 x 4 B = 78 MB per
condition, one held at a time; maps 324 x 500 x 3 x 4 B x 22 conditions = 43 MB; torch 0.4 GB. Under 1.0 GB."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.features import common as C  # noqa: E402

MODES = ('other', 'time', 'state')
SHIFT = 7
STRIDE = 2
ANCHOR_LOSS = 10
RIDGE = 1e-2
SEED = 33
N_PATHS = {'default': (200, 200), 'M6': (60, 1000)}


def channels(I, X, A):
    """Input channels with a non-constant block: name -> ('obs' | 'act', slice)."""
    out = {}
    for k, s in I.slices.items():
        if X[..., s].std() > 1e-9:
            out[k] = ('obs', s)
    for k, s in I.act_slices.items():
        if A[..., s].std() > 1e-9:
            out[k] = ('act', s)
    return out


def within_state_source(st, rng):
    """(n x T,) flat index of a step of the same state, a random permutation inside each state."""
    s = st.ravel()
    o = np.lexsort((rng.random(len(s)), s))
    base = np.argsort(s, kind='stable')
    src = np.empty(len(s), int)
    src[base] = o
    return src


class Replace:
    """Replacement indices of one world's held-out inputs (the same for every condition of a network)."""

    def __init__(self, st, T, seed=SEED):
        rng = np.random.default_rng(seed)
        n = len(st)
        self.n, self.T = n, T
        self.other = (np.arange(n) + SHIFT) % n
        self.perm = np.stack([rng.permutation(T + 1) for _ in range(n)])
        self.perm_act = np.stack([rng.permutation(T) for _ in range(n)])
        self.src = within_state_source(st[:, :T + 1], rng)
        self.src_act = within_state_source(st[:, :T], rng)

    def block(self, Z, mode, act=False):
        if mode == 'other':
            return Z[self.other]
        if mode == 'time':
            p = self.perm_act if act else self.perm
            return np.take_along_axis(Z, p[..., None], 1)
        s = self.src_act if act else self.src
        return Z.reshape(-1, Z.shape[-1])[s].reshape(Z.shape)

    def apply(self, X, A, ch, replaced, mode):
        X2, A2 = X.copy(), A.copy()
        for name in replaced:
            kind, sl = ch[name]
            if kind == 'obs':
                X2[..., sl] = self.block(X[..., sl], mode)
            else:
                A2[..., sl] = self.block(A[..., sl], mode, True)
        return X2, A2


def ridge_xy(Z, Y, Zt, Yt, lam=RIDGE):
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    A = (Z - mu) / sd
    B = (Zt - mu) / sd
    my = Y.mean(0)
    G = A.T @ A + lam * len(A) * np.eye(A.shape[1])
    w = np.linalg.solve(G, A.T @ (Y - my))
    p = B @ w + my
    return float(np.mean(1 - ((Yt - p) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)))


def cell_maps(cell, H, K, half):
    import scipy.sparse as sp
    out = []
    for h in (half, ~half):
        ix = np.flatnonzero(h)
        G = sp.csr_matrix((np.ones(len(ix)), (cell[ix], np.arange(len(ix)))), shape=(K, len(ix)))
        cnt = np.asarray(G.sum(1)).ravel()
        M = np.asarray(G @ H[ix]).astype(np.float64)
        M = np.where(cnt[:, None] > 0, M / np.maximum(cnt, 1)[:, None], np.nan)
        out.append(M.astype(np.float32))
    return out


def unit_corr(a, b):
    """(U,) Pearson r over cells with both finite."""
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    a, b = a[ok] - a[ok].mean(0), b[ok] - b[ok].mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    return np.divide((a * b).sum(0), den, out=np.full(a.shape[1], np.nan), where=den > 1e-12)


def losses(core, I, Hb, A, Xtrue):
    """Sum of squared rollout error per horizon (K + 1) and column, and the count, for one batch. Hb (m, T, H)."""
    import torch
    anc = np.arange(0, I.read, ANCHOR_LOSS)
    with torch.no_grad():
        p = core._rollout_from_anchors(torch.from_numpy(Hb), torch.from_numpy(A), torch.from_numpy(anc)).numpy()      # (m, K + 1, A, D)
    K = p.shape[1] - 1
    out = np.zeros((K + 1, p.shape[-1]))
    for h in range(K + 1):
        out[h] = ((p[:, h] - Xtrue[:, anc + h]) ** 2).sum((0, 1))
    return out, len(Hb) * len(anc)


def condition(core, I, X, A, Xtrue, cell, xy, K, half, full=None):
    """One condition: hidden states of every batch, then the readouts."""
    import torch
    Hs, err, n_err = [], 0.0, 0
    for lo, b in I.batches():
        h = C.forward(core, X[lo:lo + C.BATCH, :I.T], A[lo:lo + C.BATCH], b).numpy()
        e, n = losses(core, I, h, A[lo:lo + C.BATCH], Xtrue[lo:lo + C.BATCH])
        err, n_err = err + e, n_err + n
        Hs.append(h[:, :I.read:STRIDE])
    del h
    H = np.concatenate(Hs).reshape(-1, Hs[0].shape[-1])
    return H, err / n_err


def network(rd, exp, step, tag_modes=MODES):
    from project7_retention.analysis.symmetry_part1 import centroid_decoder
    t0 = time.time()
    core, cfg = C.load(rd, step)
    if step == '0':
        C.check_step0(rd)
    n, T = N_PATHS.get(exp, N_PATHS['default'])
    I = C.Inputs(cfg, C.world_of(cfg), n, T)
    enc = [I.encode(lo, b) for lo, b in I.batches()]
    X, A = np.concatenate([x for x, _ in enc]), np.concatenate([a for _, a in enc])
    del enc
    ch = channels(I, X, A)
    rep = Replace(I.st, T)
    cell = I.w.latents['position'].label
    K = I.w.latents['position'].K
    S = I.st[:, :I.read:STRIDE]
    xyc = np.asarray(I.w.latents['position'].values, float)[:, :2]
    cell_t = np.asarray(cell)[S].ravel()
    half = np.repeat(np.arange(n) % 2 == 0, S.shape[1])
    xy = xyc[cell_t]
    row = dict(dir=str(rd), exp=exp, world=cfg['world'], seed=int(cfg['seed']), step=step, config_hash=cfg.get('config_hash'), n_paths=n, T=T,
               channels=list(ch), n_cells=K, n_steps=int(len(cell_t)), gains=I.gain, predicted=I.predicted, state_hash=C.state_hash(core), conditions={})
    conds = [('full', None, ())] + [(f'{kind}_{c}__{m}', m, r) for m in tag_modes
             for kind, sel in (('keep', lambda c: [x for x in ch if x != c]), ('drop', lambda c: [c]))
             for c in ch for r in [sel(c)]] + [(f'all__{m}', m, list(ch)) for m in tag_modes]
    maps, full_H = {}, None
    for name, mode, replaced in conds:
        X2, A2 = (X, A) if mode is None else rep.apply(X, A, ch, replaced, mode)
        H, err = condition(core, I, X2, A2, X, cell, xy, K, half)
        del X2, A2
        pred = centroid_decoder(H[half], cell_t[half], H[~half], K)
        d = dict(acc=float(np.mean(pred == cell_t[~half])), xy_r2=ridge_xy(H[half].astype(np.float64), xy[half], H[~half].astype(np.float64), xy[~half]))
        if name == 'full':
            full_H = H
        px = centroid_decoder(full_H[half], cell_t[half], H[~half], K)
        d['acc_xfer'] = float(np.mean(px == cell_t[~half]))
        M = cell_maps(cell_t, H, K, half)
        rel = unit_corr(M[0], M[1])
        act = H.std(0) > 1e-4 * max(H.std(0).max(), 1e-30)
        d['rel_median'] = float(np.nanmedian(rel[act]))
        maps[name] = (M, rel)
        cols = {k: s for k, s in I.slices.items()}
        d['loss'] = {k: dict(h0=float(err[0, s].mean()), h1_5=float(err[1:, s].mean())) for k, s in cols.items()}
        row['conditions'][name] = d
        if name != 'full':
            del H
    # similarity of the maps of the kept-channel conditions, mode 'other', with each other and with full
    keeps = [c for c in row['conditions'] if c.startswith('keep_') and c.endswith('__other')]
    sims = {}
    act = full_H.std(0) > 1e-4 * max(full_H.std(0).max(), 1e-30)
    for i, a in enumerate(['full'] + keeps):
        for b in (['full'] + keeps)[i + 1:]:
            (Ma, ra), (Mb, rb) = maps[a], maps[b]
            r = 0.5 * (unit_corr(Ma[0], Mb[1]) + unit_corr(Ma[1], Mb[0]))
            ok = act & (ra > 0.1) & (rb > 0.1)
            sims[f'{a}|{b}'] = dict(sim=float(np.nanmedian(r[act])), ratio=float(np.nanmedian((r / np.sqrt(np.where(ok, ra * rb, np.nan)))[ok])) if ok.any() else np.nan,
                                    n_ok=int(ok.sum()))
    row['map_similarity'] = sims
    row |= dict(seconds=round(time.time() - t0, 1), peak_rss_mb=C.rss_mb())
    return row


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    i, n = map(int, a.part.split('/'))
    out = Path(a.out)
    for r in json.loads(Path(a.rows).read_text())[i::n]:
        for step in ('final', '0'):
            f = out / f'{C.name_of(r, step)}.json'
            if f.exists():
                continue
            row = network(r['dir'], r['exp'], step) | dict(arm=r['arm'])
            C.save_json(f, row)
            c = row['conditions']
            print(C.utc(), f.name, row['seconds'], 's', round(row['peak_rss_mb']), 'MB', 'acc full', round(c['full']['acc'], 3), {k: round(v['acc'], 3) for k, v in c.items() if k.endswith('other')}, flush=True)


if __name__ == '__main__':
    main()
