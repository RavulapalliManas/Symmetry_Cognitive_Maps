#!/usr/bin/env python3
"""P2: the 12 arena x signal cells of Table 2 against the correct input limit, the windowed observers and the history ceiling, on
the decoder's own test states (frozen.json, P2). Trained (replicate sweep j1_main) and step 0 (rebuilt from seed).

Stages: check (planted and known-answer), observers (12 cells), networks (--cond --hd), aggregate.
Peak memory: 20,000 states x 500 x 4 B = 40 MB; observers: chunks of 1,000 states x 1,296 x 8 B = 10 MB, 5 live copies; the
history filter 110 paths x 1,296 x 8 B = 1 MB. Bound 0.8 GB.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

OUT = C.P / 'p2'
CONDS, MODES = ('s1', 's2', 's4'), ('full', 'parity', 'axis', 'const')
MS = (1, 2, 3, 5, 10, 20)
N_STATES = 20000
CKPT = C.P / 'inputs/runs_l40s/j1_main'


def sig(hd):
    return 'flip' if hd == 'parity' else hd


def block_folds(pos, tid, seed=0):
    """The balanced rows and the four (train, test) folds of phase_decoding_block.block_decode, in row indices of the full set."""
    from project5_symmetry.analysis.run_phase_decoding import _balance, orbit_and_phase
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(pos, 'c2')
    keep = _balance(phase, rng)
    y, g, t = phase[keep], orbit[keep], tid[keep]
    trajs, orbs = np.unique(t), np.unique(g)
    rng.shuffle(trajs); rng.shuffle(orbs)
    th, oh = np.array_split(trajs, 2), np.array_split(orbs, 2)
    folds = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.isin(t, th[i]) & np.isin(g, oh[j])
            te = np.isin(t, th[1 - i]) & np.isin(g, oh[1 - j])
            folds.append((keep[tr], keep[te]))
    return phase, folds


def realised(post, y):
    """Accuracy of the MAP label against y (n,) with ties (within 1e-9) scored 1/number of ties."""
    mx = post.max(1, keepdims=True)
    top = post >= mx - 1e-9
    return (top[np.arange(len(y)), y] / top.sum(1)).astype(float)


def window_posterior(W, key, onehot, S, speed, m, prior, start, rows_p, rows_t, chunk=1000):
    """P(y | x_{t-m+1..t}) for rows (p, t): prior (stationary) at step t-m+1, or `start` when the window reaches step 0.
    S (n, T) state ids, speed (n, T)."""
    M1T, M0T = W['M1'].T.tocsr(), W['M0'].T.tocsr()
    out = np.zeros((len(rows_p), onehot.shape[1]))
    for lo in range(0, len(rows_p), chunk):
        p, t = rows_p[lo:lo + chunk], rows_t[lo:lo + chunk]
        t0 = np.maximum(t - m + 1, 0)
        b = np.where((t0 == 0)[:, None], start[None], prior[None])
        for j in range(m):
            tj = t0 + j
            act = np.flatnonzero(tj <= t)
            if j > 0:
                sp_ = speed[p[act], tj[act] - 1]
                f = sp_ == 1
                nb = np.empty((len(act), W['N']))
                if f.any():
                    nb[f] = (M1T @ b[act[f]].T).T
                if (~f).any():
                    nb[~f] = (M0T @ b[act[~f]].T).T
            else:
                nb = b[act]
            nb = nb * (key[None] == key[S[p[act], tj[act]]][:, None])
            z = nb.sum(1, keepdims=True)
            if (z <= 0).any():
                raise AssertionError('window observer lost every state')
            b[act] = nb / z
        out[lo:lo + chunk] = b @ onehot
    return out


def store_states(cond, n_states=N_STATES):
    """phase_decoding_block.collect_with_ids' rows without a model: path ids, steps, positions, headings, speed."""
    import torch
    from project5_symmetry.training.dataset import TrajectoryDataset
    ds = TrajectoryDataset(str(C.SYM / cond))
    k = 5
    ids, rows, total = [], [], 0
    paths = []
    for idx in torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)):
        obs, act, pos, hd = ds[int(idx)]
        T = act.shape[0] - k
        take = min(T, n_states - total)
        paths.append((int(idx), obs.numpy(), act.numpy(), pos.numpy().astype(int), hd.numpy().astype(int), take))
        total += take
        if total >= n_states:
            break
    return paths


def world_of(cond):
    from project5_symmetry.analysis import ceiling_exact as ce
    return ce.build_world(ce.make_world_env(cond))


def stage_observers(a):
    from project5_symmetry.analysis import ceiling_exact as ce
    OUT.mkdir(parents=True, exist_ok=True)
    for cond in CONDS:
        f = OUT / f'observers_{cond}.npz'
        if f.exists():
            continue
        W = world_of(cond)
        paths = store_states(cond)
        n, T = len(paths), paths[0][2].shape[0]
        S = np.array([[W['index'][(int(c), int(r), int(h))] for (c, r), h in zip(pos[:T], hd[:T])] for _, _, _, pos, hd, _ in paths])
        speed = np.array([act[:T, 0] for _, _, act, _, _, _ in paths]).astype(int)
        mis = max(float(np.abs(W['obs'][S[i]] / 255.0 - paths[i][1][:T]).max()) for i in range(n))
        if mis > 1e-6:
            raise SystemExit(f'{cond}: stored views differ from the state table by {mis}')
        lab = ce.half_four_labels(W, 18)['half'][0]
        pos_all = np.concatenate([p[3][:p[5]] for p in paths])
        tid = np.concatenate([np.full(p[5], p[0]) for p in paths])
        rp = np.concatenate([np.full(p[5], i) for i, p in enumerate(paths)])
        rt = np.concatenate([np.arange(p[5]) for p in paths])
        phase, folds = block_folds(pos_all, tid)
        if not np.array_equal(lab[S[rp, rt]], phase):
            raise SystemExit('labels differ')
        te = np.unique(np.concatenate([x for _, x in folds]))
        pi = ce.stationary(W); mu = np.full(W['N'], 1.0 / W['N'])
        oh = np.eye(2)[lab]
        res = dict(te=te, phase=phase, rp=rp, rt=rt, tid=tid, paths=np.array([p[0] for p in paths]))
        for hd in MODES:
            key = W['obs_id'] * 4 + ce.hd_class(sig(hd), W['states'][:, 2])
            # history ceiling: posterior per label needs the mass, recomputed here with the full window
            post = window_posterior(W, key, oh, S, speed, T, pi, mu, rp[te], rt[te]) if a.full_by_window else None
            if post is None:
                post = history_posterior(W, key, oh, S, speed, mu)[rp[te], rt[te]]
            res[f'hist_{hd}'] = post
            for m in MS:
                res[f'w{m}_{hd}'] = window_posterior(W, key, oh, S, speed, m, pi, mu, rp[te], rt[te])
            # input limit: direct table, no filter
            tab = np.zeros((key.max() + 1, 2)); np.add.at(tab, (key, lab), pi)
            post1 = tab[key[S[rp[te], rt[te]]]]; res[f'inp_{hd}'] = post1 / post1.sum(1, keepdims=True)
            t0m = rt[te] > 0          # window 1 equals the table wherever the window does not touch step 0
            chk = float(np.abs(res[f'w1_{hd}'][t0m] - res[f'inp_{hd}'][t0m]).max())
            res[f'check_w1_{hd}'] = chk
            y = phase[te]
            print(cond, hd, 'inp', realised(res[f'inp_{hd}'], y).mean(), res[f'inp_{hd}'].max(1).mean(),
                  [round(float(realised(res[f'w{m}_{hd}'], y).mean()), 4) for m in MS],
                  'hist', realised(post, y).mean(), post.max(1).mean(), 'chk', chk, flush=True)
        np.savez_compressed(f, **res)


def history_posterior(W, key, onehot, S, speed, mu):
    """Exact filter posterior on the label at every step, (n, T, K)."""
    M1T, M0T = W['M1'].T.tocsr(), W['M0'].T.tocsr()
    n, T = S.shape
    out = np.empty((n, T, onehot.shape[1])); b = np.broadcast_to(mu, (n, W['N'])).copy()
    for t in range(T):
        b = b * (key[None] == key[S[:, t]][:, None])
        b /= b.sum(1, keepdims=True)
        out[:, t] = b @ onehot
        if t < T - 1:
            f = speed[:, t] == 1
            nb = np.empty_like(b)
            if f.any():
                nb[f] = (M1T @ b[f].T).T
            if (~f).any():
                nb[~f] = (M0T @ b[~f].T).T
            b = nb
    return out


def fit_folds(H, phase, folds):
    """Accuracy per fold (block_decode's classifier) and per-row correctness of the test rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    accs, corr, rows = [], [], []
    for tr, te in folds:
        sc = StandardScaler().fit(H[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(H[tr]), phase[tr])
        ok = clf.predict(sc.transform(H[te])) == phase[te]
        accs.append(ok.mean()); corr.append(ok); rows.append(te)
    return accs, np.concatenate(corr), np.concatenate(rows)


def init_model(cond, hd, seed):
    import torch
    from project5_symmetry.experiments.run_hd_invariance import build_models_k, init_seed
    return build_models_k([init_seed(cond, hd, seed)], torch.device('cpu'), 5)[0].eval()


def states_of(model, paths, hd):
    import torch
    from project5_symmetry.environments.hd_encodings import apply_hd
    O = torch.from_numpy(np.stack([p[1] for p in paths])); A = torch.from_numpy(np.stack([p[2] for p in paths]))
    T = A.shape[1]
    torch.manual_seed(0)
    with torch.no_grad():
        Hb = model._forward_main_trajectory(O[:, :T], apply_hd(A, hd)).numpy()
    return np.concatenate([Hb[i, :p[5]] for i, p in enumerate(paths)])


def stage_networks(a):
    import torch
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    from project5_symmetry.environments.hd_encodings import apply_hd
    torch.set_num_threads(4)
    f = OUT / f'nets_{a.cond}_{a.hd}.csv'
    if f.exists():
        raise FileExistsError(f)
    paths = store_states(a.cond)
    z = np.load(OUT / f'observers_{a.cond}.npz')
    pos = np.concatenate([p[3][:p[5]] for p in paths]); tid = np.concatenate([np.full(p[5], p[0]) for p in paths])
    phase, folds = block_folds(pos, tid)
    te = z['te']; where = np.full(len(pos), -1); where[te] = np.arange(len(te))
    y = phase[te]
    ref = {m: realised(z[f'{m}_{a.hd}'], y) for m in ['inp', 'hist'] + [f'w{k}' for k in MS]}
    exp_ = {m: z[f'{m}_{a.hd}'].max(1) for m in ref}
    X = np.concatenate([np.concatenate([p[1][:p[5]], apply_hd(torch.from_numpy(p[2]), a.hd).numpy()[:p[5]]], 1) for p in paths])
    rows = []

    def row(seed, kind, H, extra=None):
        accs, ok, te_rows = fit_folds(H, phase, folds)
        ix = where[te_rows]
        r = dict(cond=a.cond, hd=a.hd, seed=seed, kind=kind, phase_acc=float(np.mean(accs)), n_test=len(te_rows), folds=len(accs))
        fold_of = np.concatenate([np.full(len(t), i) for i, (_, t) in enumerate(folds)])
        for m in ref:          # same averaging as block_decode: mean over folds of the fold means
            r[f'obs_{m}'] = float(np.mean([ref[m][ix][fold_of == i].mean() for i in range(len(folds))]))
            r[f'exp_{m}'] = float(np.mean([exp_[m][ix][fold_of == i].mean() for i in range(len(folds))]))
        # accuracy where the input is and is not informative about the twin
        amb = exp_['inp'][ix] < 1 - 1e-6
        r['frac_input_ambiguous'] = float(amb.mean())
        r['acc_on_ambiguous'] = float(ok[amb].mean()) if amb.any() else np.nan
        r['acc_on_resolved'] = float(ok[~amb].mean()) if (~amb).any() else np.nan
        r['inp_on_ambiguous'] = float(ref['inp'][ix][amb].mean()) if amb.any() else np.nan
        r['hist_on_ambiguous'] = float(ref['hist'][ix][amb].mean()) if amb.any() else np.nan
        r |= extra or {}
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('cond', 'hd', 'seed', 'kind', 'phase_acc', 'obs_inp', 'obs_hist', 'acc_on_ambiguous')}, flush=True)
    row(-1, 'input_decoder', X)
    for ck in sorted((CKPT / a.cond / a.hd).glob('seed_*/ckpt_final.pt')):
        seed = int(ck.parent.name.split('_')[1])
        c = torch.load(ck, map_location='cpu', weights_only=False)
        assert c['meta'].get('seed', seed) == seed and c['meta']['hd_mode'] == a.hd and c['meta']['condition'] == a.cond
        mod = model_from_checkpoint(c, torch.device('cpu'))
        m0 = init_model(a.cond, a.hd, seed)
        Wf, W0 = mod.W.detach().numpy().ravel(), m0.W.detach().numpy().ravel()
        wrong = [float(np.corrcoef(Wf, init_model(a.cond, a.hd, s).W.detach().numpy().ravel())[0, 1]) for s in (seed + 1, seed + 2)]
        ex = dict(init_corr=float(np.corrcoef(Wf, W0)[0, 1]), init_corr_wrong_max=max(wrong))
        row(seed, 'trained', states_of(mod, paths, a.hd), ex)
        row(seed, 'step0', states_of(m0, paths, a.hd), ex)
    C.write_csv(f, rows)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='stage', required=True)
    p = sp.add_parser('observers'); p.add_argument('--full-by-window', action='store_true')
    p = sp.add_parser('networks'); p.add_argument('--cond', required=True); p.add_argument('--hd', required=True)
    a = ap.parse_args()
    dict(observers=stage_observers, networks=stage_networks)[a.stage](a)


if __name__ == '__main__':
    main()
