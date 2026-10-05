#!/usr/bin/env python3
"""Kernel spectral theory of the path-held-out decoding pipeline (PREDICTIONS_theory_20261005.md, S1-S3).
Analysis only; no training.

Codes (open arenas s1, s2; HD signal full and flip):
  place_w   pipeline_ceiling.features('place') with the bump width SIGMA = w cells, w in WIDTHS
            (Gaussian bumps over cells in the block of the current heading, plus the current input)
  networks  j1_main final checkpoints, seeds 20-29, hidden states as gap_nonlinear.hidden_states

Splits: exactly gap_nonlinear.decode_all (balance, trajectory halves x orbit halves, seed 0).
Per fold, on StandardScaler(train steps) features:
  acc_logistic   the pipeline decoder (LogisticRegression C = 1), unchanged
  acc_ridge_step ridge regression on the +-1 label, steps, intercept, lambda = LAM; sign accuracy
  acc_krr        theory, exact split: linear kernel on the (cell, heading) mean features of the TRAINING steps,
                 count-weighted kernel ridge (minimises sum_s n_s (f_s - y_s)^2 + LAM ||f||^2, intercept =
                 count-weighted mean label), sign accuracy on the TEST state means, weighted by test step counts.
                 For place codes the features are a function of the state, so acc_krr == acc_ridge_step.
  acc_krr_shuf   the same with the kernel on train+test states, K = V diag(eta) V^T, eta randomly permuted
                 (N_SHUF permutations; mean, sd, and per-permutation values for the min-over-shuffles test)
  acc_canatar    Canatar, Bordelon & Pehlevan 2021, Eq. 4 (spectral_learning.theory), sigma^2 = 0:
                 p(x) = step occupancy over train+test states, eta = eigenvalues of sqrt(p) K sqrt(p),
                 a_rho^2 = (v_rho . sqrt(p) y)^2, P = number of distinct training states,
                 lambda = LAM / (training steps per distinct training state). E_g -> accuracy by a Gaussian
                 error model: acc = Phi(1 / sqrt(E_g)). Shuffle: eta permuted, a^2 fixed.
  alignment      same operator: cumulative label power over the top-k modes (k in K_GRID), k50 / k90 (modes for
                 50% / 90% of the label power), null power (modes with eta < 1e-10 eta_max), and the kernel-target
                 alignment (Cristianini et al. 2002) A = sum eta a^2 / (sqrt(sum eta^2) sum a^2).
Fixed before any run: LAM = 1 (the logistic decoder's C = 1 scale), N_SHUF = 20, WIDTHS, K_GRID.

Negative control: the one-hot state code (test states orthogonal to training states) must give acc_krr = 0.5.
Reproduction checks (stop on failure): place width 1.5 logistic equals pipeline_ceiling acc_linear within 1e-4;
network logistic equals gap_networks acc_linear within 0.005.

Peak memory (stated before launch): place features 20,000 x 1,448 x 8 B = 232 MB float64, two standardised fold
copies (~120 MB each), state kernels <= 1,296 x 1,296 x 8 B = 13 MB; network states 20,000 x 500 x 8 B = 80 MB.
Expected peak < 1.5 GB. One code or one network at a time, one process. Launch with OMP/OPENBLAS/MKL_NUM_THREADS
set: numpy's BLAS ignores --threads (the first run used 14 cores).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project5_symmetry.analysis import pipeline_ceiling as pc  # noqa: E402
from project5_symmetry.analysis.gap_nonlinear import SIGNAL, hidden_states, load_trajs, step_table  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import _balance, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.spectral_learning import theory  # noqa: E402

WIDTHS = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
LAM = 1.0
N_SHUF = 20
K_GRID = (1, 2, 5, 10, 20, 50, 100, 200)


def splits(st, seed=0):
    """decode_all's balancing and folds, unchanged. Returns keep indices and (tr, te) masks over kept steps."""
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(st['pos'], 'c2')
    assert np.array_equal(phase, st['y_state'])
    keep = _balance(phase, rng)
    y, g, t = phase[keep], orbit[keep], st['tid'][keep]
    trajs, orbs = np.unique(t), np.unique(g)
    rng.shuffle(trajs); rng.shuffle(orbs)
    th, oh = np.array_split(trajs, 2), np.array_split(orbs, 2)
    out = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.isin(t, th[i]) & np.isin(g, oh[j])
            te = np.isin(t, th[1 - i]) & np.isin(g, oh[1 - j])
            if tr.sum() < 50 or te.sum() < 50 or len(np.unique(y[tr])) < 2:
                continue
            out.append((2 * i + j, tr, te))
    return keep, y, out


def state_means(X, s):
    u, inv, n = np.unique(s, return_inverse=True, return_counts=True)
    M = np.zeros((len(u), X.shape[1]))
    np.add.at(M, inv, X)
    return u, M / n[:, None], n


def krr_acc(K_tt, K_et, y_t, n_t, y_e, n_e):
    b = np.average(y_t, weights=n_t)
    alpha = np.linalg.solve(K_tt + LAM * np.diag(1.0 / n_t), y_t - b)
    f = K_et @ alpha + b
    return float(np.average(np.sign(f) == y_e, weights=n_e))


def canatar_acc(eta, a2, P, lam):
    E = theory(np.clip(eta, 0, None), a2, P, lam)
    return float(norm.cdf(1.0 / np.sqrt(max(E, 1e-300)))), E


def fold_eval(X, ys, sflat, tr, te, rng):
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    r = {}
    r['acc_logistic'] = float(LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ys[tr] > 0).score(Xte, ys[te] > 0))
    b = ys[tr].mean()
    w = np.linalg.solve(Xtr.T @ Xtr + LAM * np.eye(X.shape[1]), Xtr.T @ (ys[tr] - b))
    r['acc_ridge_step'] = float(np.mean(np.sign(Xte @ w + b) == ys[te]))
    ut, Mt, nt = state_means(Xtr, sflat[tr])
    ue, Me, ne = state_means(Xte, sflat[te])
    assert not np.intersect1d(ut, ue).size, 'train and test states overlap'
    yt = np.array([ys[tr][sflat[tr] == s][0] for s in ut]); ye = np.array([ys[te][sflat[te] == s][0] for s in ue])
    r['acc_krr'] = krr_acc(Mt @ Mt.T, Me @ Mt.T, yt, nt, ye, ne)
    # joint state set: unweighted kernel for the shuffle of the exact split
    MU = np.concatenate([Mt, Me]); nU = np.concatenate([nt, ne]); yU = np.concatenate([yt, ye])
    iT, iE = np.arange(len(ut)), np.arange(len(ut), len(MU))
    lamU, VU = np.linalg.eigh(MU @ MU.T)
    # weighted operator for Canatar and the alignment
    p = nU / nU.sum(); sp = np.sqrt(p)
    eta, V = np.linalg.eigh((sp[:, None] * MU) @ (sp[:, None] * MU).T)
    o = np.argsort(eta)[::-1]; eta, V = np.clip(eta[o], 0, None), V[:, o]
    a2 = (V.T @ (sp * yU)) ** 2
    P = len(ut); lam_c = LAM / (nt.sum() / P)
    r['acc_canatar'], r['Eg_canatar'] = canatar_acc(eta, a2, P, lam_c)
    shuf_k, shuf_c = [], []
    for _ in range(N_SHUF):
        Ks = (VU * rng.permutation(lamU)) @ VU.T
        shuf_k.append(krr_acc(Ks[np.ix_(iT, iT)], Ks[np.ix_(iE, iT)], yt, nt, ye, ne))
        shuf_c.append(canatar_acc(rng.permutation(eta), a2, P, lam_c)[0])
    r['shuf_krr'], r['shuf_canatar'] = np.array(shuf_k), np.array(shuf_c)
    cum = np.cumsum(a2) / a2.sum()
    for k in K_GRID:
        r[f'cumalign_{k}'] = float(cum[min(k, len(cum)) - 1])
    r['k50'] = int(np.searchsorted(cum, 0.5) + 1); r['k90'] = int(np.searchsorted(cum, 0.9) + 1)
    r['null_power'] = float(a2[eta < 1e-10 * eta[0]].sum() / a2.sum())
    r['kta'] = float(np.sum(eta * a2) / (np.sqrt(np.sum(eta ** 2)) * a2.sum()))
    r['n_train_states'], r['n_test_states'] = len(ut), len(ue)
    r['n_train_steps'], r['n_test_steps'] = int(tr.sum()), int(te.sum())
    return r


SCAL = ('acc_logistic', 'acc_ridge_step', 'acc_krr', 'acc_canatar', 'Eg_canatar', 'k50', 'k90', 'null_power', 'kta',
        'n_train_states', 'n_test_states', 'n_train_steps', 'n_test_steps') + tuple(f'cumalign_{k}' for k in K_GRID)


def evaluate(X, st, sflat, ident):
    keep, y, folds = splits(st)
    X, ys, sk = X[keep], 2.0 * y - 1.0, sflat[keep]
    rng = np.random.default_rng(12345)
    fr = [fold_eval(X, ys, sk, tr, te, rng) for _, tr, te in folds]
    row = dict(ident, n_folds=len(fr), **{c: float(np.mean([f[c] for f in fr])) for c in SCAL})
    sk_ = np.mean([f['shuf_krr'] for f in fr], 0); sc_ = np.mean([f['shuf_canatar'] for f in fr], 0)
    row.update(acc_krr_shuf_mean=float(sk_.mean()), acc_krr_shuf_sd=float(sk_.std()),
               acc_canatar_shuf_mean=float(sc_.mean()), acc_canatar_shuf_sd=float(sc_.std()),
               shuf_krr=';'.join(f'{v:.4f}' for v in sk_), shuf_canatar=';'.join(f'{v:.4f}' for v in sc_),
               fold_logistic=';'.join(f"{f['acc_logistic']:.4f}" for f in fr),
               fold_krr=';'.join(f"{f['acc_krr']:.4f}" for f in fr))
    return row


def write(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def summarise(out):
    """specpipe_summary.csv: MAE of each predictor against the logistic pipeline, per group, n counted."""
    import pandas as pd
    pl, nt = pd.read_csv(out / 'specpipe_place.csv'), pd.read_csv(out / 'specpipe_networks.csv')
    rows = []
    for name, d in (('place', pl[pl.code != 'onehot']), ('onehot', pl[pl.code == 'onehot']), ('networks', nt)):
        y = d['acc_logistic'].to_numpy()
        S = np.stack([np.array(v.split(';'), float) for v in d['shuf_krr']])          # (units, N_SHUF)
        mae_s = np.abs(S - y[:, None]).mean(0)
        r = dict(group=name, n_units=len(d),
                 mae_krr=np.abs(d['acc_krr'] - y).mean(), mae_ridge_step=np.abs(d['acc_ridge_step'] - y).mean(),
                 mae_canatar=np.abs(d['acc_canatar'] - y).mean(),
                 mae_krr_shuf_meanpred=np.abs(d['acc_krr_shuf_mean'] - y).mean(),
                 mae_krr_shuf_min_over_shuffles=mae_s.min(),
                 mae_canatar_shuf_meanpred=np.abs(d['acc_canatar_shuf_mean'] - y).mean(),
                 bias_krr=(d['acc_krr'] - y).mean(), pearson_krr=np.corrcoef(d['acc_krr'], y)[0, 1] if len(d) > 2 else np.nan)
        for c in ('acc_logistic', 'acc_krr', 'kta', 'cumalign_10', 'cumalign_50', 'k50', 'k90', 'null_power'):
            r[f'mean_{c}'] = d[c].mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / 'specpipe_summary.csv', index=False)
    print(pd.DataFrame(rows).T.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--runs', required=True, help='j1_main root')
    ap.add_argument('--ceiling', required=True, help='pipeline_ceiling results dir')
    ap.add_argument('--gap', required=True, help='gap_networks.csv')
    ap.add_argument('--n-states', type=int, default=20_000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='', help='debug: place|networks')
    ap.add_argument('--summary-only', action='store_true')
    a = ap.parse_args()
    if a.summary_only:
        return summarise(Path(a.out))
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gap = {(r['condition'], r['hd_mode'], int(r['seed'])): float(r['acc_linear']) for r in csv.DictReader(open(a.gap))}
    place_rows, net_rows = [], []
    if a.only == 'networks' and (out / 'specpipe_networks.csv').exists():     # resume: keep finished networks
        net_rows = list(csv.DictReader(open(out / 'specpipe_networks.csv')))
    done = {(r['condition'], r['hd_mode'], int(r['seed'])) for r in net_rows}
    if a.only == 'place' and (out / 'specpipe_place.csv').exists():          # resume: keep finished codes
        place_rows = list(csv.DictReader(open(out / 'specpipe_place.csv')))
    done_place = {(r['condition'], r['hd_mode'], r['code']) for r in place_rows}
    for cond in ('s1', 's2'):
        world = ce.build_world(ce.make_world_env(cond))
        trajs = load_trajs(Path(a.data_root) / cond, a.n_states, 5)
        flat = np.concatenate([[world['index'][(int(p[0]), int(p[1]), int(h))] for p, h in zip(pos[:take], hd[:take])]
                               for _, _, _, pos, hd, take in trajs])
        for hd in ('full', 'parity'):
            sig = SIGNAL[hd]
            st = step_table(world, trajs, a.n_states, sig)
            if a.only in ('', 'place'):
                ref = {r['code']: float(r['acc_linear']) for r in
                       csv.DictReader(open(Path(a.ceiling) / f'pipeline_ceiling_networks_{cond}_{sig}.csv'))}
                for wdt in WIDTHS + ('onehot',):                  # onehot: negative control, theory must give 0.5
                    t0 = time.time()
                    code = 'onehot' if wdt == 'onehot' else 'place'
                    if (cond, hd, 'onehot' if code == 'onehot' else f'place_{wdt:g}') in done_place:
                        continue
                    if code == 'place':
                        pc.SIGMA = wdt
                    X = pc.features(code, world, trajs, st, hd, sig, flat).astype(np.float64)
                    row = evaluate(X, st, flat, dict(condition=cond, hd_mode=hd, signal=sig,
                                                     code='onehot' if code == 'onehot' else f'place_{wdt:g}',
                                                     seed=-1, n_features=X.shape[1]))
                    del X
                    if wdt == 1.5 and abs(row['acc_logistic'] - ref['place']) > 1e-4:
                        raise SystemExit(f"REPRODUCTION FAILED place 1.5: {row['acc_logistic']} vs {ref['place']}")
                    row['ref_logistic'] = ref['place'] if wdt == 1.5 else ref['onehot'] if code == 'onehot' else np.nan
                    place_rows.append(row); write(place_rows, out / 'specpipe_place.csv')
                    print(f"{cond}/{sig}/{row['code']}: logistic {row['acc_logistic']:.4f} krr {row['acc_krr']:.4f} "
                          f"ridge {row['acc_ridge_step']:.4f} canatar {row['acc_canatar']:.4f} "
                          f"shuf {row['acc_krr_shuf_mean']:.4f} kta {row['kta']:.3f} k90 {row['k90']} "
                          f"{time.time() - t0:.0f}s", flush=True)
            if a.only in ('', 'networks'):
                from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint
                for ck in sorted((Path(a.runs) / cond / hd).glob('seed_*/ckpt_final.pt')):
                    t0 = time.time()
                    payload = torch.load(ck, map_location='cpu', weights_only=False)
                    c_, h_, seed = identify(ck, payload.get('meta', {}))
                    if (c_, h_, seed) in done:
                        continue
                    assert (c_, h_) == (cond, hd) and payload['meta']['k'] == 5
                    torch.manual_seed(0)
                    model = model_from_checkpoint(payload, torch.device('cpu'))
                    H = hidden_states(model, trajs, hd, a.n_states).astype(np.float64)
                    row = evaluate(H, st, flat, dict(condition=cond, hd_mode=hd, signal=sig, code='network',
                                                     seed=seed, n_features=H.shape[1]))
                    row['ref_logistic'] = gap[(cond, hd, seed)]
                    net_rows.append(row); write(net_rows, out / 'specpipe_networks.csv')
                    print(f"{cond}/{sig}/{seed}: logistic {row['acc_logistic']:.4f} (gap {row['ref_logistic']:.4f}) "
                          f"krr {row['acc_krr']:.4f} ridge {row['acc_ridge_step']:.4f} canatar {row['acc_canatar']:.4f} "
                          f"shuf {row['acc_krr_shuf_mean']:.4f} kta {row['kta']:.3f} k90 {row['k90']} "
                          f"{time.time() - t0:.0f}s", flush=True)
                    if abs(row['acc_logistic'] - row['ref_logistic']) > 0.005:
                        raise SystemExit('REPRODUCTION FAILED (network logistic vs gap_networks)')
                    del H, model, payload
    if not a.only:
        summarise(out)


if __name__ == '__main__':
    main()
