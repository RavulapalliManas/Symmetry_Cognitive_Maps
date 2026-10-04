#!/usr/bin/env python3
"""Is the gap between trained networks and the exact ceiling B (Definition 3) in the code or
in the linear readout? (PREDICTIONS_stage2_worth_gap_20261004.md, G1 and G2.)

Per network (open arenas s1, s2; HD signal full and flip = 'parity'; j1_main final checkpoints):
  1. Hidden states on the SAME trajectories as phase_decoding_block.block_decode
     (randperm(len(dataset), seed 0), first n_states steps), same balancing, same four
     path-held-out folds (trajectory halves x orbit halves).
  2. Three decoders on each fold:
       linear  the block_decode decoder, unchanged (StandardScaler + LogisticRegression C=1)
       mlp     one hidden layer (256 ReLU units), Adam; alpha and the number of epochs are
               chosen by early stopping (patience 10) on a validation split that holds out
               25% of the TRAINING trajectories; then refit on the whole training fold
       knn     standardised Euclidean kNN; k chosen on the same validation split, then refit
  3. The exact filter of ceiling_exact.run_filter on the same trajectories (states read from
     the stored pos and heading; every stored view is checked against the state table), which
     gives B(t) per step for the half-turn label, plus three step tags:
       ambiguous  the current input key (view, HD class) equals the key at the half-turn twin.
                  Under full and flip HD this tag is empty by construction: h and h+2 always
                  fall in different HD classes (pairwise_limit_SI = 1 in ceiling_open_curves).
       cil_amb    the current input alone does not fix the label: the input-only posterior
                  (ceiling_exact '_cil', prior = exact marginal p_t) has max < 1
       B >= 0.99
Reproduction check: the linear fold-mean must match --ref (phase_block_fresh.csv values)
within 0.005, else the run stops.

Peak memory (stated before launch): only the 100 trajectory files used are loaded
(103 x 201 x 147 x 4 B = 12 MB); hidden states 20,000 x 500 x 4 B = 40 MB (float64 copies in
the scaler: 80 MB, a few live); filter beliefs 100 x 1296 x 8 B = 1 MB; MLP 500 x 256 weights.
Expected peak < 1 GB, dominated by the torch/sklearn imports. One network at a time.
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import _balance, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint  # noqa: E402
from project5_symmetry.environments.hd_encodings import apply_hd  # noqa: E402

SIGNAL = {'full': 'full', 'parity': 'flip'}
KS = (1, 3, 5, 9, 15, 25, 41, 65)
ALPHAS = (1e-4, 1e-2)


def load_trajs(data_dir, n_states, k, seed=0):
    """The trajectories collect_with_ids visits, in its order, without loading the rest.
    The model returns hidden states for the first T - k steps only (h[t] follows input t),
    so each trajectory contributes take = min(T - k, n_states - total) steps."""
    files = sorted(glob.glob(str(Path(data_dir) / 'traj_*.npz')))
    g = torch.Generator().manual_seed(seed)
    out, total = [], 0
    for idx in torch.randperm(len(files), generator=g):
        d = np.load(files[int(idx)])
        take = min(d['act_enc'].shape[0] - k, n_states - total)
        out.append((int(idx), d['obs'], d['act_enc'], d['pos'], d['heading'], take))
        total += take
        if total >= n_states:
            break
    return out


@torch.no_grad()
def hidden_states(model, trajs, hd_mode, n_states):
    hs, total = [], 0
    for _, obs, act, _, _, take in trajs:
        _, h, _ = model(torch.from_numpy(obs).unsqueeze(0),
                        apply_hd(torch.from_numpy(act), hd_mode).unsqueeze(0))
        h = h.squeeze(0).cpu().numpy()
        if h.ndim == 3:
            h = h[0]
        assert take == min(h.shape[0], n_states - total)
        hs.append(h[:take]); total += take
    return np.concatenate(hs)


def step_table(world, trajs, n_states, signal):
    """Per collected step: pos, traj id, B (half), ambiguous tag. Filter on these trajectories."""
    T = trajs[0][2].shape[0]
    obs_f = world['obs'].astype(np.float32) / 255.0
    S = np.empty((len(trajs), T), np.int64)
    speed = np.empty((len(trajs), T), np.int8)
    for n, (_, obs, act, pos, hd, _) in enumerate(trajs):
        S[n] = [world['index'][(int(p[0]), int(p[1]), int(h))] for p, h in zip(pos[:T], hd[:T])]
        if not np.array_equal(obs[:T], obs_f[S[n]]):
            raise AssertionError('stored view differs from the state table')
        if not np.array_equal(act[:, 1:].argmax(1), hd[:T]):
            raise AssertionError('heading block misaligned')
        speed[n] = act[:, 0].astype(np.int8)
    lab = ce.half_four_labels(world, 18)
    out, _ = ce.run_filter(world, S, speed, signal, {'half': (lab['half'][0], 2, lab['half'][1])})
    key = world['obs_id'] * 4 + ce.hd_class(signal, world['states'][:, 2])
    tw = np.array([world['index'][(19 - c, 19 - r, (h + 2) % 4)] for c, r, h in world['states']])
    amb_state = key == key[tw]
    take = [tr[5] for tr in trajs]
    flat = np.concatenate([S[n, :m] for n, m in enumerate(take)])
    Bf = np.concatenate([out['half'][n, :m] for n, m in enumerate(take)])
    assert len(flat) == n_states
    pos = world['states'][flat, :2]
    tid = np.repeat([tr[0] for tr in trajs], take)
    cil = np.concatenate([out['half_cil'][n, :m] for n, m in enumerate(take)])
    return dict(pos=pos, tid=tid, B=Bf, cil_amb=cil < 1 - 1e-9,
                amb=amb_state[flat], y_state=lab['half'][0][flat])


def fit_mlp(Xa, ya, Xv, yv, Xtr, ytr, max_epochs=300, patience=10):
    best = (-1.0, None, None)
    for alpha in ALPHAS:
        clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=alpha, batch_size=200,
                            learning_rate_init=1e-3, random_state=0)
        top, top_ep, wait = -1.0, 0, 0
        for ep in range(1, max_epochs + 1):
            clf.partial_fit(Xa, ya, classes=np.array([0, 1]))
            acc = clf.score(Xv, yv)
            if acc > top:
                top, top_ep, wait = acc, ep, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if top > best[0]:
            best = (top, alpha, top_ep)
    _, alpha, n_ep = best
    clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=alpha, batch_size=200,
                        learning_rate_init=1e-3, random_state=0)
    for _ in range(n_ep):
        clf.partial_fit(Xtr, ytr, classes=np.array([0, 1]))
    return clf, alpha, n_ep


def fit_knn(Xa, ya, Xv, yv, Xtr, ytr):
    scores = [KNeighborsClassifier(k).fit(Xa, ya).score(Xv, yv) for k in KS]
    k = KS[int(np.argmax(scores))]
    return KNeighborsClassifier(k).fit(Xtr, ytr), k


def decode_all(H, st, seed=0):
    """block_decode's splits; returns per-fold accuracies and per-test-step records."""
    rng = np.random.default_rng(seed)
    orbit, phase = orbit_and_phase(st['pos'], 'c2')
    assert np.array_equal(phase, st['y_state']), 'decoder label != filter label'
    keep = _balance(phase, rng)
    H, y, g, t = H[keep], phase[keep], orbit[keep], st['tid'][keep]
    B, amb, ca_ = st['B'][keep], st['amb'][keep], st['cil_amb'][keep]
    trajs, orbs = np.unique(t), np.unique(g)
    rng.shuffle(trajs); rng.shuffle(orbs)
    th, oh = np.array_split(trajs, 2), np.array_split(orbs, 2)
    folds, recs = [], []
    vrng = np.random.default_rng(1)
    for i in (0, 1):
        for j in (0, 1):
            tr = np.isin(t, th[i]) & np.isin(g, oh[j])
            te = np.isin(t, th[1 - i]) & np.isin(g, oh[1 - j])
            if tr.sum() < 50 or te.sum() < 50 or len(np.unique(y[tr])) < 2:
                continue
            sc = StandardScaler().fit(H[tr])
            Xtr, Xte = sc.transform(H[tr]), sc.transform(H[te])
            lin = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, y[tr])
            # validation split inside the training fold: hold out 25% of its trajectories
            ttr = np.unique(t[tr]); vt = vrng.choice(ttr, len(ttr) // 4, replace=False)
            v = np.isin(t[tr], vt)
            sci = StandardScaler().fit(H[tr][~v])
            Xa, Xv = sci.transform(H[tr][~v]), sci.transform(H[tr][v])
            mlp, alpha, n_ep = fit_mlp(Xa, y[tr][~v], Xv, y[tr][v], Xtr, y[tr])
            knn, k = fit_knn(Xa, y[tr][~v], Xv, y[tr][v], Xtr, y[tr])
            c = {n: m.predict(Xte) == y[te] for n, m in (('linear', lin), ('mlp', mlp), ('knn', knn))}
            folds.append(dict(fold=2 * i + j, n_train=int(tr.sum()), n_test=int(te.sum()),
                              mlp_alpha=alpha, mlp_epochs=n_ep, knn_k=k, B_test=float(B[te].mean()),
                              **{f'acc_{n}': float(v_.mean()) for n, v_ in c.items()}))
            recs.append(dict(B=B[te], amb=amb[te], cil_amb=ca_[te], **c))
    R = {k_: np.concatenate([r[k_] for r in recs]) for k_ in recs[0]}
    return folds, R


def summarise(out):
    """gap_summary.csv: per arena x signal x tag, mean / min / max over networks (n counted)."""
    import pandas as pd
    net = pd.read_csv(out / 'gap_networks.csv')
    tags = pd.read_csv(out / 'gap_tags.csv')
    for d in ('mlp', 'knn'):
        net[f'{d}_minus_linear'] = net[f'acc_{d}'] - net['acc_linear']
    net['B_minus_linear'] = net['B_test'] - net['acc_linear']
    net = net.assign(tag='fold-mean')
    cols = ['acc_linear', 'acc_mlp', 'acc_knn', 'B_test', 'mlp_minus_linear', 'knn_minus_linear',
            'B_minus_linear', 'ref_linear', 'frac_amb_test', 'frac_cil_amb_test']
    tcols = ['n_steps', 'B_mean', 'acc_linear', 'acc_mlp', 'acc_knn',
             'err_share_linear', 'err_share_mlp', 'err_share_knn']
    rows = []
    for frame, cs in ((net, cols), (tags, tcols)):
        for (c, sg, tg), g in frame.groupby(['condition', 'signal', 'tag']):
            for col in cs:
                v = g[col].dropna()
                rows.append(dict(condition=c, signal=sg, tag=tg, metric=col, n_networks=len(v),
                                 mean=v.mean() if len(v) else np.nan,
                                 min=v.min() if len(v) else np.nan, max=v.max() if len(v) else np.nan))
    pd.DataFrame(rows).to_csv(out / 'gap_summary.csv', index=False)
    print('wrote', out / 'gap_summary.csv', len(rows), 'rows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True, help='j1_main root')
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--ref', required=True, help='phase_block csv(s), comma-separated')
    ap.add_argument('--n-states', type=int, default=20_000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='', help='debug: cond/hd/seed')
    ap.add_argument('--summary-only', action='store_true')
    a = ap.parse_args()
    if a.summary_only:
        return summarise(Path(a.out))
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ref = {}
    for p in a.ref.split(','):
        with open(p) as f:
            for r in csv.DictReader(f):
                ref[(r['condition'], r['hd_mode'], int(r['seed']))] = float(r['phase_block'])
    ckpts = [c for cond in ('s1', 's2') for hd in ('full', 'parity')
             for c in sorted((Path(a.runs) / cond / hd).glob('seed_*/ckpt_final.pt'))]
    worlds, tables, trajs = {}, {}, {}
    net_rows, tag_rows = [], []
    for ck in ckpts:
        payload = torch.load(ck, map_location='cpu', weights_only=False)
        cond, hd, seed = identify(ck, payload.get('meta', {}))
        assert payload['meta']['k'] == 5
        if a.only and a.only != f'{cond}/{hd}/{seed}':
            continue
        t0 = time.time()
        sig = SIGNAL[hd]
        if cond not in worlds:
            worlds[cond] = ce.build_world(ce.make_world_env(cond))
            trajs[cond] = load_trajs(Path(a.data_root) / cond, a.n_states, payload['meta']['k'])
        if (cond, sig) not in tables:
            tables[(cond, sig)] = step_table(worlds[cond], trajs[cond], a.n_states, sig)
        st = tables[(cond, sig)]
        torch.manual_seed(0)
        model = model_from_checkpoint(payload, torch.device('cpu'))
        H = hidden_states(model, trajs[cond], hd, a.n_states)
        folds, R = decode_all(H, st)
        acc = {d: float(np.mean([f[f'acc_{d}'] for f in folds])) for d in ('linear', 'mlp', 'knn')}
        r0 = ref[(cond, hd, seed)]
        row = dict(condition=cond, hd_mode=hd, signal=sig, seed=seed, n_folds=len(folds),
                   ref_linear=r0, **{f'acc_{d}': v for d, v in acc.items()},
                   B_test=float(np.mean([f['B_test'] for f in folds])),
                   frac_amb_test=float(R['amb'].mean()), frac_cil_amb_test=float(R['cil_amb'].mean()),
                   n_test_steps=int(len(R['B'])),
                   mlp_alpha=';'.join(str(f['mlp_alpha']) for f in folds),
                   mlp_epochs=';'.join(str(f['mlp_epochs']) for f in folds),
                   knn_k=';'.join(str(f['knn_k']) for f in folds))
        net_rows.append(row)
        tags = {'all': np.ones_like(R['amb']), 'ambiguous': R['amb'], 'unambiguous': ~R['amb'],
                'B>=0.99': R['B'] >= 0.99, 'B<0.99': R['B'] < 0.99,
                'ambiguous&B>=0.99': R['amb'] & (R['B'] >= 0.99),
                'ambiguous&B<0.99': R['amb'] & (R['B'] < 0.99),
                'unambiguous&B>=0.99': ~R['amb'] & (R['B'] >= 0.99),
                'unambiguous&B<0.99': ~R['amb'] & (R['B'] < 0.99),
                'cil_amb': R['cil_amb'], 'cil_unamb': ~R['cil_amb'],
                'cil_amb&B>=0.99': R['cil_amb'] & (R['B'] >= 0.99),
                'cil_amb&B<0.99': R['cil_amb'] & (R['B'] < 0.99),
                'cil_unamb&B>=0.99': ~R['cil_amb'] & (R['B'] >= 0.99),
                'cil_unamb&B<0.99': ~R['cil_amb'] & (R['B'] < 0.99)}
        for tag, m in tags.items():
            tr_ = dict(condition=cond, hd_mode=hd, signal=sig, seed=seed, tag=tag, n_steps=int(m.sum()),
                       B_mean=float(R['B'][m].mean()) if m.any() else np.nan)
            for d in ('linear', 'mlp', 'knn'):
                tr_[f'acc_{d}'] = float(R[d][m].mean()) if m.any() else np.nan
                # share of all this decoder's test errors that fall on this tag
                tr_[f'err_share_{d}'] = float((~R[d] & m).sum() / max((~R[d]).sum(), 1))
            tag_rows.append(tr_)
        print(f'{cond}/{hd}/{seed}: lin {acc["linear"]:.4f} (ref {r0:.4f}) mlp {acc["mlp"]:.4f} '
              f'knn {acc["knn"]:.4f} B {row["B_test"]:.4f} amb {row["frac_amb_test"]:.3f} '
              f'cil_amb {row["frac_cil_amb_test"]:.3f} '
              f'{time.time() - t0:.0f}s', flush=True)
        for name, rows in (('gap_networks.csv', net_rows), ('gap_tags.csv', tag_rows)):
            with open(out / name, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
        if abs(acc['linear'] - r0) > 0.005:
            raise SystemExit(f'REPRODUCTION FAILED: linear {acc["linear"]:.4f} vs ref {r0:.4f}')
        del H, model, payload, folds, R
    if not a.only:
        summarise(out)


if __name__ == '__main__':
    main()
