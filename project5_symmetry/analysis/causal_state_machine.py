#!/usr/bin/env python3
"""Do trained next-k predictors implement the exact k-step causal-state machine of their world?
(PROGRAM.md Definition 2; declared predictions H1-H3 in program/PREDICTIONS_novel_20261005.md.)
Exact enumeration plus analysis of saved networks; no training.

Machine (exact). World states s = (col, row, heading); views, transitions, speed-bit action
sets and the heading signal as in ceiling_exact.py. The per-step observation key is
y = (view, heading class under the signal). The action input is the speed bit.
The network's input at step t is x_t = (o_t, speed_t, hd_t) and its hidden state h_t follows x_t
(gap_nonlinear.load_trajs). So the machine state at t is the PREDICTIVE belief
    pi_t(s') = P(s_{t+1} = s' | x_0..x_t) = (M_{speed_t}' b_t)(s'),  b_t = exact filter posterior.
k-step equivalence (rollout conditioning): pi ~_k pi' iff for every speed sequence
a_1..a_{k-1} the joint distribution of the next k keys (y_{t+1}..y_{t+k}) is equal. The future
heading class is part of the key, so this equality implies equal rollout-conditioned
distributions of the next k views given every future movement-input sequence (speed and
heading), which is what the network's k-step rollout receives.
P(y_1..y_k | pi, a) = pi . v_{y,a}, v linear in pi, so pi ~_k pi' iff (pi - pi') is orthogonal to
    V_k = span{ v_{y,a} },  V_1 = span{ 1[key = y] },  V_k = span{ D_y M_a w : w in V_{k-1} }.
We build an orthonormal basis Q_k of V_k (per key block, SVD rank tol 1e-10) and use the signature
pi Q_k (rounded to 1e-8, hashed with blake2b) as the class id. V_k is nested; V_inf is reached when
dim V_k stops growing, and the V_inf classes are the identifiable states of Definition 2. The
proxy "identical predictive beliefs" (pi rounded to 1e-8) is also reported.
Validation (aborts on failure): brute-force enumeration of the joint key distribution for every
speed sequence (k = 1, 2, 3) on sampled belief pairs must agree with signature equality; the
filter's room / half-turn ceiling must match ceiling_exact.run_filter (max error < 1e-10).

Reachable beliefs: the stored training-data trajectories (randperm of the files, seed 0, as
gap_nonlinear), first --n-pool paths, all 200 steps; counts are reported for all steps and for
t >= 50. Transitions: the machine successor delta(c, x) for x = (y_{t+1}, speed_{t+1}) is the modal
successor class over the pool (deterministic at the belief level; the determinism of each merged
machine is reported).

Networks: the first --n-net pool paths, hidden states t = 0..194 (k = 5 networks).
  ARI: k-means (K = number of distinct labels in the sample; greedy k-means++ seeding, Lloyd, max 50
       iterations or < 0.1% labels changed, seed 0; own numpy implementation) on z-scored states
       over all states; Ward agglomerative on a random subsample of --n-agglo states, same K.
       ARI against the labels of each level (k = 1, 3, 5, inf, identical beliefs).
  Homomorphism: paths split by parity (even -> train, odd -> test). Nearest centroid
       (Euclidean, train z-score). acc = mapped label equals true label on test states.
       Transition consistency = fraction of consecutive test steps (t, t+1) with
       f(h_{t+1}) == delta(f(h_t), x_{t+1}); an undefined delta counts as a failure.
       Ceiling: the same with true labels.
  Controls: untrained network (j3_comp: ckpt_0.pt of seed 20; j1_main: a fresh init of the same
       architecture, torch seed 20, because j1_main saved no step-0 checkpoint); shuffled labels
       (labels permuted across states, seed 1, same pipeline); oracle codes (pi itself, and pi Q_5).

Peak memory (stated before launch): pool beliefs per step 2,000 x 1,296 x 8 B = 21 MB (a few live);
kept beliefs for the network paths 195 x 150 x 1,296 x 4 B = 152 MB;
bases N x N x 8 B = 13 MB per level, 5 levels; per-step class ids 2,000 x 200 x 5 x 8 B = 16 MB;
hash dicts <= 400,000 entries x 5 levels x ~150 B = 300 MB; network states 150 x 195 x 500 x 4 B
= 58 MB (z-scored float32 copy 58 MB; oracle pi 29,250 x 1,296 x 4 B = 152 MB); k-means distance
chunks (sklearn, chunked) < 300 MB; Ward on 6,000 states: 6,000^2 / 2 x 8 B = 144 MB; torch/sklearn
imports ~ 400 MB. Expected peak < 1.5 GB; bound 2 GB. One network at a time. Measured peak RSS is
written to the summary CSV.

usage: causal_state_machine.py --out <dir> [--jobs translation/full,rotation/full,s2/full,s2/axis]
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import ceiling_exact as ce  # noqa: E402

HOME = Path.home() / 'symm'
LEVELS = ('k1', 'k3', 'k5', 'kinf', 'belief')
T_NET = 195                       # hidden states per path for k = 5 (act length 200 - 5)
BURN = 50


# ---------------------------------------------------------------- machine
def key_of(W, signal):
    return W['obs_id'] * 4 + ce.hd_class(signal, W['states'][:, 2])


def bases(W, key, kmax=200, tol=1e-10):
    """Orthonormal bases Q_k of V_k for k = 1.. until dim stops growing. Returns {k: Q}, dims."""
    N = W['N']
    blocks = [np.where(key == y)[0] for y in np.unique(key)]
    M1, M0 = W['M1'].toarray(), W['M0'].toarray()     # (T w)(s) = sum_s' T(s, s') w(s')

    def restrict(C):
        cols = []
        for idx in blocks:
            B = C[idx]
            U, s, _ = np.linalg.svd(B, full_matrices=False)
            r = int((s > tol * max(1.0, s[0] if s.size else 0)).sum())
            if r:
                E = np.zeros((N, r))
                E[idx] = U[:, :r]
                cols.append(E)
        return np.concatenate(cols, 1)

    Q = {1: restrict(np.ones((N, 1)))}
    dims = [Q[1].shape[1]]
    k = 1
    while k < kmax:
        C = np.concatenate([M1 @ Q[k], M0 @ Q[k]], 1)
        Qn = restrict(C)
        k += 1
        Q[k] = Qn
        dims.append(Qn.shape[1])
        if dims[-1] == dims[-2]:
            break
    Q['inf'] = Q[k]
    for j in range(k + 1, 6):            # V_k stable: V_j = V_inf for j > k
        Q[j] = Q[k]
    return Q, dims


def digest(X):
    X = np.round(X, 8) + 0.0
    return [hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in X]


class Labeler:
    def __init__(self):
        self.ids = {lv: {} for lv in LEVELS}

    def label(self, lv, X):
        d = self.ids[lv]
        return np.array([d.setdefault(h, len(d)) for h in digest(X)], np.int64)


def predictive_filter(W, key, S, speed):
    """pi_t = M_{speed_t}' b_t for t = 0..T-1 (yields per step); b_t as ceiling_exact.run_filter."""
    N = W['N']
    n, T = S.shape
    rows = np.arange(n)
    mu = np.full(N, 1.0 / N)
    pi = None
    for t in range(T):
        L = key[None, :] == key[S[:, t]][:, None]
        b = (mu[None, :] if t == 0 else pi) * L
        z = b.sum(1)
        assert np.all(z > 0) and np.all(b[rows, S[:, t]] > 0), f'filter lost the true state at t={t}'
        b /= z[:, None]
        pi = np.empty_like(b)
        f = speed[:, t] == 1
        if f.any():
            pi[f] = (W['M1'].T @ b[f].T).T
        if (~f).any():
            pi[~f] = (W['M0'].T @ b[~f].T).T
        yield t, b, pi


def joint_keys(W, key, pi, k):
    """Brute force: {(speeds, keys): prob} for the next k keys, every speed sequence."""
    out = {}

    def rec(q, j, sp, ks):
        for y in np.unique(key[q > 0]):
            qy = q * (key == y)
            p = qy.sum()
            if j == k:
                out[(sp, ks + (int(y),))] = p
            else:
                for a, M in ((1, W['M1']), (0, W['M0'])):
                    rec(M.T @ qy, j + 1, sp + (a,), ks + (int(y),))
    rec(pi, 1, (), ())
    return out


def same_joint(A, B, tol=1e-6):
    ks = set(A) | set(B)
    return max(abs(A.get(x, 0.0) - B.get(x, 0.0)) for x in ks) < tol


def validate(W, key, Q, P, rng, n_pairs=150):
    """P: sample of predictive beliefs (n, N). Signature equality at k must equal brute-force
    equality of the joint key distribution, k = 1, 2, 3. Pairs: same k-signature but different
    belief, and different k-signature but same (k-1)-signature where possible, plus random."""
    rows = []
    for k in (1, 2, 3):
        sig = digest(P @ Q[k])
        bel = digest(P)
        groups = {}
        for i, s in enumerate(sig):
            groups.setdefault(s, []).append(i)
        same = [(g[0], j) for g in groups.values() if len(g) > 1 for j in g[1:] if bel[j] != bel[g[0]]]
        rng.shuffle(same)
        pairs = same[:n_pairs]
        rnd = rng.integers(len(P), size=(n_pairs, 2))
        pairs += [tuple(x) for x in rnd]
        agree = n_eq = 0
        for i, j in pairs:
            eq_sig = sig[i] == sig[j]
            eq_bf = same_joint(joint_keys(W, key, P[i], k), joint_keys(W, key, P[j], k))
            agree += eq_sig == eq_bf
            n_eq += eq_bf
            if eq_sig != eq_bf:
                raise AssertionError(f'k={k}: signature equality {eq_sig} vs brute force {eq_bf}')
        rows.append(dict(k=k, n_pairs=len(pairs), n_pairs_same_sig_diff_belief=len(same[:n_pairs]),
                         n_bruteforce_equal=n_eq, agreement=agree / len(pairs)))
    return rows


# ---------------------------------------------------------------- data
def load_pool(data_dir, W, n_pool):
    files = sorted(glob.glob(str(Path(data_dir) / 'traj_*.npz')))
    import torch
    order = torch.randperm(len(files), generator=torch.Generator().manual_seed(0)).numpy()[:n_pool]
    obs_f = W['obs'].astype(np.float32) / 255.0
    S = np.empty((n_pool, 200), np.int64)
    speed = np.empty((n_pool, 200), np.int8)
    O, A = [], []
    for n, i in enumerate(order):
        d = np.load(files[int(i)])
        idx = np.array([W['index'][(int(p[0]), int(p[1]), int(h))]
                        for p, h in zip(d['pos'][:200], d['heading'][:200])])
        if not np.array_equal(d['obs'][:200], obs_f[idx]):
            raise AssertionError('stored view differs from the state table')
        if not np.array_equal(d['act_enc'][:, 1:].argmax(1), d['heading'][:200]):
            raise AssertionError('heading block misaligned')
        S[n], speed[n] = idx, d['act_enc'][:, 0].astype(np.int8)
        O.append(d['obs']); A.append(d['act_enc'])
    return order, S, speed, O, A


def build_machine(W, key, S, speed, check_label, rng, n_keep):
    Q, dims = bases(W, key)
    lab = Labeler()
    n, T = S.shape
    L = {lv: np.empty((n, T), np.int64) for lv in LEVELS}
    Pkeep = {}
    sample_P = []
    maxB = np.empty((n, T))
    y, K = check_label
    for t, b, pi in predictive_filter(W, key, S, speed):
        for lv, X in (('k1', pi @ Q[1]), ('k3', pi @ Q[3]), ('k5', pi @ Q[5]),
                      ('kinf', pi @ Q['inf']), ('belief', pi)):
            L[lv][:, t] = lab.label(lv, X)
        mass = np.stack([b[:, y == c].sum(1) for c in range(K)], 1)
        maxB[:, t] = mass.max(1)
        if t < T_NET:
            Pkeep[t] = pi[:n_keep].astype(np.float32)
        if t in (5, 10, 20, 50, 100, 150, 199):
            sample_P.append(pi[rng.choice(n, 40, replace=False)])
    return Q, dims, L, Pkeep, np.concatenate(sample_P), maxB


def successor_table(L, S, key, speed):
    """Modal successor per (class, x = (key_{t+1}, speed_{t+1})); determinism of the machine."""
    c0 = L[:, :-1].ravel()
    x = (key[S[:, 1:]] * 2 + speed[:, 1:]).ravel()
    c1 = L[:, 1:].ravel()
    trip = np.stack([c0, x, c1], 1)
    u, cnt = np.unique(trip, axis=0, return_counts=True)
    order = np.lexsort((-cnt, u[:, 1], u[:, 0]))
    u, cnt = u[order], cnt[order]
    first = np.ones(len(u), bool)
    first[1:] = np.any(u[1:, :2] != u[:-1, :2], 1)
    delta = {(int(a), int(b)): int(c) for a, b, c in u[first]}
    det = float(cnt[first].sum() / cnt.sum())
    return delta, det


# ---------------------------------------------------------------- networks
def hidden(model, O, A, hd_mode):
    import torch
    from project5_symmetry.environments.hd_encodings import apply_hd
    out = []
    with torch.no_grad():
        for i in range(0, len(O), 50):
            o = torch.from_numpy(np.stack(O[i:i + 50]))
            a = apply_hd(torch.from_numpy(np.stack(A[i:i + 50])), hd_mode)
            torch.manual_seed(0)
            _, h, _ = model(o, a)
            out.append(h.numpy())
    H = np.concatenate(out)
    assert H.shape[1] == T_NET
    return H


def untrained_model(meta, seed):
    import torch
    from project5_symmetry.analysis.run_spectrum import pRNN_th, LayerNormRNNCellEager
    torch.manual_seed(seed)
    m = meta
    return pRNN_th(obs_size=m['obs_size'], act_size=5, k=m['k'], hidden_size=m['hidden_size'],
                   cell=LayerNormRNNCellEager, dropp=m.get('dropout_p', 0.0), trunc=m['trunc'],
                   neuralTimescale=2, predOffset=m.get('pred_offset', 0),
                   hidden_init_sigma=m.get('hidden_init_sigma', 0.1)).eval()


def nearest(Xtr_c, X, chunk=4096):
    """Index of the nearest row of Xtr_c for each row of X."""
    c2 = (Xtr_c ** 2).sum(1)
    out = np.empty(len(X), np.int64)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        out[i:i + chunk] = np.argmin(c2[None, :] - 2 * x @ Xtr_c.T, 1)
    return out


def group_sum(lab, X, K):
    """Row sums of X per label (sparse one-hot product; np.add.at is slow here)."""
    G = sp.csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(K, len(lab)))
    return np.asarray(G @ X.astype(np.float64))


def kmeans(X, K, seed=0, max_iter=50, chunk=8192):
    """Lloyd's k-means with greedy k-means++ seeding (2 + ln K trials per centre), float32 GEMM.
    sklearn's KMeans took 29 s per iteration on the shared box; this is the same algorithm.
    Empty clusters keep their previous centre. Stops when < 0.1% of labels change."""
    rng = np.random.default_rng(seed)
    n = len(X)
    x2 = (X ** 2).sum(1)
    idx = [int(rng.integers(n))]
    d = np.maximum(x2 - 2 * X @ X[idx[0]] + x2[idx[0]], 0)
    L = 2 + int(np.log(K))                       # greedy k-means++ (sklearn's default trials)
    for _ in range(1, K):
        tot = d.sum()
        if tot <= 0:
            j = int(rng.integers(n))
        else:
            cand = rng.choice(n, size=L, p=d / tot)
            dc = np.minimum(d[None, :], np.maximum(x2[None, :] - 2 * X[cand] @ X.T + x2[cand][:, None], 0))
            best = int(np.argmin(dc.sum(1)))
            j = int(cand[best])
        idx.append(j)
        d = np.minimum(d, np.maximum(x2 - 2 * X @ X[j] + x2[j], 0))
    C = X[idx].copy()
    lab = np.full(n, -1, np.int64)
    for it in range(max_iter):
        c2 = (C ** 2).sum(1)
        new = np.empty(n, np.int64)
        for i in range(0, n, chunk):
            new[i:i + chunk] = np.argmin(c2[None, :] - 2 * X[i:i + chunk] @ C.T, 1)
        changed = float((new != lab).mean())
        lab = new
        if changed < 1e-3:
            break
        cnt = np.bincount(lab, minlength=K)
        S = group_sum(lab, X, K)
        ok = cnt > 0
        C[ok] = (S[ok] / cnt[ok, None]).astype(np.float32)
    return lab


def analyse_code(tag, H, labs, x_next, deltas, n_agglo, seed=0, shuffle_rng=None):
    """H (n_paths, T_NET, D). labs {lv: (n_paths, T_NET)}. Returns rows."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score as ari
    n, T, D = H.shape
    path = np.repeat(np.arange(n), T)
    tt = np.tile(np.arange(T), n)
    X = H.reshape(n * T, D).astype(np.float32)
    tr = path % 2 == 0
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = (X - mu) / sd
    rows = []
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(n * T, min(n_agglo, n * T), replace=False))
    cache = {}
    for lv in LEVELS:
        y = labs[lv].ravel()
        variants = [('true', y)]
        if shuffle_rng is not None:
            variants.append(('shuffled', shuffle_rng.permutation(y)))
        Kc = len(np.unique(y))
        if Kc not in cache:                       # same K -> same clustering (levels can coincide)
            cache[Kc] = (kmeans(X, Kc, seed),
                         AgglomerativeClustering(Kc, linkage='ward').fit_predict(X[sub])
                         if Kc < len(sub) // 2 else None)
        km, ag = cache[Kc]
        for vname, yy in variants:
            # homomorphism
            Ytr = yy[tr]
            cls = np.unique(Ytr)
            inv = np.searchsorted(cls, Ytr)
            C = group_sum(inv, X[tr], len(cls))
            C /= np.bincount(inv, minlength=len(cls))[:, None]
            te = ~tr
            f = np.full(n * T, -1, np.int64)
            f[te] = cls[nearest(C.astype(np.float32), X[te])]
            F = f.reshape(n, T)
            Y = yy.reshape(n, T)
            te_p = np.arange(n) % 2 == 1
            delta = deltas[lv]
            res = {}
            for nm, M in (('net', F), ('ceiling', Y)):
                ok = und = tot = 0
                okb = totb = 0
                for p in np.where(te_p)[0]:
                    for t in range(T - 1):
                        d = delta.get((int(M[p, t]), int(x_next[p, t])))
                        good = d is not None and d == M[p, t + 1]
                        ok += good; und += d is None; tot += 1
                        if t >= BURN:
                            okb += good; totb += 1
                res[nm] = (ok / tot, und / tot, okb / totb, tot, totb)
            acc = float((f[te] == yy[te]).mean())
            accb = float((f[te & (tt >= BURN)] == yy[te & (tt >= BURN)]).mean())
            rows.append(dict(
                code=tag, level=lv, labels=vname, n_states=int(n * T), n_paths=n,
                n_classes_sample=Kc, n_classes_train=len(cls),
                ari_kmeans_all=float(ari(yy, km)), ari_kmeans_t50=float(ari(yy[tt >= BURN], km[tt >= BURN])),
                ari_ward_sub=float(ari(yy[sub], ag)) if ag is not None else np.nan, n_ward=len(sub),
                nc_acc_test=acc, nc_acc_test_t50=accb,
                trans_consistency=res['net'][0], trans_undefined=res['net'][1],
                trans_consistency_t50=res['net'][2], n_trans_test=res['net'][3], n_trans_test_t50=res['net'][4],
                ceiling_trans_consistency=res['ceiling'][0], ceiling_trans_consistency_t50=res['ceiling'][2],
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        print(tag, lv, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
    return rows


def twin_member_rows(tag, H, labs_lv, member, seed=0):
    """H3 network side (open arena): nearest-centroid map trained on unfolded labels
    (class x twin member); fraction of test states whose mapped member is correct."""
    n, T, D = H.shape
    X = H.reshape(n * T, D).astype(np.float32)
    path = np.repeat(np.arange(n), T)
    tt = np.tile(np.arange(T), n)
    tr = path % 2 == 0
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = (X - mu) / sd
    y = labs_lv.ravel() * 2 + member.ravel()
    cls = np.unique(y[tr])
    inv = np.searchsorted(cls, y[tr])
    C = group_sum(inv, X[tr], len(cls))
    C /= np.bincount(inv, minlength=len(cls))[:, None]
    f = cls[nearest(C.astype(np.float32), X[~tr])]
    yt, tt_ = y[~tr], tt[~tr]
    m = tt_ >= BURN
    return dict(code=tag, n_test=int((~tr).sum()), member_acc=float(((f % 2) == (yt % 2)).mean()),
                member_acc_t50=float(((f[m] % 2) == (yt[m] % 2)).mean()),
                class_acc=float(((f // 2) == (yt // 2)).mean()))


# ---------------------------------------------------------------- jobs
def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


def run_job(world, signal, a, out, acc):
    import torch
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    torch.set_num_threads(a.threads)
    t0 = time.time()
    env = ce.make_world_env(world)
    W = ce.build_world(env)
    key = key_of(W, signal)
    if world in ('translation', 'rotation'):
        data = HOME / 'data/compartment' / world
        runs = HOME / 'runs_l40s/j3_comp/compartment' / world
        ckpts = [runs / f'seed_{s}' / 'ckpt_final.pt' for s in range(20, 28)]
        hd_mode = 'full'
        check = (ce.room_label(W), 3)
    else:
        data = HOME / 'data/symmetry' / world
        hd_mode = {'full': 'full', 'axis': 'axis'}[signal]
        runs = HOME / 'runs_l40s/j1_main' / world / hd_mode
        ckpts = [runs / f'seed_{s}' / 'ckpt_final.pt' for s in range(20, 30)]
        lab = ce.half_four_labels(W, 18)
        check = (lab['half'][0], 2)
    order, S, speed, O, A = load_pool(data, W, a.n_pool)
    rng = np.random.default_rng(0)
    Q, dims, L, Pkeep, Psamp, maxB = build_machine(W, key, S, speed, check, rng, a.n_net)
    # filter check against ceiling_exact.run_filter on 200 paths
    y, K = check
    ref, _ = ce.run_filter(W, S[:200], speed[:200], signal, {'c': (y, K, None)})
    err = float(np.abs(ref['c'] - maxB[:200]).max())
    assert err < 1e-10, err
    vrows = validate(W, key, Q, Psamp, rng)
    for r in vrows:
        r.update(world=world, signal=signal)
    acc['validation'] += vrows
    # machine sizes
    for sub, m in (('all_t', np.ones(S.shape[1], bool)), ('t>=50', np.arange(S.shape[1]) >= BURN)):
        r = dict(world=world, signal=signal, steps=sub, n_paths=a.n_pool, n_steps=int(m.sum() * a.n_pool),
                 N_world_states=W['N'], n_keys=int(len(np.unique(key))),
                 dims_Vk=';'.join(map(str, dims)), k_inf=len(dims), filter_check_maxerr=err)
        for lv in LEVELS:
            r[f'M_{lv}'] = int(len(np.unique(L[lv][:, m])))
        acc['sizes'].append(r)
    # machine determinism
    deltas = {}
    det = dict(world=world, signal=signal)
    for lv in LEVELS:
        deltas[lv], det[f'determinism_{lv}'] = successor_table(L[lv], S, key, speed)
    acc['determinism'].append(det)
    print(world, signal, acc['sizes'][-2:], det, f'{time.time() - t0:.0f}s', flush=True)
    if a.machine_only:
        for name in ('sizes', 'validation', 'determinism'):
            write(out / f'automaton_{name}.csv', acc[name])
        return
    # network part
    nn_ = a.n_net
    labs = {lv: L[lv][:nn_, :T_NET] for lv in LEVELS}
    x_next = (key[S[:nn_, 1:T_NET]] * 2 + speed[:nn_, 1:T_NET])
    x_next = np.concatenate([x_next, np.full((nn_, 1), -1)], 1)
    On, An = O[:nn_], A[:nn_]
    member = None
    if world == 's2':
        member = ce.half_four_labels(W, 18)['half'][0][S[:nn_, :T_NET]]
    base = dict(world=world, signal=signal)
    codes = []
    for ck in ckpts:
        codes.append((f'seed_{ck.parent.name[5:]}', 'trained', ck))
    codes.append(('untrained_seed_20', 'untrained', ckpts[0]))
    codes.append(('oracle_belief', 'oracle', None))
    codes.append(('oracle_sig_k5', 'oracle', None))
    for tag, kind, ck in codes:
        if kind == 'oracle':
            P = np.stack([Pkeep[t][:nn_] for t in range(T_NET)], 1)
            H = P if tag == 'oracle_belief' else (P.astype(np.float64) @ Q[5]).astype(np.float32)
            del P
        else:
            payload = torch.load(ck, map_location='cpu', weights_only=False)
            assert payload['meta']['k'] == 5
            if kind == 'trained':
                model = model_from_checkpoint(payload, torch.device('cpu'))
            elif world in ('translation', 'rotation'):
                model = model_from_checkpoint(torch.load(ck.parent / 'ckpt_0.pt', map_location='cpu',
                                                         weights_only=False), torch.device('cpu'))
            else:
                model = untrained_model(payload['meta'], 20)
            H = hidden(model, On, An, hd_mode)
            del model, payload
        rows = analyse_code(tag, H, labs, x_next, deltas, a.n_agglo,
                            shuffle_rng=np.random.default_rng(1))
        for r in rows:
            acc['networks'].append(base | dict(kind=kind) | r)
        if member is not None:
            for lv in ('k5', 'kinf'):
                acc['twin'].append(base | dict(kind=kind, level=lv) | twin_member_rows(tag, H, labs[lv], member))
        del H
        for name in ('networks', 'twin'):
            if acc[name]:
                write(out / f'automaton_{name}.csv', acc[name])
    for name in ('sizes', 'validation', 'determinism'):
        write(out / f'automaton_{name}.csv', acc[name])
    del Pkeep, L, O, A


def clustering_validation(out):
    """Ground truth for the clustering step: 470 labels, 29,250 states, 500 dims.
    separated: one-hot x 3 + N(0, 0.05) (answer: ARI near 1); noise: N(0, 1) (answer: ARI near 0)."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score as ari
    rng = np.random.default_rng(0)
    y = rng.integers(0, 470, 29250)
    Xs = rng.normal(size=(29250, 500)).astype(np.float32) * 0.05
    Xs[:, :470] += np.eye(470, dtype=np.float32)[y] * 3
    Xn = rng.normal(size=(29250, 500)).astype(np.float32)
    sub = np.sort(rng.choice(29250, 6000, replace=False))
    rows = []
    for name, X in (('separated', Xs), ('noise', Xn)):
        rows.append(dict(case=name, K=470, n=29250, ari_kmeans=float(ari(y, kmeans(X, 470))),
                         ari_ward_sub=float(ari(y[sub], AgglomerativeClustering(470, linkage='ward')
                                                .fit_predict(X[sub])))))
        print(rows[-1], flush=True)
    write(out / 'automaton_clustering_validation.csv', rows)


def summarise(out):
    """Per world, signal, code kind, level and label variant: mean, min, max over codes; n codes."""
    import pandas as pd
    d = pd.read_csv(out / 'automaton_networks.csv')
    cols = ['ari_kmeans_all', 'ari_kmeans_t50', 'ari_ward_sub', 'nc_acc_test', 'nc_acc_test_t50',
            'trans_consistency', 'trans_consistency_t50', 'trans_undefined', 'ceiling_trans_consistency',
            'ceiling_trans_consistency_t50', 'n_classes_sample']
    d['kind'] = np.where(d['code'].str.startswith('oracle'), d['code'], d['kind'])
    g = d.groupby(['world', 'signal', 'kind', 'level', 'labels'], sort=False)
    rows = []
    for k, x in g:
        r = dict(zip(['world', 'signal', 'kind', 'level', 'labels'], k), n_codes=len(x),
                 n_states_per_code=int(x['n_states'].iloc[0]))
        for c in cols:
            r[c + '_mean'] = float(x[c].mean())
            r[c + '_min'] = float(x[c].min())
            r[c + '_max'] = float(x[c].max())
        if k[2] == 'trained' and k[4] == 'true':
            r['n_ari_kmeans_all_ge_0.8'] = int((x['ari_kmeans_all'] >= 0.8).sum())
            r['n_trans_ge_0.9'] = int((x['trans_consistency'] >= 0.9).sum())
        rows.append(r)
    write(out / 'automaton_summary.csv', rows)
    tw = out / 'automaton_twin.csv'
    if tw.exists():
        t = pd.read_csv(tw)
        t['kind'] = np.where(t['code'].str.startswith('oracle'), t['code'], t['kind'])
        rows = []
        for k, x in t.groupby(['world', 'signal', 'kind', 'level'], sort=False):
            rows.append(dict(zip(['world', 'signal', 'kind', 'level'], k), n_codes=len(x),
                             n_test=int(x['n_test'].iloc[0]),
                             member_acc_mean=float(x['member_acc'].mean()), member_acc_min=float(x['member_acc'].min()),
                             member_acc_max=float(x['member_acc'].max()),
                             member_acc_t50_mean=float(x['member_acc_t50'].mean()),
                             class_acc_mean=float(x['class_acc'].mean())))
        write(out / 'automaton_twin_summary.csv', rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', default='translation/full,rotation/full,s2/full,s2/axis')
    ap.add_argument('--n-pool', type=int, default=2000)
    ap.add_argument('--n-net', type=int, default=150)
    ap.add_argument('--n-agglo', type=int, default=6000)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--machine-only', action='store_true')
    ap.add_argument('--summary-only', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.summary_only:
        return summarise(out)
    acc = {k: [] for k in ('sizes', 'validation', 'determinism', 'networks', 'twin')}
    if not a.machine_only:
        clustering_validation(out)
    for job in a.jobs.split(','):
        w, s = job.split('/')
        run_job(w, s, a, out, acc)
    if not a.machine_only:
        summarise(out)


if __name__ == '__main__':
    main()
