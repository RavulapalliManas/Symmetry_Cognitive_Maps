#!/usr/bin/env python3
"""Sheet geometry of a retained distinction (EXPERIMENT_LEDGER.md section 39, Analysis B). CPU, no training, exploratory.

Cells. A state is (group g, class c, lag bin b): g is the alias group of the world's latent (`base`: the same pose up to the
class), c its true class, b the bin of the oracle's lag (steps since the last observation that tells the classes apart,
interp.BINS). Two populations: 'certain' (bound >= 0.99, lag >= 0, as interp.py and latch.py; primary) and 'all' (every step
of a multi-class group with lag >= 1). Visits are split into 4 path-disjoint sets q = path % 4 (fold f = q % 2, half = q // 2).
lt.inputs reuses its observation noise at the same row of every chunk, so path % 4 also keeps reused noise in one set (the
labels and the network pass both use chunk 100).

Distances between two classes a, b of one group (frozen in the registration; H = 500 units)
  displacement   D_f = m_a,f - m_b,f, the difference of the class means of fold f.
  cv energy      cross-fold inner product: (|sum_f D_f|^2 - sum_f |D_f|^2) / (F (F - 1)). Unbiased for |E D|^2, with expectation
                 0 when the sheets coincide. Distances of class means are biased upwards at few visits; this one is not.
  spread^2       mean over cells of the trace of the within-cell covariance.
  separation     cv energy / spread^2 per (pair, group), averaged over pairs and groups. 0 = one sheet.
  noise floor    the same estimator on the same class split by paths, A against B (q halves), and the raw (biased) distance at
                 equal n: between classes |m_a,A - m_b,B|^2 against within a class |m_a,A - m_a,B|^2.
  whitened       the displacement in a basis whitened by the pooled within-cell covariance (PCA, ridge 0.1 of the mean eigenvalue).
  kNN two-sample within each group and bin, for each state the share of its k nearest states (other paths, same group) with the
                 same class, minus the share expected from the class counts, over 1 - that share (nonlinear; 0 when the classes
                 are exchangeable).
  tangent part   energy inside the local tangent space of the pose manifold: r3_manifold.tangent on the per-group class-mean states of
                 the same class (k = 20 nearest, PCA, EV 0.9), averaged over the two classes; normal = total - tangent.
  shared part    the part of the displacement constant over poses: s_f = mean over groups of D_f (per class pair);
                 pose-specific p = D - s. total = shared + specific exactly.
  code           the class-mean latent code (interp.py): residual energy of within-group class means x max(split-half cosine, 0).
Intrinsic dimension. TwoNN (r3_manifold.twonn, Facco, d'Errico, Rodriguez & Laio 2017, Sci Rep 7:12140) and the participation
ratio (interp.participation_ratio) on one sheet (one class, one lag bin) and on the union of two sheets.
Transport. The displacement of the two classes at the anchor's group, estimated on path sets that do not hold the anchor's
path, pushed through the network's own Jacobians along the anchor's real trajectory (jacobian_retention.jvp_rows), L = 10 steps:
contraction rate, pooled over anchors: cross-product estimator -(1/2L) log(sum <Phi d_a, Phi d_b> / sum <d_a, d_b>) of two disjoint
path halves (unbiased at few visits), beside the naive rate, the within-class noise displacement, a random tangent
direction, and a random direction normal to the tangent space supported on the active units.

Peak memory (stated before the run), one network per process, 4 GB cap: sums 4 sets x 324 groups x 4 classes x 9 bins x 500 x
4 B = 93 MB per population (2 populations, 190 MB); raw sample at most 324 x 4 x 9 x 4 sets x CAP 3 x 500 x 4 B = 92 MB (2 populations);
transport store 600 anchors x 10 steps x (500 + inputs) x 4 B = 16 MB; hidden states of one chunk of 100 paths 100 x 200 x 500 x 4 B = 40 MB;
TwoNN on 2,000 points x 500 (float64) 8 MB, distance blocks 1000 x 2000 x 8 B; torch 350 MB; finish() copies the raw sample once.
Measured peak 2.24 GB (Y3 wall, 6,000 paths); the first estimate, 1.3 GB, was low.

Stages (python -m project7_retention.analysis.manifold.sheets):
  network    --tag W --checkpoint CK [--arm-e] --out DIR  -> DIR/net/<tag>_<arm>_s<seed>_c<step>.json + .npz
  s2swap / s2decode   S2 worlds (see functions)
  freeze / score / figure
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()     # read at import: the code that runs, not the file at job end
F, NQ = 2, 4                      # folds (fold = q % 2) and path sets (q = path % 4)
NMIN_FOLD, NMIN_SET = 2, 2        # minimum visits per class and fold (cv energy) / per set (noise floor, equal-n)
KNN_K, KNN_MIN = 5, 8
KNN_SEED = 0x51EE7
CAP_RAW = 3
L_T = 10
N_ANCHORS = 600
TAU_TANGENT = 20


# ================================================================ pure estimators (planted checks: tests/project7_retention/test_sheets.py)
def cv_inner(D):
    """D (F, ..., H) -> unbiased |E D|^2 over the last axis: (|sum|^2 - sum |D_f|^2) / (F (F - 1))."""
    F_ = D.shape[0]
    s = D.sum(0)
    return ((s * s).sum(-1) - (D * D).sum(-1).sum(0)) / (F_ * (F_ - 1))


def fold_displacements(S, N, a, b, f_sets, nmin):
    """Displacements m_a - m_b per set in f_sets (list of lists of q) for groups where every set pool has >= nmin visits of
    both classes. S (Q, G, K, H) float64 sums, N (Q, G, K). Returns (D (F, m, H), groups (m,))."""
    Fq = len(f_sets)
    na = np.stack([N[q][:, :, a].sum(0) for q in f_sets])              # (F, G)
    nb = np.stack([N[q][:, :, b].sum(0) for q in f_sets])
    ok = np.flatnonzero((na >= nmin).all(0) & (nb >= nmin).all(0))
    if not len(ok):
        return np.zeros((Fq, 0, S.shape[-1])), ok
    D = []
    for k, q in enumerate(f_sets):
        sa, sb = S[q][:, ok, a].sum(0), S[q][:, ok, b].sum(0)
        D.append(sa / na[k, ok][:, None] - sb / nb[k, ok][:, None])
    return np.stack(D), ok


def energies(D, Ta=None, Tb=None):
    """Cross-fold energies of displacements D (F, m, H), grouped by tangent bases Ta, Tb (lists of (H, d) per row, optional):
    dict total, shared, specific, tangent, spec_tangent, spec_normal (means over rows), n_rows; energies are unbiased."""
    m = D.shape[1]
    if m == 0:
        return dict(n_rows=0)
    tot = cv_inner(D)
    s = D.mean(1, keepdims=True)
    sh = float(cv_inner(s)[0])
    p = D - s
    spec = cv_inner(p)                                  # per row
    # s and D are estimated from the same rows: shared + specific = total exactly
    out = dict(n_rows=m, total=float(tot.mean()), shared=sh, specific=float(spec.mean()), shared_frac=np.nan,
               shared_energy_frac=float(sh / tot.mean()) if tot.mean() > 0 else np.nan)
    if Ta is not None and len(Ta):
        tan = np.zeros(m)
        tsp = np.zeros(m)
        for i in range(m):
            for T in (Ta[i], Tb[i]):
                P = T.T
                tan[i] += 0.5 * cv_inner(D[:, i:i + 1] @ T)[0]
                tsp[i] += 0.5 * cv_inner(p[:, i:i + 1] @ T)[0]
        out |= dict(tangent=float(tan.mean()), spec_tangent=float(tsp.mean()), spec_normal=float((spec - tsp).mean()),
                    normal=float((tot - tan).mean()))
    return out


def tangent_bases(Hm, pts, k=TAU_TANGENT, frac=0.9):
    """r3_manifold.tangent at each of the points pts (m, H) among the mean states Hm (n, H)."""
    from project5_symmetry.analysis.r3_manifold import tangent
    k = min(k, len(Hm) - 1)
    return [tangent(Hm, p, k, frac) for p in pts]


def whitener(X, g, c, ridge=0.1, dim=100):
    """(H, d) whitening map from the pooled within-cell residuals of X with (group, class) cells: top `dim` PCs, ridge."""
    key = g.astype(np.int64) * 16 + c
    order = np.argsort(key, kind='stable')
    X, key = X[order], key[order]
    u, start = np.unique(key, return_index=True)
    R = []
    ends = np.r_[start[1:], len(X)]
    for s0, s1 in zip(start, ends):
        if s1 - s0 >= 2:
            R.append(X[s0:s1] - X[s0:s1].mean(0))
    R = np.concatenate(R)
    C = (R.T @ R) / len(R)
    w, V = np.linalg.eigh(C)
    w, V = w[::-1][:dim], V[:, ::-1][:, :dim]
    lam = w + ridge * float(w.mean())
    return V / np.sqrt(lam)[None]


def knn_within_group(X, g, c, path, k=KNN_K, kmin=KNN_MIN, seed=KNN_SEED, max_q=4000):
    """Nonlinear two-sample statistic, class-exchangeable null 0. X (n, H), g group, c class, path id. For each query
    (random subset), its k nearest other-path states of the same group; share with the same class minus the expected share
    over counts, normalised by 1 - expected."""
    rng = np.random.default_rng(seed)
    num = den = nq = 0.0
    nused = 0
    for gg in np.unique(g):
        ix = np.flatnonzero(g == gg)
        cls, ncl = np.unique(c[ix], return_counts=True)
        if len(cls) < 2 or ncl.min() < kmin:
            continue
        # balance the classes
        sel = np.concatenate([rng.choice(ix[c[ix] == cc], ncl.min(), replace=False) for cc in cls])
        Xg, cg, pg = X[sel], c[sel], path[sel]
        d = ((Xg[:, None] - Xg[None]) ** 2).sum(-1) if len(sel) <= 400 else None
        if d is None:
            q = rng.choice(len(sel), 400, replace=False)
            d = ((Xg[q][:, None] - Xg[None]) ** 2).sum(-1)
            cq, pq = cg[q], pg[q]
        else:
            q = np.arange(len(sel)); cq, pq = cg, pg
        other = pq[:, None] != pg[None]
        d = np.where(other, d, np.inf)
        navail = other.sum(1)
        ok = navail >= k
        if not ok.any():
            continue
        nn = np.argsort(d[ok], 1)[:, :k]
        same = (cg[nn] == cq[ok][:, None]).mean(1)
        exp = np.stack([(other[ok] & (cg[None] == cq[ok][:, None])).sum(1), navail[ok]], 1)
        exp = exp[:, 0] / exp[:, 1]
        num += float((same - exp).sum()); den += float((1 - exp).sum()); nq += int(ok.sum()); nused += 1
    if den <= 0:
        return dict(knn=np.nan, n_queries=0, n_groups=0)
    return dict(knn=num / den, n_queries=int(nq), n_groups=int(nused))


def twonn_pr(X, n=2000, seed=0):
    from project5_symmetry.analysis.r3_manifold import twonn
    rng = np.random.default_rng(seed)
    if len(X) > n:
        X = X[rng.choice(len(X), n, replace=False)]
    X = X + 1e-5 * rng.standard_normal(X.shape)
    d, nn_, dup = twonn(X)
    Xc = X - X.mean(0)
    ev = np.linalg.eigvalsh(Xc.T @ Xc / len(Xc))
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    return dict(twonn=float(d), pr=pr, n=int(len(X)))


def contraction(step, X, H, u, L):
    """-(1/L) log |J_{L-1} ... J_0 u| / |u| for row directions. X (n, L, in) inputs at steps t0 + 1 .. t0 + L, H (n, L, HD) the
    hidden states h_{t0} .. h_{t0+L-1} before each step, u (n, HD) directions (torch, unit norm)."""
    from project7_retention.analysis.weights import jacobian_retention as jr
    v = u.clone()
    for k in range(L):
        v = jr.jvp_rows(step, X[:, k], H[:, k], v)
    return -(v.norm(dim=1) / u.norm(dim=1)).clamp_min(1e-30).log() / L




# ================================================================ accumulation (one population)
class Acc:
    """Sums and counts per (set q, group, class, bin), squared norms, and a capped raw sample (cap visits per cell and set)."""

    def __init__(self, G, K, B, H, cap=CAP_RAW):
        self.S = np.zeros((NQ, G, K, B, H), np.float32)
        self.N = np.zeros((NQ, G, K, B), np.float32)
        self.SQ = np.zeros((G, K, B), np.float64)
        self.G, self.K, self.B, self.H, self.cap = G, K, B, H, cap
        self.raw = {k: [] for k in ('h', 'g', 'c', 'b', 'p', 'q')}
        self.raw_n = np.zeros((NQ, G, K, B), np.int32)

    def add(self, h, g, c, b, path):
        q = path % NQ
        np.add.at(self.S, (q, g, c, b), h.astype(np.float32))
        np.add.at(self.N, (q, g, c, b), 1)
        np.add.at(self.SQ, (g, c, b), (h.astype(np.float64) ** 2).sum(1))
        key = (((q * self.G + g) * self.K + c) * self.B + b).astype(np.int64)
        order = np.argsort(key, kind='stable')
        ks = key[order]
        new = np.r_[True, ks[1:] != ks[:-1]]
        start = np.flatnonzero(new)
        rank = np.arange(len(ks)) - np.repeat(start, np.diff(np.r_[start, len(ks)]))
        rank_o = np.empty(len(ks), np.int64)
        rank_o[order] = rank
        keep = rank_o + self.raw_n[q, g, c, b] < self.cap
        np.add.at(self.raw_n, (q[keep], g[keep], c[keep], b[keep]), 1)
        for nm, v in zip(('h', 'g', 'c', 'b', 'p', 'q'), (h[keep], g[keep], c[keep], b[keep], path[keep], q[keep])):
            self.raw[nm].append(np.asarray(v))

    def finish(self):
        self.raw = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in self.raw.items()}
        return self.raw

    def spread2(self, b, cells=None):
        """Mean over cells (n >= 2) of the unbiased within-cell trace of the covariance in bin b, and the cell count."""
        n = self.N[:, :, :, b].sum(0).astype(float)
        s = self.S[:, :, :, b].astype(float).sum(0)
        ok = n >= 2
        v = np.where(ok, (self.SQ[:, :, b] - (s ** 2).sum(-1) / np.maximum(n, 1)) / np.maximum(n - 1, 1), np.nan)
        v = v[ok]
        return float(v.mean()) if v.size else np.nan, int(ok.sum())


def bin_stats(acc, b, T=None, W=None, min_rows=3):
    """Separation statistics of one lag bin. T: tangent lookup {(g, c): (H, d)}; W: whitener (H, d)."""
    S, N = acc.S[:, :, :, b].astype(np.float64), acc.N[:, :, :, b]
    sp2, ncell = acc.spread2(b)
    f_sets = [[0, 2], [1, 3]]
    agg = {k: [] for k in ('total', 'shared', 'specific', 'tangent', 'spec_tangent', 'spec_normal', 'normal', 'white')}
    null_E, eq_E, raw_null, raw_eq, pairs = [], [], [], [], {}
    n_rows = 0
    for a in range(acc.K):
        for bb in range(a + 1, acc.K):
            D, gs = fold_displacements(S, N, a, bb, f_sets, NMIN_FOLD)
            if D.shape[1] < min_rows:
                continue
            Ta = Tb = None
            if T is not None:
                keep = [i for i, g in enumerate(gs) if (int(g), a) in T and (int(g), bb) in T]
                if len(keep) >= min_rows:
                    D, gs = D[:, keep], gs[keep]
                    Ta, Tb = [T[(int(g), a)] for g in gs], [T[(int(g), bb)] for g in gs]
            e = energies(D, Ta, Tb)
            w = e['n_rows']; n_rows += w
            pairs[f'{a}-{bb}'] = dict(n_rows=w, total=e['total'], shared=e['shared'])
            for k in agg:
                if k == 'white':
                    if W is not None:
                        agg[k].append((float(cv_inner(D @ W).mean() / W.shape[1]), w))
                elif k in e:
                    agg[k].append((e[k], w))
            ok = np.flatnonzero(((N[:, :, a] >= NMIN_SET).all(0)) & ((N[:, :, bb] >= NMIN_SET).all(0)))
            if len(ok):
                def m_(q, cl):
                    return S[q][ok, cl] / N[q][ok, cl][:, None]
                nd = np.stack([m_(0, a) - m_(2, a), m_(1, a) - m_(3, a)])
                nd2 = np.stack([m_(0, bb) - m_(2, bb), m_(1, bb) - m_(3, bb)])
                ed = np.stack([m_(0, a) - m_(2, bb), m_(1, a) - m_(3, bb)])
                null_E += [cv_inner(nd), cv_inner(nd2)]
                eq_E.append(cv_inner(ed))
                raw_null += [(nd ** 2).sum(-1).mean(0), (nd2 ** 2).sum(-1).mean(0)]
                raw_eq.append((ed ** 2).sum(-1).mean(0))
    res = dict(bin=int(b), spread2=sp2, cells=ncell, n_rows=n_rows, n_visits=int(N.sum()), pairs=pairs)

    def wm(v):
        return float(np.average([x[0] for x in v], weights=[x[1] for x in v])) if v else np.nan
    ag = {k: wm(v) for k, v in agg.items()}
    res |= {f'E_{k}': v for k, v in ag.items()}
    if n_rows and np.isfinite(sp2) and sp2 > 0:
        res |= dict(sep=ag['total'] / sp2, sep_shared=ag['shared'] / sp2, sep_specific=ag['specific'] / sp2,
                    sep_spec_normal=ag['spec_normal'] / sp2, sep_white=ag['white'],
                    shared_frac=ag['shared'] / ag['total'] if ag['total'] > 0 else np.nan)
        if np.isfinite(ag['tangent']) and ag['total'] > 0:
            res['tangent_frac'] = ag['tangent'] / ag['total']
    ne = np.concatenate(null_E) if null_E else np.zeros(0)
    ee = np.concatenate(eq_E) if eq_E else np.zeros(0)
    rn = np.concatenate(raw_null) if raw_null else np.zeros(0)
    re_ = np.concatenate(raw_eq) if raw_eq else np.zeros(0)
    if np.isfinite(sp2) and sp2 > 0 and len(ne):
        res |= dict(null_sep=float(ne.mean() / sp2), null_sep_sd=float(ne.std() / sp2 / np.sqrt(len(ne))), null_n=int(len(ne)),
                    eqn_sep=float(ee.mean() / sp2) if len(ee) else np.nan,
                    raw_between_over_within=float(re_.mean() / rn.mean()) if len(rn) and len(re_) else np.nan)
    return res


def code_size(acc, b, min_n=10):
    """Class-mean latent code of bin b (interp.residual_rows; mean squared residual row) and its split-half cosine."""
    from project7_retention.analysis.interp.interp import matched_cosine, residual_rows
    S, N = acc.S[:, :, :, b].astype(np.float64), acc.N[:, :, :, b]
    R, _ = residual_rows(S.sum(0), N.sum(0), min_n)
    if not len(R):
        return dict(code_E=np.nan, code_sh=np.nan, n_rows=0)
    R0, I0 = residual_rows(S[[0, 2]].sum(0), N[[0, 2]].sum(0), min_n // 2)
    R1, I1 = residual_rows(S[[1, 3]].sum(0), N[[1, 3]].sum(0), min_n // 2)
    sh, n = matched_cosine(R0, I0, R1, I1)
    return dict(code_E=float((R ** 2).sum(1).mean()), code_sh=float(sh) if np.isfinite(sh) else np.nan, n_rows=int(len(R)),
                n_matched=int(n))


def pose_means(acc, nmin=10):
    """{class: (group ids, (n, H) mean states)} over all bins and sets, groups with >= nmin visits of the class."""
    S, N = acc.S.sum((0, 3)).astype(np.float64), acc.N.sum((0, 3)).astype(np.float64)
    out = {}
    for c in range(acc.K):
        ok = np.flatnonzero(N[:, c] >= nmin)
        out[c] = (ok, S[ok, c] / N[ok, c][:, None])
    return out


def tangent_lookup(pm):
    """{(g, c): (H, d)} local tangent spaces (r3_manifold.tangent) at every pose mean of each class sheet."""
    T = {}
    for c, (gs, Hm) in pm.items():
        if len(gs) <= 5:
            continue
        for g, B in zip(gs, tangent_bases(Hm, Hm)):
            T[(int(g), c)] = B
    return T


def twonn_by_bin(raw, K, B, n=2000, min_n=200):
    """TwoNN and participation ratio per bin: the largest class (one sheet) and the union of the two largest classes (n each)."""
    out = []
    for b in range(B):
        m = raw['b'] == b
        cls = [(int((raw['c'][m] == c).sum()), c) for c in range(K)]
        cls = [x for x in sorted(cls, reverse=True) if x[0] >= min_n]
        if not cls:
            continue
        r = dict(bin=b)
        X1 = raw['h'][m & (raw['c'] == cls[0][1])].astype(np.float64)
        r['one'] = twonn_pr(X1, n)
        if len(cls) >= 2:
            k = min(cls[0][0], cls[1][0], n // 2)
            rng = np.random.default_rng(1)
            X2 = np.concatenate([raw['h'][m & (raw['c'] == cls[j][1])][rng.permutation(cls[j][0])[:k]] for j in (0, 1)]).astype(np.float64)
            r['union'] = twonn_pr(X2, n)
            r['one_matched'] = twonn_pr(X1[rng.permutation(len(X1))[:2 * k]], n)
        out.append(r)
    return out


# ================================================================ transport
NMIN_HALF = 3                  # anchor rule (counts only): visits per class in each displacement half


def propagate_dirs(step, X, H, U, L):
    """Rows of U (n, HD) pushed through the L Jacobians along each anchor's trajectory (not normalised)."""
    from project7_retention.analysis.weights import jacobian_retention as jr
    v = U.clone()
    for k in range(L):
        v = jr.jvp_rows(step, X[:, k], H[:, k], v)
    return v


def energy_rate(num, den, L):
    """-(1 / 2L) log(sum num / sum den), pooled over anchors; NaN when the pooled ratio is not positive."""
    n, d = float(np.sum(num)), float(np.sum(den))
    return float(-np.log(n / d) / (2 * L)) if d > 0 and n > 0 else np.nan


def transport(step, acc, T, anchors, Xs, Hs, active, seed, L=L_T, n_boot=200):
    """Contraction of the between-sheet displacement along real trajectories.

    The path sets are q = path % 4. An anchor on set q uses the other three: half a = set i and half b = set j (disjoint from
    each other and from the anchor's set), third set k adds to neither (it keeps the two halves at equal size).
    cross rate (primary): -(1 / 2L) log( sum_i <Phi d_a, Phi d_b> / sum_i <d_a, d_b> ), pooled over anchors. Phi is a fixed linear
    map of an independent trajectory, the noises of d_a and d_b are independent, so both sums are unbiased for the true
    displacement. naive rate: the same with d_a = d_b = the estimate (sum |Phi d|^2 / sum |d|^2), biased toward random directions
    at few visits.
    Controls on the same anchors and weights (each direction scaled to |d_a|): random tangent, random normal (active units).
    Anchor rule (frozen): >= NMIN_HALF visits per class in each half, and a tangent space. The noise-floor rule is applied to the
    POOLED sum_i <d_a, d_b> per network (z over an anchor-group bootstrap), not per anchor: selecting anchors on <d_a, d_b> would
    inflate the denominator itself."""
    import torch
    from project5_symmetry.analysis.r3_manifold import rand_sub
    rng = np.random.default_rng([seed, 0x7A11])
    S = acc.S[:, :, :, 1:5].astype(np.float64).sum(3)            # lags 1..8 pooled: (q, g, c, H)
    N = acc.N[:, :, :, 1:5].sum(3)
    da, db, dn, un, ut, rows, grp = [], [], [], [], [], [], []
    n_all = len(anchors['g'])
    drop = dict(no_tangent=0, few_visits=0)
    for i in range(n_all):
        g, c, q = int(anchors['g'][i]), int(anchors['c'][i]), int(anchors['q'][i])
        if (g, c) not in T:
            drop['no_tangent'] += 1; continue
        others = [x for x in range(NQ) if x != q]
        si, sj = rng.permutation(others)[:2]
        cand = [b for b in range(acc.K) if b != c and min(N[si, g, b], N[sj, g, b]) >= NMIN_HALF]
        if min(N[si, g, c], N[sj, g, c]) < NMIN_HALF or not cand:
            drop['few_visits'] += 1; continue
        b = int(rng.choice(cand))
        m = lambda s_, cl: S[s_, g, cl] / N[s_, g, cl]                                              # noqa: E731
        d1, d2 = m(si, c) - m(si, b), m(sj, c) - m(sj, b)
        B = T[(g, c)]
        nrm = np.linalg.norm(d1)
        t = B @ rng.standard_normal(B.shape[1])
        u = rand_sub(active, 1, rng, avoid=B)[:, 0]
        da.append(d1); db.append(d2); dn.append(m(si, c) - m(sj, c))
        ut.append(t / np.linalg.norm(t) * nrm); un.append(u / np.linalg.norm(u) * nrm)
        rows.append(i); grp.append(g)
    out = dict(n_anchors=len(rows), n_candidates=n_all, dropped=drop, kept_frac=len(rows) / max(n_all, 1))
    if len(rows) < 20:
        return out
    idx = np.array(rows); grp = np.array(grp)
    X, H0 = torch.from_numpy(Xs[idx]).float(), torch.from_numpy(Hs[idx]).float()
    prop = lambda M: propagate_dirs(step, X, H0, torch.from_numpy(np.stack(M)).float(), L).double().numpy()        # noqa: E731
    A, Bm, Nm, Tm, Um = np.stack(da), np.stack(db), np.stack(dn), np.stack(ut), np.stack(un)
    PA, PB, PN, PT, PU = prop(da), prop(db), prop(dn), prop(ut), prop(un)
    dot = lambda x, y: (x * y).sum(1)                                                                # noqa: E731
    parts = dict(cross_num=dot(PA, PB), cross_den=dot(A, Bm), naive_num=0.5 * (dot(PA, PA) + dot(PB, PB)),
                 naive_den=0.5 * (dot(A, A) + dot(Bm, Bm)), tangent_num=dot(PT, PT), tangent_den=dot(Tm, Tm),
                 normal_num=dot(PU, PU), normal_den=dot(Um, Um), noise_num=dot(PN, PN), noise_den=dot(Nm, Nm))

    def rates(w):
        r = {f'c_{k}': energy_rate(parts[f'{k}_num'][w], parts[f'{k}_den'][w], L) for k in ('cross', 'naive', 'tangent', 'normal', 'noise')}
        r['margin_normal_minus_cross'] = r['c_normal'] - r['c_cross']
        r['margin_tangent_minus_cross'] = r['c_tangent'] - r['c_cross']
        r['margin_normal_minus_naive'] = r['c_normal'] - r['c_naive']
        return r
    alln = np.arange(len(idx))
    out |= rates(alln)
    ug = np.unique(grp)
    by = {g_: np.flatnonzero(grp == g_) for g_ in ug}
    bs, dens = [], []
    for _ in range(n_boot):
        w = np.concatenate([by[g_] for g_ in rng.choice(ug, len(ug))])
        bs.append(rates(w)); dens.append(parts['cross_den'][w].sum() / len(w))
    for k in ('c_cross', 'margin_normal_minus_cross', 'margin_tangent_minus_cross'):
        v = np.array([x[k] for x in bs]); out[f'{k}_lo'], out[f'{k}_hi'] = [float(q_) for q_ in np.nanpercentile(v, [2.5, 97.5])]
        out[f'{k}_nan_frac'] = float(np.isnan(v).mean())
    den = parts['cross_den']
    out |= dict(den_mean=float(den.mean()), den_z=float(den.mean() / (np.std(dens) + 1e-30)), frac_den_nonpositive=float((den <= 0).mean()),
                energy_naive_mean=float(parts['naive_den'].mean()), reliability=float(den.sum() / parts['naive_den'].sum()), n_groups=int(len(ug)))
    return out


# ================================================================ network stage
BINS = np.array([0, 1, 2, 3, 5, 9, 17, 33, 65])


def lag_bin(lag):
    lag = np.asarray(lag)
    return np.where(lag < 0, -1, np.searchsorted(BINS, lag, side='right') - 1)


def stage_network(a):
    import torch
    torch.set_num_threads(4)
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import arm_latch as al
    al.patch(a.arm_e)
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.analysis.interp import interp as it
    t0 = time.time()
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core, seed, init_sigma = lt.load(a.tag, a.checkpoint)
    if seed != a.seed:
        raise SystemExit(f'checkpoint seed {seed} != --seed {a.seed}')
    step_name = Path(a.checkpoint).stem.split('_', 1)[1]
    fo = Path(a.out) / 'net' / f'{a.tag}_{a.arm}_s{seed}_c{step_name}.json'
    if fo.exists():
        raise FileExistsError(fo)
    fo.parent.mkdir(parents=True, exist_ok=True)
    orc = dict(np.load(Path(a.out) / 'oracle' / f'{a.tag}_n{a.n_labels}.npz'))
    n_paths = min(a.paths, orc['S'].shape[0])
    label, base = orc['label'], orc['base']
    multi = lt.multi_class(label, base)
    gm = np.unique(base[multi])
    gidx = -np.ones(int(base.max()) + 1, int); gidx[gm] = np.arange(len(gm))
    G, K, B, H = len(gm), int(label.max()) + 1, len(BINS), core.rnn.cell.hidden_size
    step, readout = cg.prnn_functions(core)
    rng = np.random.default_rng([seed, 0x5EE7])
    pops = dict(certain=Acc(G, K, B, H), all=Acc(G, K, B, H))
    T_READ = lt.T_READ
    # transport anchors, chosen before the forward pass from the labels alone
    S_, lag_, bd_ = orc['S'][:n_paths], orc['lag'][:n_paths], orc['bound'][:n_paths]
    elig = multi[S_] & (bd_ >= lt.BOUND_MIN) & (lag_ >= 1) & (lag_ <= 8)
    elig[:, T_READ - L_T - 1:] = False
    ep, et = np.nonzero(elig)
    pick = np.sort(rng.choice(len(ep), min(N_ANCHORS, len(ep)), replace=False))
    ap, at = ep[pick], et[pick]
    anc = dict(g=gidx[base[S_[ap, at]]], c=label[S_[ap, at]], q=ap % NQ, lag=lag_[ap, at])
    Xs, Hs = None, np.zeros((len(ap), L_T, H), np.float32)
    act_frac, n_tot = np.zeros(H), 0
    gen = torch.Generator().manual_seed(seed + 7)
    for lo in range(0, n_paths, a.chunk):
        m = min(a.chunk, n_paths - lo)
        st, _, xo, xa = lt.inputs(w, lay, lo, m)
        if not np.array_equal(st[:, :S_.shape[1]], S_[lo:lo + m]):
            raise SystemExit('paths differ from the oracle labels')
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        X = np.concatenate([xo, xa], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0).numpy()
        T = min(T_READ, Hc.shape[1])
        Hv, Sv, lv, bv = Hc[:, :T], S_[lo:lo + m, :T], lag_[lo:lo + m, :T], bd_[lo:lo + m, :T]
        bb = lag_bin(lv)
        for nm, mask in (('certain', multi[Sv] & (bv >= lt.BOUND_MIN) & (lv >= 0)), ('all', multi[Sv] & (lv >= 1))):
            i, t = np.nonzero(mask)
            pops[nm].add(Hv[i, t], gidx[base[Sv[i, t]]], label[Sv[i, t]], bb[i, t], lo + i)
        act_frac += (Hv.reshape(-1, H) > 0).sum(0); n_tot += Hv.shape[0] * Hv.shape[1]
        if Xs is None:
            Xs = np.zeros((len(ap), L_T, X.shape[2]), np.float32)
        sel = np.flatnonzero((ap >= lo) & (ap < lo + m))
        for r in sel:
            p_, tt = ap[r] - lo, at[r]
            Hs[r] = Hc[p_, tt:tt + L_T]; Xs[r] = X[p_, tt + 1:tt + 1 + L_T]
        del Hc, X, Hv
    active = (act_frac / n_tot > 0.01).astype(float)
    doc = dict(tag=a.tag, arm=a.arm, seed=seed, step=step_name, checkpoint=str(a.checkpoint), n_paths=n_paths, G=G, K=K, latent=latent, required=None,
               bins=BINS.tolist(), pops={})
    for nm, acc in pops.items():
        raw = acc.finish()
        pm = pose_means(acc)
        T = tangent_lookup(pm)
        d = dict(n_visits=int(acc.N.sum()), n_tangent=len(T), tangent_dim=float(np.mean([v.shape[1] for v in T.values()])) if T else np.nan)
        if len(raw['h']):
            W = whitener(raw['h'].astype(np.float64), raw['g'].astype(int), raw['c'].astype(int))
        else:
            W = None
        per = []
        for b in range(B):
            r = bin_stats(acc, b, T, W)
            r |= {f'code_{k}': v for k, v in code_size(acc, b).items()}
            m = raw['b'] == b if len(raw['h']) else np.zeros(0, bool)
            if nm == 'certain' and m.sum() > 50:
                r |= knn_within_group(raw['h'][m], raw['g'][m], raw['c'][m], raw['p'][m])
            per.append(r)
        d['per_bin'] = per
        if nm == 'certain':
            d['id'] = twonn_by_bin(raw, K, B)
            d['transport'] = transport(step, acc, T, anc, Xs, Hs, active, seed)
            # null transport: class labels of the direction and anchors as they are, sheets of the same class
        doc['pops'][nm] = d
    doc |= dict(frac_active=float((act_frac / n_tot).mean()), seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                oracle_labels=a.n_labels)
    from project7_retention.analysis.weights import jacobian_retention as jr
    doc['script_sha256'] = SCRIPT_SHA
    with open(fo, 'x') as fh:
        json.dump(jr._jsonable(doc), fh, default=float)
    c = doc['pops']['certain']
    print(a.tag, a.arm, seed, step_name, doc['seconds'], 's', round(doc['peak_rss_mb']), 'MB', json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in c['transport'].items() if isinstance(v, (float, int))}),
          json.dumps([[r['bin'], r['n_rows'], round(r.get('sep', np.nan), 4), round(r.get('null_sep', np.nan), 4), round(r.get('shared_frac', np.nan), 2), round(r.get('tangent_frac', np.nan), 2)] for r in c['per_bin']]), flush=True)


# ================================================================ S2 worlds
def stage_s2count(a):
    """Structure and oracle counts of one S2 world (network-free): alias groups of last_room with two cue classes, and on --paths
    held-out paths of 1,000 steps the multi-class states, the bound-certain ones (>= 0.99) and the groups holding both classes
    with >= 2 and >= 20 of them (the registered fit needs 20). Peak: oracle.run working set, at most 12 arrays of 25 MB + PT; 0.9 GB."""
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for, payoff_lag
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.training import bridge
    out = Path(a.out); f = out / 's2' / f'count_{a.tag}.json'
    if f.exists():
        raise FileExistsError(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tw, w, latent, _ = sr.world_of('S2', a.tag)
    L = w.latents[latent]
    label, base = L.label.astype(np.int64), L.base.astype(np.int64)
    multi = lt.multi_class(label, base)
    pairs = np.unique(np.stack([base, label], 1), axis=0)
    ncl = np.bincount(pairs[:, 0], minlength=base.max() + 1)
    doc = dict(tag=a.tag, N=int(w.N), K=int(label.max() + 1), n_groups=int(base.max() + 1), n_groups_two_classes=int((ncl >= 2).sum()),
               n_groups_any_active=int(multi.sum()), payoff_lag=int(payoff_lag(w)), paths=a.paths)
    n, T = a.paths, 1000
    st, ac = bridge.paths(w, n, T, (bridge.HELDOUT_STREAM,), start=0)
    obs = w.observe(st, ac, bridge.HELDOUT_STREAM, batch=0)
    res = oracle.run(w, WALK, st, obs, latents=[latent], ks=(1,), chunk=chunk_for(w.N))[latent]
    S = st[:, :T].astype(np.int64)
    lag, bound = res['lag_discriminating'][:, :T], res['bound'][:, :T]
    tl = w.latents['timer'].label[S]
    act = multi[S] & (tl > 0)
    doc['n_multi_steps'] = int(multi[S].sum())
    doc['n_active_timer_steps'] = int(act.sum())
    doc['n_cue_steps'] = int((tl == 1).sum())
    for nm, th in (('ge99', 0.99), ('ge95', 0.95), ('ge90', 0.90)):
        m = multi[S] & (bound >= th) & (lag >= 0)
        g, c = base[S[m]], label[S[m]]
        tab = np.zeros((base.max() + 1, label.max() + 1), int)
        np.add.at(tab, (g, c), 1)
        n2 = int(((tab >= 2).sum(1) >= 2).sum()); n20 = int(((tab >= 20).sum(1) >= 2).sum())
        doc[f'states_bound_{nm}'] = int(m.sum()); doc[f'groups_two_classes_ge2_{nm}'] = n2; doc[f'groups_two_classes_ge20_{nm}'] = n20
    doc['bound_mean_active'] = float(bound[act].mean()) if act.any() else np.nan
    doc['bound_by_j'] = {int(j): [float(bound[tl == j + 1].mean()), int((tl == j + 1).sum())] for j in range(0, int(tl.max())) if (tl == j + 1).any()}
    doc |= dict(script_sha256=SCRIPT_SHA, seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with open(f, 'x') as fh:
        json.dump(doc, fh, indent=1, default=float)
    print(json.dumps(doc, default=float), flush=True)



def s2_world(tag):
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.training import bridge
    tw, w, latent, _ = sr.world_of('S2', tag)
    return tw, w, latent, bridge.layout(tw)


def s2_checkpoint(tag, seed, step, roots):
    """Path of ckpt_<step>.pt of the S2 network (seed) whose config names the world's spec hash."""
    import glob
    from project7_retention.analysis import senses_retention as sr
    tw, *_ = s2_world(tag)
    ck = sr.find_checkpoints(roots, tw.spec_hash())
    if seed not in ck:
        raise SystemExit(f'{tag} seed {seed}: no checkpoint under {roots}')
    d = Path(ck[seed]).parent
    f = d / f'ckpt_{step}.pt'
    if not f.exists():
        raise SystemExit(f'{f} missing')
    return f


def s2_load(f, step):
    from project7_retention.analysis.weights import arm_latch as al
    core, cfg = al.load_network(Path(f).parent, step)
    return core, cfg


def s2_chunks(tag, n_paths, start=0, chunk=100, T=1000):
    """Per chunk: S (m, T+1) states, network inputs as senses_retention.collect (batch = chunk index), X = [obs, act] tensors."""
    import torch
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.training import bridge
    tw, w, latent, lay = s2_world(tag)
    for b, lo in enumerate(range(start, start + n_paths, chunk)):
        m = min(chunk, start + n_paths - lo)
        st, ac = bridge.paths(tw, m, T, (bridge.HELDOUT_STREAM,), start=lo)
        enc = bridge.encode(tw, lay, st, ac, bridge.HELDOUT_STREAM, batch=(lo // chunk))
        xo = sr.net_inputs(enc)[:, :T].astype(np.float32)
        xa = enc['act'][:, :T].astype(np.float32)
        yield lo, m, st, ac, xo, xa


def s2_bins(tag):
    """The lag set decoded: j values (timer label - 1) = steps since the cue onset that the world can show."""
    from project7_retention.pomdp.lagged import payoff_lag
    _, w, *_ = s2_world(tag)
    P = int(payoff_lag(w))
    js = sorted({0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, P - 1} & set(range(P)))
    return js, P


def s2_states(tag, seed, step_name, n_paths, roots):
    """Hidden states of one network at every step whose timer shows j in s2_bins (timer label j + 1); true class A / B, path, step,
    group. Peak: one chunk 100 paths x 1000 steps x 500 x 4 B = 200 MB plus the kept rows (about 1.2 cues per path x bins x
    500 x 4 B = 60 MB); 1.2 GB measured at 2,000 paths, L8."""
    import torch
    torch.set_num_threads(4)
    ck = s2_checkpoint(tag, seed, step_name, roots)
    core, cfg = s2_load(ck, step_name)
    tw, w, latent, lay = s2_world(tag)
    tl = w.latents['timer'].label; lab = w.latents[latent].label; base = w.latents[latent].base.astype(np.int64)
    js, P = s2_bins(tag)
    keep = {k: [] for k in ('h', 'c', 'j', 'p', 't', 'g')}
    for lo, m, st, ac, xo, xa in s2_chunks(tag, n_paths):
        with torch.no_grad():
            H = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa))
        H = H[:, :xo.shape[1]]
        S = st[:, :H.shape[1]]
        TL = tl[S]
        for j in js:
            i, t = np.nonzero(TL == j + 1)
            if j == 0 and len(i):                  # touch holds j = 0 while the animal stays: the first step of each run
                first = np.r_[True, (i[1:] != i[:-1]) | (t[1:] != t[:-1] + 1)]
                i, t = i[first], t[first]
            keep['h'].append(H[i, t].numpy().astype(np.float32)); keep['c'].append(lab[S[i, t]]); keep['j'].append(np.full(len(i), j))
            keep['p'].append(lo + i); keep['t'].append(t); keep['g'].append(base[S[i, t]])
        del H
    return {k: np.concatenate(v) for k, v in keep.items()}, P, js, str(ck)


DECODERS = ('lin', 'rbf', 'poly2', 'poly3', 'mlp')


def decode_cv(X, y, grp, seed=0, kinds=DECODERS):
    """Path-grouped 5-fold predictions of class y from X (n, H), several decoder families, all on the full standardised state.
    lin is senses_retention's decoder (StandardScaler + multinomial logistic, C = 1, class-balanced training) on one lag;
    rbf / poly2 / poly3 are SVCs (C = 1, gamma 1/(H var); poly2 and poly3 add coef0 = 1, so they contain the linear kernel);
    mlp has 64 hidden units (alpha 1). A first version put the nonlinear families behind a 50-component PCA; the trained
    S2 code sits in low-variance components and that version read below the linear one (0.50 vs 0.80), so it was
    dropped before any result was reported. Returns {kind: predictions (n,)}, -1 where unfitted."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    warnings.filterwarnings('ignore')
    mk = dict(lin=lambda: LogisticRegression(max_iter=1000, C=1.0), rbf=lambda: SVC(C=1.0, gamma='scale'),
              poly2=lambda: SVC(C=1.0, kernel='poly', degree=2, coef0=1.0, gamma='scale'),
              poly3=lambda: SVC(C=1.0, kernel='poly', degree=3, coef0=1.0, gamma='scale'),
              mlp=lambda: MLPClassifier((64,), alpha=1.0, max_iter=200, random_state=0))
    out = {k: np.full(len(y), -1) for k in kinds}
    rng = np.random.default_rng(seed)
    for tr, te in GroupKFold(5).split(X, y, grp):
        n = np.bincount(y[tr], minlength=2).min()
        if n < 5:
            continue
        a = np.sort(np.concatenate([rng.choice(tr[y[tr] == c], n, replace=False) for c in (0, 1)]))
        sc = StandardScaler().fit(X[a])
        Z, Zt = sc.transform(X[a]), sc.transform(X[te])
        for k in kinds:
            out[k][te] = mk[k]().fit(Z, y[a]).predict(Zt)
    return out


def balanced_acc(pred, y, n_boot=200, seed=0, grp=None):
    ok = pred >= 0
    if ok.sum() < 20:
        return dict(bal=np.nan, n=int(ok.sum()))
    acc = lambda m: np.mean([np.mean(pred[m & (y == c)] == c) for c in (0, 1) if (m & (y == c)).any()])  # noqa: E731
    out = dict(bal=float(acc(ok)), n=int(ok.sum()))
    if grp is not None:
        # cluster bootstrap over paths
        rng = np.random.default_rng(seed)
        u = np.unique(grp[ok])
        rows = {k: np.flatnonzero(ok & (grp == k)) for k in u}
        bs = []
        for _ in range(n_boot):
            ix = np.concatenate([rows[k] for k in rng.choice(u, len(u))])
            mask = np.zeros(len(y), bool); mask[ix] = True
            bs.append(np.mean([np.mean(pred[ix][y[ix] == c] == c) for c in (0, 1)]))
        out['lo'], out['hi'] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return out


def stage_s2run(a):
    """Decoders of the cue class A / B from the states of one network, per j (steps since the cue onset), held-out paths, 2,000
    paths of 1,000 steps. No states are written."""
    fo = Path(a.out) / 's2' / 'decode' / f'{a.tag}_s{a.seed}_c{a.step}.json'
    if fo.exists():
        raise FileExistsError(fo)
    fo.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d, P, js, ck = s2_states(a.tag, a.seed, a.step, a.paths, a.roots)
    doc = dict(tag=a.tag, seed=a.seed, step=a.step, P=P, checkpoint=ck, n_paths=a.paths, decoders=list(DECODERS), per_j=[])
    for j in js:
        m = (d['j'] == j) & (d['c'] <= 1)
        y, X, p = d['c'][m].astype(int), d['h'][m], d['p'][m]
        if len(y) < 100 or min(np.bincount(y, minlength=2)) < 30:
            doc['per_j'].append(dict(j=int(j), n=int(len(y)), skipped=True)); continue
        pr = decode_cv(X, y, p, seed=a.seed)
        doc['per_j'].append(dict(j=int(j), n=int(len(y)), n_paths=int(len(np.unique(p))), **{k: balanced_acc(v, y, grp=p) for k, v in pr.items()}))
    doc |= dict(script_sha256=SCRIPT_SHA, seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with open(fo, 'x') as fh:
        json.dump(doc, fh, indent=1, default=float)
    print(a.tag, a.seed, a.step, doc['seconds'], json.dumps([{**{k: r[k] for k in ('j', 'n')}, **{k: round(r[k]['bal'], 3) for k in DECODERS if k in r}} for r in doc['per_j']]), flush=True)


def stage_s2oracle(a):
    """Posterior of the true class (oracle.run `bound`) at every step of --paths held-out paths of 1,000 steps, one S2 world,
    chunks of 100 with the batch index of the network inputs. float32 (n, 1000): 16 MB at 4,000 paths."""
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    fo = Path(a.out) / 's2' / 'oracle' / f'{a.tag}_n{a.paths}.npz'
    if fo.exists():
        raise FileExistsError(fo)
    fo.parent.mkdir(parents=True, exist_ok=True)
    tw, w, latent, lay = s2_world(a.tag)
    t0, B = time.time(), []
    for lo in range(0, a.paths, 100):
        st, ac = bridge.paths(tw, 100, 1000, (bridge.HELDOUT_STREAM,), start=lo)
        obs = w.observe(st, ac, bridge.HELDOUT_STREAM, batch=lo // 100)
        B.append(oracle.run(w, WALK, st, obs, latents=[latent], ks=(1,), chunk=chunk_for(w.N))[latent]['bound'][:, :1000].astype(np.float32))
    with open(fo, 'xb') as fh:
        np.savez_compressed(fh, bound=np.concatenate(B))
    print(a.tag, 'oracle', round(time.time() - t0), 's', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 'MB', flush=True)


def _ratio_boot(num, den, path, n=300, seed=0):
    """sum num / sum den and its path-cluster bootstrap 95% interval."""
    num, den, path = map(np.asarray, (num, den, path))
    if len(num) < 20 or den.sum() <= 0:
        return dict(F=np.nan, lo=np.nan, hi=np.nan, n=int(len(num)))
    u, inv = np.unique(path, return_inverse=True)
    N_, D_ = np.bincount(inv, num), np.bincount(inv, den)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        ix = rng.integers(len(u), size=len(u))
        if D_[ix].sum() > 0:
            bs.append(N_[ix].sum() / D_[ix].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(F=float(num.sum() / den.sum()), lo=float(lo), hi=float(hi), n=int(len(num)), n_paths=int(len(u)))


def stage_s2swap(a):
    """On-manifold donor swap in an S2 world (design registered before any run: B/s2swap_registration.json). At the step with timer j_s
    the recipient's hidden state is replaced by a real state of the other cue class at the same alias group (same layout state,
    visit_ended, j), from disjoint donor paths; it runs forward through the recipient's own inputs to the prediction step
    (j = P - 1) and is read out one step ahead. Only events whose timer runs without restart are used.
      dq = (2 p_r - 1)(O_other - O_own) on the payoff step, p_r the oracle's posterior of the recipient's true class at the read step
      F_net = sum dpred . dq / sum dq . dq; F_ideal = the ideal observer given the donor's own posterior p_d on the same pairs:
              sum (p_d + p_r - 1)(2 p_r - 1)|dO|^2 / sum (2 p_r - 1)^2 |dO|^2; reported ratio F_net / F_ideal
      control same-class donor (F_same, ideal (p_d - p_r) form); lag-0 swap (j_s = P - 1) tests whether the readout uses the class.
    Also the drift check (parent ruling 4): one-step prediction error by path position (bins of 100 steps) at matched timer label.
    Peak: one chunk 200 MB, donor pools (cap 8 per group and class, under 60 MB), 1.0 GB."""
    import gc
    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import donor_patch as dp
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.pomdp.lagged import payoff_lag
    torch.set_num_threads(4)
    fo = Path(a.out) / 's2' / 'swap' / f'{a.tag}_s{a.seed}_c{a.step}.json'
    reg = Path(a.out) / 's2swap_registration.json'
    if not reg.exists():
        raise SystemExit('register the design first')
    if fo.exists():
        raise FileExistsError(fo)
    fo.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ck = s2_checkpoint(a.tag, a.seed, a.step, a.roots)
    core, _ = s2_load(ck, a.step)
    tw, w, latent, lay = s2_world(a.tag)
    step, readout = cg.prnn_functions(core)
    tl, lab, base = w.latents['timer'].label, w.latents[latent].label.astype(np.int64), w.latents[latent].base.astype(np.int64)
    O, P, D = lt.predicted_O(w, lay), int(payoff_lag(w)), lay.obs_dim
    byg = {}
    for s_ in np.flatnonzero((tl == P + 1) & (lab <= 1)):
        byg.setdefault(int(base[s_]), {})[int(lab[s_])] = s_
    dO = np.array([O[v[1]] - O[v[0]] for v in byg.values() if len(v) == 2])            # class B minus class A
    if np.abs(dO - dO[0]).max() > 1e-9:
        raise SystemExit('the payoff difference depends on the pose')
    dO = dO[0]
    dO2 = float(dO @ dO)
    js = [int(j) for j in a.js.split(',')]
    n_rec, n_don = a.paths, a.donor_paths
    bound = np.load(Path(a.out) / 's2' / 'oracle' / f'{a.tag}_n{n_rec + n_don}.npz')['bound']
    rng = np.random.default_rng([a.seed, 0x5AA5])
    pools = {j: {} for j in js}

    def fwd(xo, xa):
        with torch.no_grad():
            return core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa))[:, :xo.shape[1]]
    for lo, m, st, ac, xo, xa in s2_chunks(a.tag, n_don, start=n_rec):
        H = fwd(xo, xa)
        S = st[:, :H.shape[1]].astype(np.int64)
        for j in js:
            for i_, t_ in zip(*np.nonzero(tl[S] == j + 1)):
                k = (int(base[S[i_, t_]]), int(lab[S[i_, t_]]))
                lst = pools[j].setdefault(k, [])
                if k[1] <= 1 and len(lst) < 8:
                    lst.append((H[i_, t_].clone(), float(bound[lo + i_, t_])))
        del H
    R = {j: {c: {k: [] for k in ('num', 'den', 'ideal', 'path')} for c in ('other', 'same')} for j in js}
    ev = {j: dict(events=0, matched=0) for j in js}
    err = np.zeros((10, P + 2)); errn = np.zeros((10, P + 2))
    for lo, m, st, ac, xo, xa in s2_chunks(a.tag, n_rec):
        H = fwd(xo, xa)
        S = st[:, :H.shape[1]].astype(np.int64)
        TL = tl[S]
        X = torch.from_numpy(np.concatenate([xo, xa], 2))
        # drift check: one-step prediction error by position bin and timer label (first 20 paths of every chunk)
        with torch.no_grad():
            h_ = H[:20, :-1].reshape(-1, H.shape[2])
            ac_ = torch.from_numpy(xa[:20, 1:]).reshape(h_.shape[0], -1)
            pr = readout(step(torch.cat([torch.zeros(len(h_), D), ac_], 1), h_)).numpy()
        e = ((pr - xo[:20, 1:].reshape(-1, D)) ** 2).mean(1)
        pos = np.minimum(np.tile(np.arange(H.shape[1] - 1), 20) // 100, 9)
        tlab = np.minimum(TL[:20, :-1].ravel(), P + 1)
        np.add.at(err, (pos, tlab), e); np.add.at(errn, (pos, tlab), 1)
        for j in js:
            rows = []
            for i_, t_ in zip(*np.nonzero(TL == j + 1)):
                tr = t_ + (P - 1 - j)
                if tr + 1 >= TL.shape[1] or not np.array_equal(TL[i_, t_:tr + 1], np.arange(j + 1, P + 1)):
                    continue
                g, c = int(base[S[i_, t_]]), int(lab[S[i_, t_]])
                ev[j]['events'] += 1
                dk, sk = pools[j].get((g, 1 - c), []), pools[j].get((g, c), [])
                if dk and sk:
                    rows.append((i_, t_, tr, c, dk[int(rng.integers(len(dk)))], sk[int(rng.integers(len(sk)))]))
            if not rows:
                continue
            ev[j]['matched'] += len(rows)
            starts = np.array([(r[0], r[1]) for r in rows])
            seq = torch.stack([torch.from_numpy(xa[r[0], r[2]:r[2] + 2]) for r in rows])
            h_orig = torch.stack([H[r[0], r[2]] for r in rows])
            for cond, col in (('other', 4), ('same', 5)):
                hs = torch.stack([r[col][0] for r in rows])
                if j == P - 1:
                    hpt = hs
                else:
                    got = dp.propagate_states(step, H, X, starts, hs, [[(k, r[2])] for k, r in enumerate(rows)])
                    hpt = torch.stack([got[k][1] for k in range(len(rows))])
                with torch.no_grad():
                    d_ = (cg.rollout(step, readout, hpt, seq, D)[:, 0] - cg.rollout(step, readout, h_orig, seq, D)[:, 0]).double().numpy()
                for k, r in enumerate(rows):
                    pr_, pd_ = float(bound[lo + r[0], r[2]]), r[col][1]
                    u = dO if r[3] == 0 else -dO
                    q = 2 * pr_ - 1
                    R[j][cond]['num'].append(float(d_[k] @ u) * q)
                    R[j][cond]['den'].append(q * q * dO2)
                    # ideal: the donor's belief on the recipient's class moves p_r to (1 - p_d) (other) or p_d (same)
                    R[j][cond]['ideal'].append(((pd_ + pr_ - 1) if cond == 'other' else (pr_ - pd_)) * q * dO2)
                    R[j][cond]['path'].append(lo + int(r[0]))
        del H, X
        gc.collect()
    doc = dict(tag=a.tag, seed=a.seed, step=a.step, P=P, js=js, checkpoint=str(ck), n_rec=n_rec, n_don=n_don, dO_norm=float(np.sqrt(dO2)), per_js={})
    for j in js:
        d = dict(events=ev[j]['events'], matched=ev[j]['matched'], pool_keys=len(pools[j]))
        for c in ('other', 'same'):
            r = R[j][c]
            d[c] = _ratio_boot(r['num'], r['den'], r['path'])
            d[c]['F_ideal'] = float(np.sum(r['ideal']) / np.sum(r['den'])) if r['den'] else np.nan
        d['F_over_ideal'] = d['other']['F'] / d['other']['F_ideal'] if d['other'].get('F_ideal') else np.nan
        doc['per_js'][str(j)] = d
    # drift: error at matched timer label, past the training length (200) over within it
    with np.errstate(invalid='ignore'):
        e = err / errn
    ok = (errn[:2].sum(0) >= 50) & (errn[2:].sum(0) >= 50)
    w_ = errn[2:].sum(0)[ok]
    early, late = err[:2].sum(0)[ok] / errn[:2].sum(0)[ok], err[2:].sum(0)[ok] / errn[2:].sum(0)[ok]
    doc['drift'] = dict(train_path_len=200, labels_compared=int(ok.sum()), ratio_late_over_early_matched=float((late * w_).sum() / (early * w_).sum()),
                        per_label_ratio={int(k): float(a_ / b_) for k, a_, b_ in zip(np.flatnonzero(ok), late, early)},
                        err_by_position=[float(err[q].sum() / errn[q].sum()) for q in range(10)])
    doc |= dict(script_sha256=SCRIPT_SHA, seconds=round(time.time() - t0, 1), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with open(fo, 'x') as fh:
        json.dump(doc, fh, indent=1, default=float)
    print(a.tag, a.seed, a.step, json.dumps({j: {k: (round(v['F'], 3) if isinstance(v, dict) else v) for k, v in d.items()} for j, d in doc['per_js'].items()}, default=float),
          'drift', round(doc['drift']['ratio_late_over_early_matched'], 3), doc['seconds'], flush=True)


def stage_roomsref(a):
    """Positive reference of the swap engine on 1,000-step paths in rooms_translation, a world whose networks hold side (ledger: donor
    test, F first bin 0.899). latch.py's own oracle and network stages (dp.propagate_states and cg.rollout, the engine of s2swap)
    with T1 = 1000, T_READ = 995 and fewer paths, plus latch_planted's perfect filter on the same anchors (the ideal's F).
    --step oracle | network | ideal. Peak: beliefs 3 x 20 x 1000 x 400 x 8 B = 192 MB, rollouts 20 x 995 x 400 x 8 B x 6; 1.5 GB."""
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.analysis.weights import latch_planted as lp
    for m in (lt, lp):
        m.T1, m.T_READ = 1000, 995
        m.FIT, m.DONOR, m.RECIP = (0, 100), (100, 400), (400, 1000)
        m.QUOTA = 400
        dflt = list(m.oracle_predictions_O.__defaults__)
        dflt[-1] = 995
        m.oracle_predictions_O.__defaults__ = tuple(dflt)
    out = Path(a.out) / 's2' / 'roomsref'
    out.mkdir(parents=True, exist_ok=True)
    common = ['--anchors', 'all', '--out', str(out), '--tag', 'rooms_translation', '--chunk', '20']
    if a.step == 'oracle':
        lt.main(['oracle'] + common)
    elif a.step == 'ideal':
        lp.main(['network'] + common + ['--checkpoint', 'planted_Tinf.pt', '--planted-T', 'inf', '--skip-dyn'])
    else:
        lt.main(['network'] + common + ['--checkpoint', a.checkpoint])


# ================================================================ scoring (frozen: B/frozen.json)
WORLD_BSTAR = dict(y3_wall_n1_r1=5, y3_odour_n1_r1=6)
B1_BIN = 5


def _tint(v):
    """Mean and 95% t interval over networks (n counted), NaN-safe."""
    from scipy.stats import t as st
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    n = len(v)
    if n < 2:
        return dict(n=int(n), mean=float(v[0]) if n else np.nan, lo=np.nan, hi=np.nan)
    h = st.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(n=int(n), mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h))


def net_rows(out, names=None):
    rows = []
    for f in sorted((Path(out) / 'net').glob('*.json')):
        d = json.loads(f.read_text())
        rows.append((f, d))
    return rows


def features(d, b):
    c = d['pops']['certain']['per_bin'][b]
    p1 = d['pops']['certain']['per_bin'][1]
    nr = c.get('n_rows', 0)
    num = lambda k: c.get(k) if isinstance(c.get(k), (int, float)) and nr >= 30 else np.nan       # noqa: E731
    sh, E, sp = c.get('code_code_sh'), c.get('code_code_E'), c.get('spread2')
    code = E * max(sh, 0) / sp if sh is not None and E is not None and np.isfinite(sh) and np.isfinite(E) else np.nan
    e1, s1 = p1.get('code_code_E'), p1.get('code_code_sh')
    rel = E * max(sh, 0) / (e1 * s1) if None not in (E, sh, e1, s1) and np.isfinite(E) and s1 is not None and s1 >= 0.3 else np.nan
    return dict(spec_normal=num('sep_spec_normal'), sep=num('sep'), sep_shared=num('sep_shared'), sep_white=num('sep_white'),
                knn=c.get('knn', np.nan) if nr >= 30 else np.nan, code_snr=code, relE=rel, shared_frac=num('shared_frac'), tangent_frac=num('tangent_frac'),
                null_sep=c.get('null_sep', np.nan), n_rows=nr, n_queries=c.get('n_queries'))


def load_rho(lat):
    """{(arm, world, seed): (rho, rho_matched)} from confirm_score.json / matched_score.json (seeds 23-31)."""
    L = Path(lat)
    c = json.loads((L / 'confirm' / 'confirm_score.json').read_text())
    m = {(r['arm'], r['world'], r['seed']): r['rho_matched'] for r in json.loads((L / 'matched' / 'matched_score.json').read_text())['networks']}
    return {(r['arm'], r['world'], r['seed']): (r['rho'], m.get((r['arm'], r['world'], r['seed']), np.nan)) for r in c['networks']}


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok])[0]) if ok.sum() >= 4 else np.nan


def stage_score(a):
    """B1, B2, B3 on the score seeds, by the choices of B/frozen.json."""
    out = Path(a.out)
    fz = out / 'frozen.json'
    fro = json.loads(fz.read_text())
    if fro['code_sha256'] != SCRIPT_SHA and not a.allow_code_change:
        raise SystemExit('sheets.py changed after the freeze')
    fo = out / 'score.json'
    if fo.exists():
        raise FileExistsError(fo)
    rho = load_rho(Path.home() / 'symm/results/project7/weights_20261121/latch')
    seeds = fro['scored_seeds']
    rows = []
    for f, d in net_rows(out):
        b = WORLD_BSTAR.get(d['tag'], 5)
        sd = d['seed']
        if d['tag'].startswith('y3') and sd not in seeds['Y3']:
            continue
        if d['tag'] == 'rooms_translation' and sd not in seeds['rooms']:
            continue
        if d['tag'] == 'compartments_full' and sd not in seeds['A2']:
            continue
        if d['tag'] == 'cue_delay_10' and sd not in seeds['A3']:
            continue
        t = d['pops']['certain']['transport']
        r = dict(tag=d['tag'], arm=d['arm'], seed=sd, step=d['step'], file=str(f), script=d['script_sha256'][:8], **{f'B2_{k}': v for k, v in features(d, b).items()},
                 **{f'B1_{k}': v for k, v in features(d, B1_BIN).items() if k in ('shared_frac', 'sep', 'spec_normal', 'n_rows')},
                 **{k: t.get(k, np.nan) for k in ('c_cross', 'c_naive', 'c_tangent', 'c_normal', 'c_noise', 'margin_normal_minus_cross', 'margin_tangent_minus_cross', 'den_z', 'kept_frac', 'n_anchors', 'reliability')},
                 frac_den_nonpositive=t.get('frac_den_nonpositive', np.nan))
        pair = rho.get((d['arm'], d['tag'], sd))
        r['rho'], r['rho_matched'] = pair if pair and d['step'] == '80000' else (np.nan, np.nan)
        r['id_bins'] = json.dumps([(x['bin'], x['one']['twonn'], x['one']['pr'], (x.get('union') or {}).get('twonn')) for x in d['pops']['certain']['id']], default=float)
        rows.append(r)
    import csv
    with open(out / 'score_rows.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    R = lambda **k: [r for r in rows if all(r[x] == y for x, y in k.items())]              # noqa: E731
    doc = dict(frozen=str(fz), n_rows=len(rows), counts={f"{t}/{a_}/{st}": len([r for r in rows if r['tag'] == t and r['arm'] == a_ and r['step'] == st]) for t in sorted({r['tag'] for r in rows}) for a_ in sorted({r['arm'] for r in rows}) for st in ('0', '80000') if any(r['tag'] == t and r['arm'] == a_ and r['step'] == st for r in rows)})
    # ---------- B1
    b1 = {}
    for tag in ('rooms_translation', 'compartments_full', 'y3_wall_n1_r1', 'y3_odour_n1_r1', 'cue_delay_10'):
        for arm in sorted({r['arm'] for r in rows if r['tag'] == tag}):
            rr = R(tag=tag, arm=arm, step='80000')
            b1[f'{tag}/{arm}'] = dict(shared_frac=_tint([r['B1_shared_frac'] for r in rr]), sep=_tint([r['B1_sep'] for r in rr]), spec_normal=_tint([r['B1_spec_normal'] for r in rr]),
                                      min_rows=min((r['B1_n_rows'] for r in rr), default=0))
    rm, a2 = b1['rooms_translation/orig']['shared_frac'], b1['compartments_full/orig']['shared_frac']
    diff = rm['mean'] - a2['mean']
    held = rm['hi'] < 0.5 and a2['lo'] > 0.5 and diff < -0.25
    test = min(rm['n'], a2['n']) >= 5 and b1['rooms_translation/orig']['min_rows'] >= 30 and b1['compartments_full/orig']['min_rows'] >= 30
    doc['B1'] = dict(per_world=b1, rooms_minus_A2=diff, verdict=('held' if held else 'failed') if test else 'untestable')
    # ---------- B2
    b2 = {}
    for w, b in WORLD_BSTAR.items():
        rr = [r for r in rows if r['tag'] == w and r['step'] == '80000' and r['arm'] in ('orig', 'L', 'E') and np.isfinite(r['rho'])]
        if not rr:
            continue
        y = np.array([r['rho'] for r in rr]); ym = np.array([r['rho_matched'] for r in rr])
        arms, sdd = np.array([r['arm'] for r in rr]), np.array([r['seed'] for r in rr])
        feats = ('spec_normal', 'code_snr', 'relE', 'sep', 'sep_shared', 'sep_white', 'knn')
        val = {f: np.array([r[f'B2_{f}'] for r in rr], float) for f in feats}
        res = dict(n_networks=len(rr), n_seeds=len(set(sdd)), arms={a_: int((arms == a_).sum()) for a_ in set(arms)})
        res['spearman'] = {f: spearman(v, y) for f, v in val.items()}
        res['spearman_rho_matched'] = {f: spearman(v, ym) for f, v in val.items()}
        res['leave_one_arm_out'] = {f: [spearman(v[arms != a_], y[arms != a_]) for a_ in sorted(set(arms))] for f, v in val.items()}
        res['within_arm_mean'] = {f: float(np.nanmean([spearman(v[arms == a_], y[arms == a_]) for a_ in sorted(set(arms))])) for f, v in val.items()}
        res['within_arm'] = {f: {a_: spearman(v[arms == a_], y[arms == a_]) for a_ in sorted(set(arms))} for f, v in val.items()}
        rng = np.random.default_rng(0)
        u = np.array(sorted(set(sdd)))
        ds = []
        for _ in range(1000):
            pick = rng.choice(u, len(u))
            ix = np.concatenate([np.flatnonzero(sdd == s_) for s_ in pick])
            ds.append(spearman(val['spec_normal'][ix], y[ix]) - spearman(val['code_snr'][ix], y[ix]))
        ds = np.array(ds)
        res['diff_spec_minus_code'] = dict(value=res['spearman']['spec_normal'] - res['spearman']['code_snr'], lo=float(np.nanpercentile(ds, 2.5)), hi=float(np.nanpercentile(ds, 97.5)))
        b2[w] = res
    vs = [b2[w]['diff_spec_minus_code']['lo'] > 0 for w in b2]
    doc['B2'] = dict(per_world=b2, verdict='held' if len(vs) == 2 and all(vs) else 'failed' if len(vs) == 2 else 'untestable')
    # ---------- B3
    b3 = {}
    def ok_net(r):
        return np.isfinite(r['den_z']) and r['den_z'] >= 3 and r['n_anchors'] >= 100
    groups = {'rooms': ('rooms_translation', 'orig', '80000'), 'A2': ('compartments_full', 'orig', '80000'), 'A3': ('cue_delay_10', 'orig', '80000'),
              'wall_orig': ('y3_wall_n1_r1', 'orig', '80000'), 'wall_L': ('y3_wall_n1_r1', 'L', '80000'), 'wall_E': ('y3_wall_n1_r1', 'E', '80000'),
              'odour_orig': ('y3_odour_n1_r1', 'orig', '80000'), 'odour_L': ('y3_odour_n1_r1', 'L', '80000'),
              'step0_wall': ('y3_wall_n1_r1', 'orig', '0'), 'step0_odour': ('y3_odour_n1_r1', 'orig', '0'), 'step0_rooms': ('rooms_translation', 'orig', '0'), 'step0_A2': ('compartments_full', 'orig', '0')}
    for g, (t_, a_, st_) in groups.items():
        rr = [r for r in rows if r['tag'] == t_ and r['arm'] == a_ and r['step'] == st_]
        use = [r for r in rr if ok_net(r)]
        b3[g] = dict(n_networks=len(rr), n_used=len(use), kept_anchor_frac=_tint([r['kept_frac'] for r in rr]), den_z=_tint([r['den_z'] for r in rr]),
                     reliability=_tint([r['reliability'] for r in use]), margin=_tint([r['margin_normal_minus_cross'] for r in use]),
                     c_cross=_tint([r['c_cross'] for r in use]), c_normal=_tint([r['c_normal'] for r in use]), c_naive=_tint([r['c_naive'] for r in use]),
                     c_tangent=_tint([r['c_tangent'] for r in use]), margin_tangent=_tint([r['margin_tangent_minus_cross'] for r in use]))
    def paired(g1, g2):
        t1, a1, s1 = groups[g1]; t2, a2_, s2 = groups[g2]
        x = {r['seed']: r['margin_normal_minus_cross'] for r in rows if (r['tag'], r['arm'], r['step']) == (t1, a1, s1) and ok_net(r)}
        z = {r['seed']: r['margin_normal_minus_cross'] for r in rows if (r['tag'], r['arm'], r['step']) == (t2, a2_, s2) and ok_net(r)}
        ks = sorted(set(x) & set(z))
        return dict(n=len(ks), **{k: v for k, v in _tint([x[k] - z[k] for k in ks]).items() if k != 'n'})
    doc['B3'] = dict(groups=b3, paired_margin_L_minus_E=paired('wall_L', 'wall_E'), paired_margin_L_minus_orig=paired('wall_L', 'wall_orig'), paired_margin_odour_L_minus_orig=paired('odour_L', 'odour_orig'))
    # paired contrasts in the raw sheet rate as well
    def paired_c(g1, g2, key='c_cross'):
        t1, a1, s1 = groups[g1]; t2, a2_, s2 = groups[g2]
        x = {r['seed']: r[key] for r in rows if (r['tag'], r['arm'], r['step']) == (t1, a1, s1) and ok_net(r)}
        z = {r['seed']: r[key] for r in rows if (r['tag'], r['arm'], r['step']) == (t2, a2_, s2) and ok_net(r)}
        ks = sorted(set(x) & set(z))
        return dict(n=len(ks), **{k: v for k, v in _tint([x[k] - z[k] for k in ks]).items() if k != 'n'})
    doc['B3']['paired_c_cross_L_minus_E'] = paired_c('wall_L', 'wall_E')
    doc['B3']['paired_c_cross_L_minus_orig'] = paired_c('wall_L', 'wall_orig')
    g = b3
    i_ = all(g[k]['margin']['lo'] > 0 for k in ('rooms', 'A2', 'wall_L'))
    ii = all((not np.isfinite(g[k]['margin']['mean'])) or (g[k]['margin']['lo'] <= 0 <= g[k]['margin']['hi']) for k in ('wall_E', 'step0_wall'))
    iii = doc['B3']['paired_margin_L_minus_E']['lo'] > 0
    doc['B3']['clauses'] = dict(i_holders_positive=bool(i_), ii_nonholders_include_zero=bool(ii), iii_paired_L_minus_E_positive=bool(iii))
    doc['B3']['verdict'] = 'held' if i_ and ii and iii else 'failed'
    with open(fo, 'x') as fh:
        json.dump(doc, fh, indent=1, default=float)
    print(json.dumps({k: doc[k]['verdict'] for k in ('B1', 'B2', 'B3')}))


# ================================================================ figure (illustration: not evidence)
FIG_BINS = (4, 6)                    # lags 5-8 (early) and 17-32 (late): the earliest bins with many matched poses


def stage_figdata(a):
    """Cell means (group, class) of one network at the lag bins of FIG_BINS, with the counts; saved for the figure (a few MB)."""
    import torch
    torch.set_num_threads(4)
    from project7_retention.analysis.weights import arm_latch as al
    al.patch(a.arm_e)
    from project7_retention.analysis.weights import latch as lt
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core, seed, init_sigma = lt.load(a.tag, a.checkpoint)
    orc = dict(np.load(Path(a.out) / 'oracle' / f'{a.tag}_n{a.n_labels}.npz'))
    label, base = orc['label'], orc['base']
    multi = lt.multi_class(label, base)
    gm = np.unique(base[multi])
    gidx = -np.ones(int(base.max()) + 1, int); gidx[gm] = np.arange(len(gm))
    acc = Acc(len(gm), int(label.max()) + 1, len(BINS), core.rnn.cell.hidden_size, cap=8)
    S_, lag_, bd_ = orc['S'], orc['lag'], orc['bound']
    gen = torch.Generator().manual_seed(seed + 7)
    for lo in range(0, S_.shape[0], a.chunk):
        m = min(a.chunk, S_.shape[0] - lo)
        st, _, xo, xa = lt.inputs(w, lay, lo, m)
        h0 = torch.rand(m, acc.H, generator=gen) * init_sigma
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0).numpy()[:, :lt.T_READ]
        Sv, lv, bv = S_[lo:lo + m, :lt.T_READ], lag_[lo:lo + m, :lt.T_READ], bd_[lo:lo + m, :lt.T_READ]
        ok = multi[Sv] & (bv >= lt.BOUND_MIN) & (lv >= 0)
        i, t = np.nonzero(ok)
        acc.add(Hc[i, t], gidx[base[Sv[i, t]]], label[Sv[i, t]], lag_bin(lv[i, t]), lo + i)
    acc.finish()
    # base rows: the group's pose (the pose of one of its states, in the world's pose table)
    rep = np.array([np.flatnonzero(base == g)[0] for g in gm])
    out = Path(a.out) / 'figdata'
    out.mkdir(exist_ok=True)
    S = acc.S[:, :, :, list(FIG_BINS)].astype(np.float64).sum(0); N = acc.N[:, :, :, list(FIG_BINS)].sum(0)
    np.savez_compressed(out / f'{a.tag}_{a.arm}_s{seed}.npz', S=S.astype(np.float32), N=N, pose=np.asarray(w.pose)[rep], bins=np.array(FIG_BINS),
                        bins_left=BINS[list(FIG_BINS)], seed=seed)
    print('figdata', a.tag, a.arm, seed, S.shape)


def stage_figure(a):
    """The figure (illustration): for a holder and a non-holder, the pose sheets of two classes at early and late lag; and the
    separation curves with their noise floor. Cell means of >= 8 visits per class and group; the embedding is fitted on all the
    cell means of one network (both lags, both classes). PCA axes are linear and share one fit per network; Isomap coordinates are a
    nonlinear embedding whose axes have no scale."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from sklearn.decomposition import PCA
    from sklearn.manifold import Isomap
    figdir = Path(a.figdir); figdir.mkdir(parents=True, exist_ok=True)
    nets = [n.split(':') for n in a.nets.split(',')]                           # tag:arm:seed:label
    fig = plt.figure(figsize=(11.5, 14))
    col = {0: '#2b6cb0', 1: '#c05621'}
    ax_i = 0
    for r_, (tag, arm, seed, lbl) in enumerate(nets):
        d = np.load(Path(a.out) / 'figdata' / f'{tag}_{arm}_s{seed}.npz')
        M, idx = [], []
        N, S = d['N'], d['S']                                      # (G, K, bins), (G, K, bins, H)
        pairs = [(x, y) for x in range(S.shape[1]) for y in range(x + 1, S.shape[1])]
        best = max(pairs, key=lambda ab: int(((N[:, ab[0]].min(1) >= 8) & (N[:, ab[1]].min(1) >= 8)).sum()))
        ca, cb = best
        ok = np.flatnonzero((N[:, ca].min(1) >= 8) & (N[:, cb].min(1) >= 8))
        for bi in range(2):
            for c in (ca, cb):
                M.append(S[ok, c, bi] / N[ok, c, bi][:, None])
        Mx = np.concatenate(M)
        n_ok = len(ok)
        pca = PCA(3).fit(Mx)
        Y = pca.transform(Mx)
        iso = Isomap(n_neighbors=min(10, len(Mx) - 1), n_components=3).fit(Mx - Mx.mean(0))
        Z = iso.embedding_
        for emb, name, coords in ((0, 'PCA', Y), (1, 'Isomap', Z)):
            for bi in range(2):
                ax = fig.add_subplot(5, 4, 1 + r_ * 8 + emb * 4 + bi, projection='3d') if False else fig.add_subplot(5, 2, 1 + r_ * 4 + emb * 2 + bi, projection='3d')
                for k, c in enumerate((ca, cb)):
                    Q = coords[(bi * 2 + k) * n_ok:(bi * 2 + k + 1) * n_ok]
                    ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=8, c=col[k], label=f'class {c}' if bi == 0 else None, depthshade=False)
                A_, B_ = coords[(bi * 2) * n_ok:(bi * 2 + 1) * n_ok], coords[(bi * 2 + 1) * n_ok:(bi * 2 + 2) * n_ok]
                for q in range(0, n_ok, max(1, n_ok // 60)):
                    ax.plot(*zip(A_[q], B_[q]), c='0.6', lw=0.5)
                ev = ' (' + '/'.join('%.0f%%' % (100 * v) for v in pca.explained_variance_ratio_) + ')' if emb == 0 else ''
                ax.set_title(f'{lbl}, {("lags 5-8", "lags 17-32")[bi]}, {name}{ev}\n{n_ok} poses, classes {ca} and {cb}', fontsize=7)
                ax.tick_params(labelsize=5); ax.view_init(20, 45)
                ax.set_xlabel('PC1' if emb == 0 else 'dim 1', fontsize=6); ax.set_ylabel('PC2' if emb == 0 else 'dim 2', fontsize=6); ax.set_zlabel('PC3' if emb == 0 else 'dim 3', fontsize=6)
    ax = fig.add_subplot(5, 1, 5)
    rows = {}
    for arm, stp, c_, lab in (('L', '80000', '#2b6cb0', 'arm L (higher cue weight)'), ('orig', '80000', '#555555', 'original'),
                              ('E', '80000', '#c05621', 'arm E (lower cue weight)'), ('orig', '0', '#2f855a', 'untrained (step 0)')):
        vals, nulls = [], []
        for f in sorted((Path(a.out) / 'net').glob(f'y3_wall_n1_r1_{arm}_s*_c{stp}.json')):
            d = json.loads(f.read_text())
            if d['seed'] not in range(23, 32):
                continue
            vals.append([p_.get('sep', np.nan) for p_ in d['pops']['certain']['per_bin']]); nulls.append([p_.get('null_sep', np.nan) for p_ in d['pops']['certain']['per_bin']])
        V, Nn = np.array(vals, float), np.array(nulls, float)
        ax.errorbar(range(9), np.nanmean(V, 0), yerr=np.nanstd(V, 0, ddof=1) / np.sqrt(len(V)), fmt='o-', c=c_, capsize=2, label=f'{lab}, n = {len(V)} networks', ls='--' if stp == '0' else '-')
        ax.fill_between(range(9), np.nanmean(Nn, 0) - 2 * np.nanstd(Nn, 0) / np.sqrt(len(Nn)), np.nanmean(Nn, 0) + 2 * np.nanstd(Nn, 0) / np.sqrt(len(Nn)), color=c_, alpha=0.18)
    ax.axhline(0, c='k', lw=0.6, ls=':')
    ax.set_xticks(range(9)); ax.set_xticklabels(['0', '1', '2', '3-4', '5-8', '9-16', '17-32', '33-64', '65+'])
    ax.set_yscale('symlog', linthresh=0.02)
    ax.set_xlabel('lag (steps since the last class-telling observation)'); ax.set_ylabel('cv separation / spread$^2$')
    ax.set_title('Y3 wall, matched pose, certain states: separation and the within-class noise floor (shaded, 2 s.e.m.; all networks share the same paths; score seeds 23-31)', fontsize=8)
    ax.legend(fontsize=7)
    fig.suptitle('Illustration. Sheets of two classes at matched pose: cell means, one segment per pose joins the two classes. Not evidence.', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ('png', 'pdf'):
        fig.savefig(figdir / f'sheets_holder_nonholder.{ext}', dpi=200)
    print('figure', figdir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('s2count', 's2run', 's2swap', 's2oracle', 'roomsref', 'network', 'score', 'figdata', 'figure'))
    ap.add_argument('--out', default=str(Path.home() / 'symm/results/project7/manifold_20261123/B'))
    ap.add_argument('--roots', nargs='*', default=[])
    ap.add_argument('--tag')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--step', default='80000')
    ap.add_argument('--paths', type=int, default=2000)
    ap.add_argument('--allow-code-change', action='store_true', help='score: run although sheets.py changed after the freeze (stage added, network code unchanged)')
    ap.add_argument('--arm', default='orig')
    ap.add_argument('--arm-e', action='store_true')
    ap.add_argument('--checkpoint')
    ap.add_argument('--n-labels', type=int, default=6000)
    ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--figdir', default='.')
    ap.add_argument('--nets', default='')
    ap.add_argument('--donor-paths', type=int, default=2000)
    ap.add_argument('--js', default='')
    a = ap.parse_args(argv)
    dict(s2count=stage_s2count, s2run=stage_s2run, s2swap=stage_s2swap, s2oracle=stage_s2oracle, roomsref=stage_roomsref, score=stage_score, figdata=stage_figdata, figure=stage_figure, network=stage_network)[a.stage](a)


if __name__ == '__main__':
    main()
