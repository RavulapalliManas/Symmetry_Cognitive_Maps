#!/usr/bin/env python3
"""Predictive information bottleneck on the exact belief states of the two-room translation maze.

Question. The exact ideal observer can know the room after the junction. Which distinctions does
an optimal rate-limited predictive compression of the observer's belief drop first? This script
measures the merge order of four distinction types. It does not compare with networks.

Belief symbols B. World 'translation', heading signal 'full' (the row world = translation,
signal = full of Report/data/ceiling_tworoom_summary.csv): ceiling_exact.build_world and
sample_trajectories (n_traj x T, one seed), and the exact filter b_t(s) = P(s_t = s | x_0..x_t)
of ceiling_exact.run_filter, as yielded per step by causal_state_machine.predictive_filter. Every
run checks the filter against run_filter's room posterior and checks the trajectories against
the summary CSV (in-room step count, fraction of in-room steps with B >= 0.99). b_t is the
posterior at step t before the speed bit of step t is used: the policy is state-independent, so
the future below marginalizes every movement from step t on under the policy (left 0.15,
right 0.15, forward 0.6, stop 0.1). b_t is rounded to DECIMALS places; each distinct (support,
rounded probabilities) is one symbol b; p(b) = visit frequency over all n_traj x T steps. The
filter is the noise-free ceiling: training-time input dropout and hidden-state noise are not
modelled (ceiling_exact docstring).

Future Y. Views as integer ids (ceiling_exact obs_id: the rendered 147-pixel view).
  joint     Y = (o_{t+1}, ..., o_{t+k}), exact: all 4^k action sequences enumerated.
  perstep   the relevance term is sum_j I(T; o_{t+j}), j = 1..k (product of per-step view
            distributions: cross-step dependence is ignored). This equals k I(T; Y') for the
            variable Y' = (J, o_{t+J}), J uniform on 1..k, so the IB on Y' with beta' = k beta is
            solved; beta and I_TY are reported in the sum convention.
  k = 1 is the same under both. Runs: k1 joint, k5 joint, k5 perstep (the per-step approximation
  checked against the exact joint), k20 perstep. Why not k20 joint: part jointsize builds the
  exact k = 20 joint future after reduction (1) below with `joint_columns_recursive` (checked
  against enumeration in every joint run) and logs its column count and the time of one IB
  iteration on it, next to the per-step relevance.
  p(y|b) = sum_s b(s) p(y|s). Two exact reductions before the IB; neither changes any KL
  divergence or I(T;Y): (1) future columns proportional across all rows are summed; (2) beliefs
  with equal p(y|b) (max abs difference < CLASS_TOL) form one predictive class c. At beta = inf
  the IB keeps exactly the classes, so a distinction inside one class merges at every beta.

IB. Minimize I(B;T) - beta I(T;Y) (Tishby, Pereira & Bialek 1999) by the self-consistent
equations, iterated until max |d p(t|c)| < TOL:
    p(t|c) ∝ p(t) exp(-beta KL[p(y|c) || p(y|t)]),   p(t) = sum_c p(c) p(t|c),
    p(y|t) = sum_c p(y|c) p(c|t).
Deterministic annealing from high to low beta on a log grid, starting from p(t|c) = identity.
Restarts at each beta: the warm start (previous beta's solution); a greedy merge of the
converged warm solution (each cluster's nearest cluster by the expected excess KL of its
members; the exact change in the Lagrangian from the Jensen-Shannon form of Slonim & Tishby
1999; every disjoint pair with a negative change, else the cheapest pair); N_PERT warm starts
with log-normal multiplicative noise and 5% uniform mixing; one Dirichlet(1) random start. The
lowest Lagrangian wins. Clusters with equal p(y|t) are then pooled (exact: such a split of T is
independent of B and carries no information).

Distinction types. Belief symbols; translation twin g from the env's group_action
(bisimulation_k.twin_map); room interiors only.
  room      delta(x,h) in room A vs delta(g x, h) in room B (both resolved; matched position
            and heading).
  heading   delta(x,h,R) vs delta(x,h',R), all 6 heading pairs per cell.
  position  delta(x,h,R) vs delta(x',h,R), x' a 4-neighbour of x in the same room.
  resolved  delta(x,h) vs the unresolved twin belief {(x,h): 1/2, (g x,h): 1/2}, for both
            members x and g x.
Pairs with an unvisited symbol are dropped (n reported). A pair is merged at beta when the MAP
clusters of its two beliefs are equal; merge_beta = the largest grid beta at which the pair is
merged there and at every smaller grid beta (inf when both beliefs are in one class).
merge_rate_bits = I(B;T) at merge_beta (H(C) for inf). Second reading: merged when the total
variation between the two p(t|c) rows is <= TV_TOL. Per type: lower median and quartiles over
pairs (no interpolation, so inf stays inf); merge_order 1 = the highest median merge_beta, i.e.
the type that merges first as beta falls; equal medians share a rank.
delta_I_TY (exact, no IB): I(B;Y) - I(B';Y), B' = B with pairs pooled. 'type' pools every pair of
the type at once (union-find closure); 'pair' pools one pair, (p1 + p2) JS(p(y|b1), p(y|b2)),
median over pairs.

Validation (part selftest; every run part repeats it first and aborts on a failure):
  (a) two beliefs with equal p(y|b): equal p(t|b) at every beta; I(B;T), I(T;Y) equal to the
      pooled problem's;
  (b) 2x2, p(b) = 1/2, p(y|b) = BSC(eps): I(B;T) = 0 below beta_c = 1/(1 - 2 eps)^2 and the two
      beliefs separate above it (derivation in `beta_critical`); asymmetric 2x2: separate above
      beta_c = 1/lambda_2(Q), Q(b,b') = sum_y p(y|b) p(b'|y);
  (c) random 8 x 6 joint: I(B;T), I(T;Y) monotone in beta; every grid solution optimal against
      every other grid point (chord slope between grid points i, j in [1/beta_i, 1/beta_j]),
      hence a concave curve;
  (d) the published IB curve of a Bernoulli(p) source through BSC(delta) (Asoodeh & Calmon,
      Entropy 22:1325, 2020, Lemma 4, Eq. 24, credited to Wyner & Ziv 1973):
      IB(R) = h(p * delta) - h(delta * h^-1(h(p) - R)), a * b = a(1 - b) + b(1 - a);
      p = 0.5 and 0.3, delta = 0.1.
The maze curves get check (c); violations are counted in the run log.

Peak memory (stated before launch), per process. Beliefs per step n_traj x N x 8 B
= 2,000 x 400 x 8 = 6.4 MB, about 4 live; run_filter's room posterior n_traj x T x 3 x 8 B
= 9.6 MB; symbol table n_B x N x 8 B = 588 x 400 x 8 = 1.9 MB. Futures: per-step
k x N x n_view x 8 B = 20 x 400 x 176 x 8 = 11 MB; joint k = 5 kept sparse, 287,188 nnz x 12 B
= 3.4 MB, dense only after the column reduction (N x m, m logged). IB: P n_C x m x 8 B, p(y|t)
and its log 2 x n_T x m x 8 B, with n_C, n_T <= 588 and m <= 3,520 for every run part
(per-step k = 20 is the widest; joint m is logged): 3 x 588 x 3,520 x 8 = 50 MB; the per-beta MAP
table n_grid x n_C x 4 B < 1 MB. Imports ~0.4 GB. Bound 1.5 GB; measured max RSS is logged.
Part jointsize (k = 20): recursion sparse, ~1.4 M nonzeros per level plus ~4x that in one level's
candidates (24 B each, ~130 MB); dense class rows n_C x G x 8 B with G the logged column count
(575 x 55,000 x 8 = 250 MB if G ~ 55,000), and one IB step holds P, p(y|t), a clipped copy and
its log, 4 x 250 MB = 1.0 GB. Bound 1.6 GB with imports.

usage:
  ib_merge.py --part selftest --out DIR
  ib_merge.py --part beliefs  --out DIR [--n-traj 2000 --T 200 --seed 0]
  ib_merge.py --part run      --out DIR --k K --relevance joint|perstep
  ib_merge.py --part jointsize --out DIR --k 20
  ib_merge.py --part summary  --out DIR
"""
from __future__ import annotations

import argparse
import csv
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LN2 = np.log(2.0)
TINY = 1e-300
DECIMALS = 6           # belief rounding
CLASS_TOL = 1e-11      # equal p(y|b): max abs difference
POOL_TOL = 1e-9        # equal p(y|t): max abs difference
PT_DROP = 1e-14        # clusters below this mass are dropped
TOL = 1e-9             # convergence, max |d p(t|c)|
MAX_ITER = 5000
MAX_ITER_RANDOM = 1000
N_PERT = 2
TV_TOL = 0.01
BETA_HI = 1e7          # top of the grid, internal beta'
BETA_LO = 0.9          # bottom: beta' < 1 makes T independent of B optimal
PER_DECADE = 25
# Report/data/ceiling_tworoom_summary.csv, row translation / full (n_traj 2000, T 200, seed 0)
SUMMARY_ROOM_STEPS = 301357
SUMMARY_FRAC_GE099 = 0.2058787418244806
TYPES = ('room', 'heading', 'position', 'resolved')


# ---------------------------------------------------------------- information helpers
def xlogx(p):
    p = np.asarray(p, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum())


def xlogx_rows(P):
    P = np.asarray(P, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(P > 0, P * np.log(np.where(P > 0, P, 1.0)), 0.0).sum(1)


def h2(x):
    """Binary entropy in bits."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        a = np.where(x > 0, -x * np.log2(np.where(x > 0, x, 1.0)), 0.0)
        b = np.where(x < 1, -(1 - x) * np.log2(np.where(x < 1, 1 - x, 1.0)), 0.0)
    return a + b


def h2_inv(u):
    """Inverse of h2 on [0, 1/2], by bisection."""
    u = float(np.clip(u, 0.0, 1.0))
    lo, hi = 0.0, 0.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if h2(mid) < u:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def star(a, b):
    return a * (1 - b) + b * (1 - a)


def ib_bsc_published(R, p, delta):
    """Asoodeh & Calmon 2020, Lemma 4, Eq. (24): IB(R) for X ~ Bern(p), p <= 1/2, Y = BSC(delta)(X).
    Bits; R in [0, h(p)]."""
    return float(h2(star(p, delta)) - h2(star(delta, h2_inv(h2(p) - R))))


def js(a, x, y):
    """Jensen-Shannon divergence with weights (a, 1 - a), nats."""
    return -xlogx(a * x + (1 - a) * y) + a * xlogx(x) + (1 - a) * xlogx(y)


def mutual_info_rows(p, P):
    """I(row; column) in nats for row weights p and row-conditional distributions P."""
    py = p @ P
    return float(p @ xlogx_rows(P) - xlogx(py))


def beta_critical(p, P):
    """beta below which T independent of B is a stable fixed point: 1 / lambda_2(Q),
    Q(b,b') = sum_y p(y|b) p(b'|y).

    Derivation. Perturb p(t|b) = p(t) + d_b(t) with sum_b p(b) d_b(t) = 0. To second order
    I(B;T) = 1/2 sum_t sum_b p(b) d_b(t)^2 / p(t) and I(T;Y) = 1/2 sum_t sum_y p(y) (sum_b p(b|y)
    d_b(t))^2 / p(t). With u_b = sqrt(p(b)) d_b the Lagrangian's second variation is
    1/2 sum_t (u'u - beta u'Mu) / p(t), M(b,b') = sum_y p(y|b) p(y|b') sqrt(p(b) p(b')) / p(y),
    u orthogonal to sqrt(p) (M's top eigenvector, eigenvalue 1). The trivial solution is unstable
    iff beta lambda_2(M) > 1. M = D^1/2 Q D^-1/2 (D = diag p), so lambda_2(M) = lambda_2(Q), the
    squared maximal correlation of (B, Y). DSBS: lambda_2 = (1 - 2 eps)^2."""
    p = np.asarray(p, float)
    P = np.asarray(P, float)
    py = p @ P
    s = np.sqrt(p)
    M = (P * s[:, None] / np.sqrt(py)[None, :]) @ (P * s[:, None] / np.sqrt(py)[None, :]).T
    ev = np.sort(np.linalg.eigvalsh(M))[::-1]
    return 1.0 / ev[1] if ev[1] > 0 else np.inf


# ---------------------------------------------------------------- grouping helpers
class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            self.p[max(a, b)] = min(a, b)

    def labels(self):
        r = np.array([self.find(i) for i in range(len(self.p))])
        return np.unique(r, return_inverse=True)[1].ravel()


def equal_rows(X, tol, seed=0):
    """Group rows of dense X whose max abs difference is < tol. Returns group labels.
    Random projections prefilter the candidates; every reported pair is checked exactly."""
    X = np.asarray(X, float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    r = rng.random((X.shape[1], 2))
    z = X @ r
    w = tol * r.sum(0)                       # |z_i - z_j| <= tol * sum(r) if rows are tol-equal
    order = np.argsort(z[:, 0], kind='stable')
    uf = UnionFind(n)
    zs = z[order]
    for a in range(n):
        i = order[a]
        b = a + 1
        while b < n and zs[b, 0] - zs[a, 0] <= w[0]:
            j = order[b]
            if abs(zs[b, 1] - zs[a, 1]) <= w[1] and np.abs(X[i] - X[j]).max() < tol:
                uf.union(i, j)
            b += 1
    return uf.labels()


def proportional_columns(X, decimals=12):
    """Group columns of X (dense or sparse) that are proportional: equal support and equal
    normalized values (column / column sum, rounded). Returns group labels, n_groups."""
    C = sp.csc_matrix(X)
    C.sort_indices()
    keys = {}
    lab = np.empty(C.shape[1], np.int64)
    for j in range(C.shape[1]):
        a, b = C.indptr[j], C.indptr[j + 1]
        idx, val = C.indices[a:b], C.data[a:b]
        nz = val != 0
        idx, val = idx[nz], val[nz]
        s = val.sum()
        k = (idx.tobytes(), np.round(val / s, decimals).tobytes()) if s > 0 else (b'', b'')
        lab[j] = keys.setdefault(k, len(keys))
    return lab, len(keys)


def sum_columns(X, lab, n):
    """X (rows x cols) -> rows x n, summing the columns of each group (dense output)."""
    G = sp.csr_matrix((np.ones(len(lab)), (np.arange(len(lab)), lab)), shape=(len(lab), n))
    out = X @ G
    return out.toarray() if sp.issparse(out) else np.asarray(out)


def pool_rows(p, P, lab):
    """Pool rows with the same label: weights summed, distributions mixed by weight."""
    n = lab.max() + 1
    G = sp.csr_matrix((p, (lab, np.arange(len(lab)))), shape=(n, len(lab)))
    pg = np.asarray(G.sum(1)).ravel()
    Pg = (G @ P) / pg[:, None]
    return pg, np.asarray(Pg)


# ---------------------------------------------------------------- IB core
class IB:
    """IB problem on row weights pc (n,) and row distributions P (n, m), rows summing to 1."""

    def __init__(self, pc, P):
        pc = np.asarray(pc, float)
        P = np.ascontiguousarray(P, float)
        if abs(pc.sum() - 1) > 1e-9 or np.abs(P.sum(1) - 1).max() > 1e-9 or (P < 0).any():
            raise ValueError('pc and the rows of P must be distributions')
        self.pc, self.P = pc, P
        self.negH = xlogx_rows(P)
        self.py = pc @ P
        self.I_BY = float(pc @ self.negH - xlogx(self.py))
        self.H_B = -xlogx(pc)

    def clusters(self, q):
        pt = self.pc @ q
        Wj = q * self.pc[:, None]
        Pyt = (Wj.T @ self.P) / np.maximum(pt, TINY)[:, None]
        return pt, Wj, Pyt

    def info(self, q):
        """I(B;T), I(T;Y) in nats."""
        pt, Wj, Pyt = self.clusters(q)
        with np.errstate(divide='ignore', invalid='ignore'):
            lq = np.where(Wj > 0, np.log(np.where(q > 0, q, 1.0)), 0.0)
        I_BT = float((Wj * lq).sum() - xlogx(pt))
        I_TY = float(pt @ xlogx_rows(Pyt) - xlogx(self.py))
        return I_BT, I_TY

    def lagrangian(self, q, beta):
        a, b = self.info(q)
        return a - beta * b

    def distortion(self, Pyt):
        return self.negH[:, None] - self.P @ np.log(np.maximum(Pyt, TINY)).T

    def step(self, q, beta):
        pt, _, Pyt = self.clusters(q)
        A = np.log(np.maximum(pt, TINY))[None, :] - beta * self.distortion(Pyt)
        A -= A.max(1, keepdims=True)
        qn = np.exp(A)
        return qn / qn.sum(1, keepdims=True)

    def solve(self, q, beta, max_iter=MAX_ITER, tol=TOL):
        for it in range(1, max_iter + 1):
            qn = self.step(q, beta)
            d = np.abs(qn - q).max()
            q = qn
            if d < tol:
                return q, it, True
        return q, max_iter, False

    def pool(self, q):
        """Drop clusters with p(t) < PT_DROP; sum clusters whose p(y|t) are equal."""
        pt = self.pc @ q
        q = q[:, pt >= PT_DROP]
        q = q / q.sum(1, keepdims=True)
        _, _, Pyt = self.clusters(q)
        lab = equal_rows(Pyt, POOL_TOL)
        n = lab.max() + 1
        if n == q.shape[1]:
            return q
        out = np.zeros((q.shape[0], n))
        np.add.at(out.T, lab, q.T)
        return out

    def merge_proposal(self, q, beta):
        """Greedy merge of the converged q (see module docstring). None if K < 2."""
        pt, Wj, Pyt = self.clusters(q)
        K = len(pt)
        if K < 2:
            return None
        D = self.distortion(Pyt)
        Pct = Wj / np.maximum(pt, TINY)[None, :]          # p(c|t), columns sum to 1
        E = Pct.T @ D                                      # E[i, j] = sum_c p(c|t_i) D[c, j]
        prox = E - np.diag(E)[:, None]
        np.fill_diagonal(prox, np.inf)
        nn = prox.argmin(1)
        cand = {(min(i, j), max(i, j)) for i, j in enumerate(nn)}
        cost = []
        for i, j in cand:
            s = pt[i] + pt[j]
            a = pt[i] / s
            dY = s * js(a, Pyt[i], Pyt[j])
            dB = s * js(a, Pct[:, i], Pct[:, j])
            cost.append((beta * dY - dB, i, j))
        cost.sort()
        chosen, used = [], set()
        for c, i, j in cost:
            if c >= 0 and chosen:
                break
            if i in used or j in used:
                continue
            chosen.append((i, j))
            used |= {i, j}
            if c >= 0:
                break
        q = q.copy()
        drop = []
        for i, j in chosen:
            q[:, i] += q[:, j]
            drop.append(j)
        return np.delete(q, drop, axis=1)


def anneal(ib, betas, q0=None, seed=0, n_pert=N_PERT, callback=None, max_iter=MAX_ITER):
    """Deterministic annealing over `betas` (descending). Returns one row per beta."""
    rng = np.random.default_rng(seed)
    q = np.eye(len(ib.pc)) if q0 is None else q0
    rows = []
    for beta in betas:
        t0 = time.time()
        cands = []
        qw, it, conv = ib.solve(q, beta, max_iter)
        cands.append(('warm', qw, it, conv))
        qm = ib.merge_proposal(qw, beta)
        if qm is not None:
            cands.append(('merge',) + ib.solve(qm, beta, max_iter))
        K = qw.shape[1]
        for r in range(n_pert):
            qp = qw * np.exp(rng.normal(0.0, 1.0, qw.shape))
            qp = 0.95 * qp / qp.sum(1, keepdims=True) + 0.05 / K
            cands.append((f'pert{r}',) + ib.solve(qp, beta, max_iter))
        qr = rng.dirichlet(np.ones(K), size=qw.shape[0])
        cands.append(('random',) + ib.solve(qr, beta, MAX_ITER_RANDOM))
        Ls = [ib.lagrangian(c[1], beta) for c in cands]
        w = int(np.argmin(Ls))
        name, qb, it, conv = cands[w]
        q = ib.pool(qb)
        I_BT, I_TY = ib.info(q)
        pt = ib.pc @ q
        mapc = q.argmax(1)
        row = dict(beta_ib=float(beta), I_BT_bits=I_BT / LN2, I_TY_bits=I_TY / LN2,
                   L_bits=(I_BT - beta * I_TY) / LN2, n_clusters_effective=int(len(np.unique(mapc))),
                   n_clusters_soft=int((pt > 1e-12).sum()), perplexity_T=float(np.exp(-xlogx(pt))),
                   winner=name, n_iter=int(it), converged=bool(conv),
                   L_gap_warm_bits=(Ls[0] - Ls[w]) / LN2, seconds=time.time() - t0)
        rows.append(row)
        if callback is not None:
            callback(beta, q, row)
    return rows


def beta_grid(hi=BETA_HI, lo=BETA_LO, per_decade=PER_DECADE):
    n = int(np.ceil(np.log10(hi / lo) * per_decade)) + 1
    return np.geomspace(hi, lo, n)


def optimality_violations(rows, tol_bits=1e-8):
    """Check (c): each grid solution must beat every other grid point at its own beta.
    Also monotonicity in beta. Returns (n_violations, max_violation_bits, n_monotone_violations)."""
    b = np.array([r['beta_ib'] for r in rows])
    R = np.array([r['I_BT_bits'] for r in rows])
    I = np.array([r['I_TY_bits'] for r in rows])
    own = R - b * I
    other = R[None, :] - b[:, None] * I[None, :]            # [i, j]: point j at beta_i
    viol = own[:, None] - other                             # > 0: point j beats point i at beta_i
    np.fill_diagonal(viol, -np.inf)
    o = np.argsort(-b)
    mono = int((np.diff(R[o]) > tol_bits).sum() + (np.diff(I[o]) > tol_bits).sum())
    return int((viol > tol_bits).sum()), float(max(viol.max(), 0.0)), mono


def concavity_violations(rows, tol=1e-6):
    """Chord slopes of the curve sorted by I(B;T) must not increase (points with distinct R)."""
    R = np.array([r['I_BT_bits'] for r in rows])
    I = np.array([r['I_TY_bits'] for r in rows])
    o = np.argsort(R)
    R, I = R[o], I[o]
    keep = np.concatenate([[True], np.diff(R) > 1e-9])
    R, I = R[keep], I[keep]
    if len(R) < 3:
        return 0
    s = np.diff(I) / np.diff(R)
    return int((np.diff(s) > tol * (1 + np.abs(s[:-1]))).sum())


# ---------------------------------------------------------------- selftest
def selftest(log=print):
    """Toy problems with known answers. Returns (all_ok, rows)."""
    out = []

    def rec(name, ok, detail):
        out.append(dict(test=name, ok=bool(ok), detail=detail))
        log(f'[selftest] {name}: {"PASS" if ok else "FAIL"} {detail}')

    rng = np.random.default_rng(1)
    grid = beta_grid(1e3, 0.9, 30)

    # (a) identical futures merge at every beta at zero cost
    P4 = rng.dirichlet(np.ones(4), size=4)
    P = np.vstack([P4[:1], P4])                       # rows 0 and 1 identical
    p = rng.dirichlet(np.ones(5))
    tv = []
    full = anneal(IB(p, P), grid, callback=lambda b, q, r: tv.append(0.5 * np.abs(q[0] - q[1]).sum()))
    pooled = anneal(IB(np.concatenate([[p[0] + p[1]], p[2:]]), P[1:]), grid, seed=2)
    dR = max(abs(a['I_BT_bits'] - c['I_BT_bits']) for a, c in zip(full, pooled))
    dI = max(abs(a['I_TY_bits'] - c['I_TY_bits']) for a, c in zip(full, pooled))
    rec('a_identical_futures', max(tv) < 1e-9 and dR < 1e-7 and dI < 1e-7,
        f'max TV(p(t|b0), p(t|b1)) = {max(tv):.2e}; max |dI_BT| = {dR:.2e}, max |dI_TY| = {dI:.2e} bits '
        f'vs pooled problem; pooled-pair JS loss = {(p[0] + p[1]) * js(p[0] / (p[0] + p[1]), P[0], P[1]):.1e}')

    # (b) 2x2 symmetric: merge exactly at beta_c = 1/(1-2eps)^2
    eps = 0.1
    Pb = np.array([[1 - eps, eps], [eps, 1 - eps]])
    bc = beta_critical([0.5, 0.5], Pb)
    bc_closed = 1 / (1 - 2 * eps) ** 2
    g2 = np.unique(np.concatenate([beta_grid(100, 0.9, 60), bc * np.array([0.9, 0.98, 1.02, 1.1])]))[::-1]
    sep = []
    rows2 = anneal(IB([0.5, 0.5], Pb), g2,
                   callback=lambda b, q, r: sep.append(q[0].argmax() != q[1].argmax()))
    R2 = np.array([r['I_BT_bits'] for r in rows2])
    below = g2 <= 0.98 * bc
    above = g2 >= 1.02 * bc
    merged_at = g2[np.array(sep) == False]                          # noqa: E712
    detected = merged_at.max() if len(merged_at) else np.nan
    gap = max(abs(r['I_TY_bits'] - ib_bsc_published(r['I_BT_bits'], 0.5, eps))
              for r, b in zip(rows2, g2) if b >= 1.02 * bc)
    ok = (abs(bc - bc_closed) < 1e-9 and R2[below].max() < 1e-6 and not np.array(sep)[below].any()
          and np.array(sep)[above].all() and R2[above].min() > 1e-6 and gap < 1e-5)
    rec('b_2x2_symmetric', ok,
        f'beta_c analytic = {bc_closed:.6f} (lambda_2 route {bc:.6f}); largest grid beta merged = '
        f'{detected:.6f}; max I_BT below 0.98 beta_c = {R2[below].max():.2e} bits; min I_BT above '
        f'1.02 beta_c = {R2[above].min():.2e} bits; max |I_TY - published IB(I_BT)| above = {gap:.2e}')

    # (b') 2x2 asymmetric: separate above 1/lambda_2(Q)
    pa = np.array([0.3, 0.7])
    Pa = np.array([[0.9, 0.1], [0.25, 0.75]])
    bca = beta_critical(pa, Pa)
    g3 = np.unique(np.concatenate([beta_grid(100, 0.9, 60), bca * np.array([1.02, 1.1])]))[::-1]
    sepa = []
    rows3 = anneal(IB(pa, Pa), g3, callback=lambda b, q, r: sepa.append(q[0].argmax() != q[1].argmax()))
    R3 = np.array([r['I_BT_bits'] for r in rows3])
    ab = g3 >= 1.02 * bca
    merged3 = g3[np.array(sepa) == False]                           # noqa: E712
    rec('b_2x2_asymmetric', bool(np.array(sepa)[ab].all() and R3[ab].min() > 1e-6),
        f'beta_c = 1/lambda_2(Q) = {bca:.6f}; largest grid beta merged = '
        f'{(merged3.max() if len(merged3) else np.nan):.6f}; min I_BT above 1.02 beta_c = {R3[ab].min():.2e} bits')

    # (c) random joint: monotone, globally consistent, concave
    pr = rng.dirichlet(np.ones(8))
    Pr = rng.dirichlet(0.5 * np.ones(6), size=8)
    rows4 = anneal(IB(pr, Pr), beta_grid(1e3, 0.9, 30))
    nv, mv, nm = optimality_violations(rows4)
    nc = concavity_violations(rows4)
    rec('c_curve_shape', nv == 0 and nm == 0 and nc == 0,
        f'{len(rows4)} grid points; pairwise-optimality violations {nv} (max {mv:.2e} bits); '
        f'monotonicity violations {nm}; concavity violations {nc}; I_BT at beta=0.9: '
        f'{rows4[-1]["I_BT_bits"]:.2e}; I_TY at top {rows4[0]["I_TY_bits"]:.6f} vs I(B;Y) '
        f'{IB(pr, Pr).I_BY / LN2:.6f}')

    # (d) published curve, Bernoulli(p) through BSC(delta)
    for pp in (0.5, 0.3):
        Pd = np.array([[1 - eps, eps], [eps, 1 - eps]])
        rows5 = anneal(IB([1 - pp, pp], Pd), beta_grid(1e3, 0.9, 30))
        g = [r['I_TY_bits'] - ib_bsc_published(min(r['I_BT_bits'], float(h2(pp))), pp, eps) for r in rows5]
        rec(f'd_published_curve_p{pp}', max(g) < 1e-9 and min(g) > -1e-5,
            f'{len(rows5)} points; I_TY - IB_published(I_BT): max {max(g):.2e}, min {min(g):.2e} bits; '
            f'I_BT range {rows5[-1]["I_BT_bits"]:.2e}..{rows5[0]["I_BT_bits"]:.4f}')

    return all(r['ok'] for r in out), out


# ---------------------------------------------------------------- maze: beliefs
def world():
    from project5_symmetry.analysis import ceiling_exact as ce
    env = ce.make_world_env('translation')
    return env, ce.build_world(env)


def part_beliefs(a, log):
    from project5_symmetry.analysis import ceiling_exact as ce
    from project5_symmetry.analysis.causal_state_machine import key_of, predictive_filter
    out = Path(a.out)
    t0 = time.time()
    env, W = world()
    S, speed = ce.sample_trajectories(env, W, a.n_traj, a.T, a.seed)
    log(f'world translation, signal full: N = {W["N"]} states, {W["obs_id"].max() + 1} views; '
        f'sampled {a.n_traj} x {a.T} (seed {a.seed}) in {time.time() - t0:.0f} s')
    y = ce.room_label(W)
    res, _ = ce.run_filter(W, S, speed, 'full', {'room': (y, 3, None)})
    post = res['room_post']
    inroom = y[S] < 2
    n_room = int(inroom.sum())
    frac = float((res['room'][inroom] >= 0.99).mean())
    ok_traj = n_room == SUMMARY_ROOM_STEPS and abs(frac - SUMMARY_FRAC_GE099) < 1e-12
    log(f'[check] trajectories vs ceiling_tworoom_summary.csv: room_steps {n_room} (csv '
        f'{SUMMARY_ROOM_STEPS}), frac_room_steps_ge_099 {frac!r} (csv {SUMMARY_FRAC_GE099!r}) -> '
        f'{"PASS" if ok_traj else "FAIL"}')
    key = key_of(W, 'full')
    table = {}
    err = 0.0
    for t, b, _ in predictive_filter(W, key, S, speed):
        m = np.stack([b[:, y == c].sum(1) for c in range(3)], 1)
        err = max(err, float(np.abs(m - post[:, t]).max()))
        r = np.round(b, DECIMALS)
        for row in r:
            nz = np.nonzero(row)[0]
            k = (nz.tobytes(), row[nz].tobytes())
            e = table.get(k)
            if e is None:
                table[k] = [1, t]
            else:
                e[0] += 1
    ok_f = err < 1e-10
    log(f'[check] predictive_filter belief vs run_filter room posterior: max abs diff {err:.2e} -> '
        f'{"PASS" if ok_f else "FAIL"}')
    if not (ok_traj and ok_f):
        raise SystemExit('belief checks failed')
    keys = list(table)
    nB, N = len(keys), W['N']
    Bm = np.zeros((nB, N))
    cnt = np.empty(nB, np.int64)
    first_t = np.empty(nB, np.int64)
    for i, k in enumerate(keys):
        idx = np.frombuffer(k[0], np.int64)
        Bm[i, idx] = np.frombuffer(k[1], np.float64)
        cnt[i], first_t[i] = table[k]
    Bm /= Bm.sum(1, keepdims=True)
    o = np.lexsort((first_t, -cnt))
    Bm, cnt, first_t = Bm[o], cnt[o], first_t[o]
    _, tw = _twin(W)
    sup = (Bm > 0).sum(1)
    kind = np.array(['other'] * nB, dtype=object)
    kind[sup == 1] = 'point'
    for i in np.where(sup == 2)[0]:
        s0, s1 = np.nonzero(Bm[i])[0]
        if tw[s0] == s1 and abs(Bm[i, s0] - 0.5) < 1e-12 and abs(Bm[i, s1] - 0.5) < 1e-12:
            kind[i] = 'twin'
    tot = cnt.sum()
    log(f'belief symbols: {nB} (rounded to {DECIMALS} decimals) over {tot} visits; point masses '
        f'{(kind == "point").sum()} (visit mass {cnt[kind == "point"].sum() / tot:.4f}), unresolved twin '
        f'pairs {(kind == "twin").sum()} (mass {cnt[kind == "twin"].sum() / tot:.4f}), other '
        f'{(kind == "other").sum()} (mass {cnt[kind == "other"].sum() / tot:.4f}); support size max {sup.max()}')
    np.savez_compressed(out / 'beliefs.npz', B=Bm, count=cnt, first_t=first_t, kind=kind.astype(str),
                        S=S, speed=speed, n_traj=a.n_traj, T=a.T, seed=a.seed)
    st = W['states']
    rows = []
    for i in range(nB):
        nz = np.nonzero(Bm[i])[0]
        rows.append(dict(symbol=i, count=int(cnt[i]), p=cnt[i] / tot, kind=kind[i], first_t=int(first_t[i]),
                         support=' '.join(f'{st[s, 0]},{st[s, 1]},{st[s, 2]}' for s in nz),
                         probs=' '.join(f'{Bm[i, s]:.6f}' for s in nz)))
    write_csv(out / 'ib_beliefs.csv', rows)


def _twin(W):
    from project5_symmetry.analysis.bisimulation_k import twin_map
    return twin_map(W)


# ---------------------------------------------------------------- maze: futures
def policy_probs(W):
    from project5_symmetry.analysis import ceiling_exact as ce
    pa = {ce.LEFT: 0.4 * 0.375, ce.RIGHT: 0.4 * 0.375, ce.FORWARD: 0.6, ce.STOP: 0.4 * 0.25}
    N = W['N']
    P = sum(pr * sp.csr_matrix((np.ones(N), (np.arange(N), W['nxt'][a])), shape=(N, N))
            for a, pr in pa.items())
    if abs((P - W['P'])).max() > 1e-15:
        raise AssertionError('action probabilities do not reproduce ceiling_exact P')
    return pa


def futures_perstep(W, k):
    """State-level p(o_{t+j} = v | s_t = s), j = 1..k, concatenated: N x (k n_view), rows sum to k."""
    N, v = W['N'], W['obs_id']
    nv = v.max() + 1
    O = np.zeros((N, nv))
    O[np.arange(N), v] = 1.0
    F, blocks = O, []
    for _ in range(k):
        F = W['P'] @ F
        blocks.append(F)
    return np.concatenate(blocks, 1)


def futures_joint(W, k):
    """State-level exact p(o_{t+1..t+k} | s_t = s) by recursion over all 4^k action sequences.
    Returns sparse N x n_seq and the per-step marginal check error against P^j O."""
    pa = policy_probs(W)
    N, v, nxt = W['N'], W['obs_id'], W['nxt']
    nv = int(v.max() + 1)
    dist = [{(): 1.0} for _ in range(N)]
    for _ in range(k):
        new = []
        for s in range(N):
            d = {}
            for a, pr in pa.items():
                s2 = int(nxt[a, s])
                for seq, q in dist[s2].items():
                    kk = (int(v[s2]),) + seq
                    d[kk] = d.get(kk, 0.0) + pr * q
            new.append(d)
        dist = new
    ids, rows, cols, vals = {}, [], [], []
    for s, d in enumerate(dist):
        for seq, q in d.items():
            rows.append(s)
            cols.append(ids.setdefault(seq, len(ids)))
            vals.append(q)
    M = sp.csr_matrix((vals, (rows, cols)), shape=(N, len(ids)))
    seqs = np.array(list(ids), np.int64).reshape(len(ids), k)
    marg = futures_perstep(W, k)
    err = 0.0
    for j in range(k):
        G = sp.csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), seqs[:, j])), shape=(len(ids), nv))
        err = max(err, float(np.abs((M @ G).toarray() - marg[:, j * nv:(j + 1) * nv]).max()))
    return M, err


def joint_columns_recursive(W, k, log=None):
    """Exact joint k-step future after summing proportional columns, without enumerating
    sequences. A sequence column c_y(s) = P(y | s_t = s). For y = (v, y'), c_y = A_v c_y' with
    (A_v x)(s) = sum_a pi(a) 1[view(nxt_a(s)) = v] x(nxt_a(s)), so every y' in a proportional
    group g gives c_(v, y') proportional to A_v C_g, C_g = the group's summed column. Level j:
    apply every A_v to every group column, then sum proportional results. Returns sparse
    N x G (columns sum over all groups to 1 per state) and the group count per level."""
    pa = policy_probs(W)
    N, v, nxt = W['N'], W['obs_id'], W['nxt']
    nv = int(v.max() + 1)
    C = sp.csr_matrix(np.ones((1, N)))
    counts = []
    for j in range(1, k + 1):
        rows, cols, vals = [], [], []
        for a, pr in pa.items():
            Y = sp.coo_matrix(C[:, nxt[a]] * pr)
            rows.append(Y.row.astype(np.int64) * nv + v[nxt[a]][Y.col])
            cols.append(Y.col)
            vals.append(Y.data)
        R = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(C.shape[0] * nv, N))
        R.sum_duplicates()
        R.eliminate_zeros()
        R = R[np.diff(R.indptr) > 0]
        lab, n = proportional_columns(R.T.tocsc())
        G = sp.csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(n, len(lab)))
        C = (G @ R).tocsr()
        counts.append(n)
        if log is not None:
            log(f'  joint level {j}: {n} columns, {C.nnz} nonzeros, max |sum - 1| '
                f'{np.abs(np.asarray(C.sum(0)).ravel() - 1).max():.1e}, max RSS '
                f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB')
    return C.T.tocsr(), counts


# ---------------------------------------------------------------- maze: pairs
def distinction_pairs(W, Bm, kind):
    """Belief-symbol pairs per distinction type (module docstring). Returns {type: [(b1, b2, s1, s2)]},
    {type: n_missing}."""
    y, tw = _twin(W)
    st = W['states']
    point = {int(np.nonzero(Bm[i])[0][0]): i for i in np.where(kind == 'point')[0]}
    twin = {}
    for i in np.where(kind == 'twin')[0]:
        s0, s1 = np.nonzero(Bm[i])[0]
        twin[int(s0 if y[s0] == 0 else s1)] = i
    cand = {t: [] for t in TYPES}
    room_states = np.where(y < 2)[0]
    for s in room_states:
        c, r, h = st[s]
        if y[s] == 0:
            cand['room'].append((s, tw[s]))
            cand['resolved'].append((s, ('twin', s)))
            cand['resolved'].append((tw[s], ('twin', s)))
        for h2_ in range(h + 1, 4):
            cand['heading'].append((s, W['index'][(c, r, h2_)]))
        for dc, dr in ((1, 0), (0, 1)):
            j = W['index'].get((c + dc, r + dr, h))
            if j is not None and y[j] == y[s]:
                cand['position'].append((s, j))
    pairs, missing = {}, {}
    for t, lst in cand.items():
        pairs[t], missing[t] = [], 0
        for s1, s2 in lst:
            b1 = point.get(int(s1))
            if isinstance(s2, tuple):
                b2, s2v = twin.get(int(s2[1])), -1
            else:
                b2, s2v = point.get(int(s2)), int(s2)
            if b1 is None or b2 is None:
                missing[t] += 1
            else:
                pairs[t].append((b1, b2, int(s1), s2v))
    return pairs, missing


# ---------------------------------------------------------------- maze: one IB run
def part_run(a, log):
    out = Path(a.out)
    tag = f'k{a.k}_{a.relevance}'
    t_start = time.time()
    ok, _ = selftest(log)
    if not ok:
        raise SystemExit('selftest failed: run aborted')
    d = np.load(out / 'beliefs.npz', allow_pickle=False)
    Bm, cnt, kind = d['B'], d['count'], d['kind']
    pb = cnt / cnt.sum()
    _, W = world()
    if Bm.shape[1] != W['N']:
        raise AssertionError('beliefs.npz does not match the world')
    if a.relevance == 'joint':
        Fs, err = futures_joint(W, a.k)
        log(f'[check] joint futures k = {a.k}: {Fs.shape[1]} sequences, {Fs.nnz} nonzeros; per-step '
            f'marginals vs P^j O max abs diff {err:.2e} -> {"PASS" if err < 1e-12 else "FAIL"}')
        if err >= 1e-12:
            raise SystemExit('joint futures check failed')
        kk = 1
    else:
        Fs = sp.csr_matrix(futures_perstep(W, a.k) / a.k)
        kk = a.k
        log(f'per-step futures k = {a.k}: {Fs.shape[1]} columns (k x views), weight 1/k each')
    m0 = Fs.shape[1]
    lab, m1 = proportional_columns(Fs)
    Fr = sum_columns(Fs, lab, m1)                               # N x m1 dense
    Pb_full = sp.csr_matrix(Bm) @ Fs                            # n_B x m0 sparse
    Pb = Bm @ Fr                                                # n_B x m1 dense
    I_full = _mi_sparse(pb, Pb_full)
    I_red = mutual_info_rows(pb, Pb)
    rq = np.random.default_rng(5).dirichlet(np.ones(5), size=len(pb))
    pt_r = pb @ rq
    J_full = _mi_sparse(pt_r, sp.diags(1 / pt_r) @ (sp.csr_matrix((rq * pb[:, None]).T) @ Pb_full))
    J_red = mutual_info_rows(pt_r, ((rq * pb[:, None]).T @ Pb) / pt_r[:, None])
    ok_red = abs(I_full - I_red) < 1e-10 and abs(J_full - J_red) < 1e-10
    log(f'[check] column reduction {m0} -> {m1}: I(B;Y) {I_full / LN2:.12f} vs {I_red / LN2:.12f} bits; '
        f'random-encoder I(T;Y) {J_full / LN2:.12f} vs {J_red / LN2:.12f} -> {"PASS" if ok_red else "FAIL"}')
    if not ok_red:
        raise SystemExit('column reduction check failed')
    if a.relevance == 'joint':
        Cr, _ = joint_columns_recursive(W, a.k)
        I_rec = _mi_sparse(pb, sp.csr_matrix(Bm) @ Cr)
        ok_rec = Cr.shape[1] == m1 and abs(I_rec - I_full) < 1e-10
        log(f'[check] recursive joint columns {Cr.shape[1]} vs enumerated then reduced {m1}; I(B;Y) '
            f'{I_rec / LN2:.12f} vs {I_full / LN2:.12f} bits -> {"PASS" if ok_rec else "FAIL"}')
        if not ok_rec:
            raise SystemExit('recursive joint check failed')
    del Pb_full
    cls = equal_rows(Pb, CLASS_TOL)
    pc, Pc = pool_rows(pb, Pb, cls)
    lab2, m2 = proportional_columns(Pc)
    Pc = sum_columns(Pc, lab2, m2)
    nC = len(pc)
    H_C = -xlogx(pc) / LN2
    ib = IB(pc, Pc / Pc.sum(1, keepdims=True))
    log(f'{tag}: n_B = {len(pb)} belief symbols (H(B) = {-xlogx(pb) / LN2:.4f} bits), n_C = {nC} predictive '
        f'classes (H(C) = {H_C:.4f} bits), future columns {m0} -> {m1} -> {m2} (class level); '
        f'I(B;Y) = {kk * ib.I_BY / LN2:.6f} bits (sum convention); P matrix {nC} x {m2} x 8 B = '
        f'{nC * m2 * 8 / 1e6:.1f} MB')
    pairs, missing = distinction_pairs(W, Bm, kind)
    cp = sorted({(min(cls[b1], cls[b2]), max(cls[b1], cls[b2])) for t in TYPES
                 for b1, b2, _, _ in pairs[t] if cls[b1] != cls[b2]})
    cp_idx = {x: i for i, x in enumerate(cp)}
    cpa = np.array(cp, np.int64).reshape(-1, 2)
    maps, tvs = [], []

    def cb(beta, q, row):
        mp = q.argmax(1)
        maps.append(mp.astype(np.int32))
        tvs.append(0.5 * np.abs(q[cpa[:, 0]] - q[cpa[:, 1]]).sum(1) if len(cpa) else np.zeros(0))
        if len(maps) % 10 == 1:
            log(f'  beta {beta / kk:.4g}: I_BT {row["I_BT_bits"]:.5f} I_TY {row["I_TY_bits"] * kk:.5f} '
                f'n_eff {row["n_clusters_effective"]} winner {row["winner"]} iters {row["n_iter"]} '
                f'{row["seconds"]:.1f} s', flush=True)

    grid = beta_grid()
    rows = anneal(ib, grid, callback=cb)
    for r in rows:
        r.update(run=tag, k=a.k, relevance=a.relevance, beta=r['beta_ib'] / kk, I_TY_bits=r['I_TY_bits'] * kk)
    curve = [{c: r[c] for c in ('run', 'k', 'relevance', 'beta', 'beta_ib', 'I_BT_bits', 'I_TY_bits',
                                'n_clusters_effective', 'n_clusters_soft', 'perplexity_T', 'winner',
                                'n_iter', 'converged', 'L_gap_warm_bits', 'seconds')} for r in rows]
    write_csv(out / f'ib_curve_{tag}.csv', curve)
    chk = [dict(r, I_TY_bits=r['I_TY_bits'] / kk) for r in rows]   # internal convention for the check
    nv, mv, nm = optimality_violations(chk)
    nconc = concavity_violations(chk)
    log(f'[check] {tag} curve: pairwise-optimality violations {nv} of {len(rows) * (len(rows) - 1)} '
        f'(max {mv:.2e} bits), monotonicity violations {nm}, concavity violations {nconc}; '
        f'top: n_eff {rows[0]["n_clusters_effective"]} of {nC} classes, I_BT {rows[0]["I_BT_bits"]:.6f} '
        f'(H(C) {H_C:.6f}); bottom beta {rows[-1]["beta"]:.4g}: I_BT {rows[-1]["I_BT_bits"]:.2e} bits; '
        f'unconverged winners {sum(not r["converged"] for r in rows)}; winners '
        + ', '.join(f'{w} {sum(r["winner"] == w for r in rows)}' for w in sorted({r["winner"] for r in rows})))
    maps = np.array(maps)
    tvs = np.array(tvs)
    betas = np.array([r['beta'] for r in rows])
    I_BT = np.array([r['I_BT_bits'] for r in rows])
    np.savez_compressed(out / f'ib_assign_{tag}.npz', beta=betas, map=maps, classes=cls, tv=tvs, class_pairs=cpa)

    def merge_beta(merged):
        """merged: bool over the descending grid. Largest beta merged there and at all smaller."""
        tail = np.flip(np.logical_and.accumulate(np.flip(merged)))
        return (betas[tail].max(), I_BT[tail][0]) if tail.any() else (np.nan, np.nan)

    prow, drow = [], []
    st = W['states']
    for t in TYPES:
        uf = UnionFind(len(pb))
        mb, mr, mt, dp = [], [], [], []
        for b1, b2, s1, s2 in pairs[t]:
            uf.union(b1, b2)
            c1, c2 = cls[b1], cls[b2]
            if c1 == c2:
                beta_m, rate, beta_t = np.inf, H_C, np.inf
            else:
                beta_m, rate = merge_beta(maps[:, c1] == maps[:, c2])
                beta_t, _ = merge_beta(tvs[:, cp_idx[(min(c1, c2), max(c1, c2))]] <= TV_TOL)
            s_ = pb[b1] + pb[b2]
            dpair = kk * s_ * js(pb[b1] / s_, Pb[b1], Pb[b2]) / LN2
            mb.append(beta_m); mr.append(rate); mt.append(beta_t); dp.append(dpair)
            prow.append(dict(run=tag, type=t, b1=b1, b2=b2, state1=_st(st, s1), state2=_st(st, s2) if s2 >= 0 else 'twin',
                             p_b1=pb[b1], p_b2=pb[b2], class1=int(c1), class2=int(c2), merge_beta=beta_m,
                             merge_rate_bits=rate, merge_beta_tv=beta_t, delta_I_TY_pair_bits=dpair))
        pg, Pg = pool_rows(pb, Pb, uf.labels())
        dtype_ = kk * (mutual_info_rows(pb, Pb) - mutual_info_rows(pg, Pg)) / LN2
        mb, mr, mt = np.array(mb), np.array(mr), np.array(mt)
        drow.append(dict(run=tag, k=a.k, relevance=a.relevance, type=t, n_pairs=len(mb), n_missing=missing[t],
                         n_same_class=int(np.isinf(mb).sum()), n_never_merged=int(np.isnan(mb).sum()),
                         merge_beta_median=_q(mb, 50), merge_beta_q25=_q(mb, 25), merge_beta_q75=_q(mb, 75),
                         merge_rate_bits_median=_q(mr, 50), merge_beta_tv_median=_q(mt, 50),
                         delta_I_TY_type_bits=dtype_, delta_I_TY_pair_median_bits=_q(np.array(dp), 50)))
    order = sorted(range(len(drow)), key=lambda i: -_sortkey(drow[i]['merge_beta_median']))
    levels = sorted({_sortkey(r['merge_beta_median']) for r in drow}, reverse=True)
    for r in drow:                                   # 1 = merges first (highest beta); ties share a rank
        r['merge_order'] = levels.index(_sortkey(r['merge_beta_median'])) + 1
    write_csv(out / f'ib_pairs_{tag}.csv', prow)
    write_csv(out / f'ib_distinctions_{tag}.csv', drow)
    for i in order:
        r = drow[i]
        log(f'  merge #{r["merge_order"]} {r["type"]}: n = {r["n_pairs"]} (missing {r["n_missing"]}, same class '
            f'{r["n_same_class"]}), median merge beta {r["merge_beta_median"]:.4g} [IQR {r["merge_beta_q25"]:.4g}, '
            f'{r["merge_beta_q75"]:.4g}], rate {r["merge_rate_bits_median"]:.4f} bits, TV-reading median beta '
            f'{r["merge_beta_tv_median"]:.4g}; delta I_TY type {r["delta_I_TY_type_bits"]:.5f} bits, pair median '
            f'{r["delta_I_TY_pair_median_bits"]:.2e} bits')
    log(f'{tag}: wall {time.time() - t_start:.0f} s, max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB')


def part_jointsize(a, log):
    """Size and IB-iteration time of the exact joint future at horizon k, next to per-step."""
    d = np.load(Path(a.out) / 'beliefs.npz', allow_pickle=False)
    Bm, pb = d['B'], d['count'] / d['count'].sum()
    _, W = world()
    for rel in ('joint', 'perstep'):
        t0 = time.time()
        if rel == 'joint':
            Fs, counts = joint_columns_recursive(W, a.k, log)
        else:
            Fs = sp.csr_matrix(futures_perstep(W, a.k) / a.k)
        Pb = (sp.csr_matrix(Bm) @ Fs).toarray()
        lab, m1 = proportional_columns(Pb)
        Pb = sum_columns(Pb, lab, m1)
        cls = equal_rows(Pb, CLASS_TOL)
        pc, Pc = pool_rows(pb, Pb, cls)
        del Pb
        Pc /= Pc.sum(1, keepdims=True)
        ib = IB(pc, Pc)
        q = 0.9 * np.eye(len(pc)) + 0.1 / len(pc)
        t1 = time.time()
        for _ in range(3):
            q = ib.step(q, 10.0)
        log(f'k = {a.k} {rel}: {Fs.shape[1]} state-level columns, {m1} after belief-level reduction, '
            f'{len(pc)} classes; build {t1 - t0:.1f} s; one IB step with K = n_C: {(time.time() - t1) / 3:.3f} s; '
            f'max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB')
        del ib, Pc, Fs


def _mi_sparse(p, P):
    """I in nats for sparse row distributions P (rows sum to 1)."""
    P = sp.csr_matrix(P)
    d = P.data
    negH = np.asarray(sp.csr_matrix((d * np.log(np.where(d > 0, d, 1.0)), P.indices, P.indptr),
                                    shape=P.shape).sum(1)).ravel()
    py = np.asarray(P.T @ p).ravel()
    return float(p @ negH - xlogx(py))


def _st(st, s):
    return f'{st[s, 0]},{st[s, 1]},{st[s, 2]}'


def _q(x, q):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q, method='lower')) if len(x) else np.nan


def _sortkey(v):
    return -np.inf if np.isnan(v) else v


def part_summary(a, log):
    """Concatenate the per-run CSVs. Adds, per type, the pairs with a finite merge_beta (the pairs
    whose beliefs are in different predictive classes): their count, lower-median merge_beta,
    merge rate and TV-reading merge_beta, read from ib_pairs_<run>.csv."""
    out = Path(a.out)

    def read(f):
        with open(f) as fh:
            return list(csv.DictReader(fh))

    curves = [r for f in sorted(out.glob('ib_curve_k*.csv')) for r in read(f)]
    if curves:
        write_csv(out / 'ib_curves.csv', curves)
    drows = []
    for f in sorted(out.glob('ib_distinctions_k*.csv')):
        tag = f.stem[len('ib_distinctions_'):]
        pairs = read(out / f'ib_pairs_{tag}.csv')
        for r in read(f):
            pr = [p for p in pairs if p['type'] == r['type']]
            mb = np.array([float(p['merge_beta']) for p in pr])
            rt = np.array([float(p['merge_rate_bits']) for p in pr])
            tv = np.array([float(p['merge_beta_tv']) for p in pr])
            fin = np.isfinite(mb)
            r.update(n_finite=int(fin.sum()), merge_beta_median_finite=_q(mb[fin], 50),
                     merge_rate_bits_median_finite=_q(rt[fin], 50), merge_beta_tv_median_finite=_q(tv[fin], 50))
            drows.append(r)
            log(f'{tag:12s} #{r["merge_order"]} {r["type"]:9s} n {r["n_pairs"]:>3s}, beta = inf {r["n_same_class"]:>3s}; '
                f'median merge beta {float(r["merge_beta_median"]):.4g} (rate {float(r["merge_rate_bits_median"]):.4f} '
                f'bits); finite pairs {r["n_finite"]}: median beta {r["merge_beta_median_finite"]:.4g}, rate '
                f'{r["merge_rate_bits_median_finite"]:.4f} bits, TV reading {r["merge_beta_tv_median_finite"]:.4g}; '
                f'delta I_TY type {float(r["delta_I_TY_type_bits"]):.5f} bits')
    if drows:
        write_csv(out / 'ib_distinctions.csv', drows)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('selftest', 'beliefs', 'run', 'jointsize', 'summary'), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-traj', type=int, default=2000)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--k', type=int, default=1)
    ap.add_argument('--relevance', choices=('joint', 'perstep'), default='joint')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = {'run': f'ib_log_k{a.k}_{a.relevance}.txt',
            'jointsize': f'ib_log_jointsize_k{a.k}.txt'}.get(a.part, f'ib_log_{a.part}.txt')
    fh = open(out / name, 'w')

    def log(msg, flush=True):
        print(msg, flush=True)
        fh.write(msg + '\n')
        fh.flush()

    log(f'ib_merge.py --part {a.part} ({time.strftime("%Y-%m-%d %H:%M:%S")}); args {vars(a)}')
    t0 = time.time()
    if a.part == 'selftest':
        ok, _ = selftest(log)
        log(f'selftest {"PASSED" if ok else "FAILED"}')
        if not ok:
            sys.exit(1)
    elif a.part == 'beliefs':
        part_beliefs(a, log)
    elif a.part == 'run':
        part_run(a, log)
    elif a.part == 'jointsize':
        part_jointsize(a, log)
    else:
        part_summary(a, log)
    log(f'done in {time.time() - t0:.0f} s; max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB')
    fh.close()


if __name__ == '__main__':
    main()
