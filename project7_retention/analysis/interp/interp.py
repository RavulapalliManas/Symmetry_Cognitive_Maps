#!/usr/bin/env python3
"""Open-ended interpretability of the trained predictive RNNs (exploratory; parent task 22 Nov 2026, owner request
~18:15 UTC). CPU only. Outputs under results/project7/interp_20261122/. Nothing here is registered.

Network: h_t = relu(LN(W_in x_t + W h_{t-1}) + b) with LN(z) = (z - mean z) / (std z + 1e-4) (thetaRNN
LayerNormRNNCellEager), x_t = [obs_t, act_t], prediction sigmoid(W_out h_t). The forward here is re-implemented step by
step so the input currents are visible, and is checked against core._forward_main_trajectory (fwd_check).

Labels (all from the world and the Bayes oracle on the same held-out paths as latch.py, paths 0..n):
  group   the latent's base partition (states identical except for the latent: pose), compact index over groups that
          hold >= 2 latent classes ("multi").
  class   the latent's true label. Fit steps: multi & oracle bound >= 0.99 & lag_discriminating >= 0 (latch fit rule).
  lag     lag_discriminating (steps since the last observation that discriminated the latent), binned by BINS.

Quantities (one network):
  Q        latent subspace: top singular vectors (90% energy, k <= 16) of within-group residual class means of h over
           fit steps (latch.subspace_K, min 20 states per group-class).
  P        pose subspace: top PCs (90% energy, k <= 40) of the centred group means of h over all steps.
  shares   current decomposition (CURBD-like): the pre-normalisation drive z = W h_{t-1} + W_in,obs obs_t + W_in,act act_t
           is split by source; for the latent the within-group class difference of each source's (unit-centred) current,
           and for the pose the centred group means, each projected on the total: share_src = <D_src, D_tot> / |D_tot|^2
           (the shares sum to 1), per lag bin, in the full space and inside Q (latent) or P (pose).
  station  cross-lag similarity of the latent code: cosine between matched (group, class) residual rows at lag bins
           b1, b2, divided by the split-half (even/odd path) cosine at each bin (noise ceiling).
  seq      sequentiality of the latent code (Harvey 2012 / Rajan 2016 style): per unit, latent energy per lag bin
           normalised by the bin's total; peak-bin entropy (normalised) and ridge-to-background ratio.
  schur    real Schur form of W and of the mean trajectory Jacobian: |strictly upper part|_F / |block diagonal|_F,
           Henrici departure from normality.
  dark     autonomous dynamics with obs = 0 and act = data-mean action: separation of latent-class pairs along Q over
           1,000 steps (attractor memory) and fixed points polished by L-BFGS on q(h) = |F(h) - h|^2 / 2.
  offline  resting-state runs (h0 ~ U(0, init_sigma)) with obs = 0 and act = 0, with hidden noise 0, 0.03 (training
           noise_std) or 0.1, and an "imagination" run (obs = 0, real actions): pose decoded by nearest group centroid
           (cosine), latent by a logistic decoder on h; pose-step adjacency in the world graph against a shuffle.
  ablate   readout mean-ablation of Q against variance-sampled random subspaces of equal dimension; and the same
           projection applied at every step of the dynamics (dynamic ablation).
  units    latent and pose energy concentration over units, participation ratio, fraction active, lifetime sparsity.

Peak memory (stage network, n paths = 300, H = 500): per-(group, class, bin) sums for h (2 halves) and 3 currents,
G_multi x K x 10 bins x H x 8 B: Y3 (517 x 4) 83 MB each, 415 MB total; per-(group, bin) pose sums for 4 sources
(G x 10 x H x 8 B, <= 80 MB); one chunk of 25 paths of h and currents 25 x 200 x 500 x 4 B x 4 = 40 MB; readout samples
20,000 x (500 + 2 x 150) x 4 B = 64 MB; oracle chunk 25 x 200 x N x 8 B x 3 (N <= 2,100) = 250 MB; torch ~350 MB.
Bound about 1.3 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '4'

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

BINS = np.array([0, 1, 2, 3, 5, 9, 17, 33, 65])        # left edges; last bin is [65, inf); index NB = lag < 0
NB = len(BINS)
BOUND_MIN, ENERGY, KQ_MAX, KP_MAX = 0.99, 0.90, 16, 40
SRC = ('rec', 'obs', 'act')


def lag_bin(lag):
    lag = np.asarray(lag)
    b = np.searchsorted(BINS, lag, side='right') - 1
    return np.where(lag < 0, NB, b)


# ================================================================ pure metric functions (tested on planted cases)
def top_subspace(D, energy=ENERGY, k_max=KQ_MAX):
    """(H, k) top left singular vectors of D (H, m) reaching `energy` of the squared singular values, k <= k_max."""
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    if not np.any(s > 0):
        return U[:, :0]
    cum = np.cumsum(s ** 2) / (s ** 2).sum()
    k = int(min(k_max, np.searchsorted(cum, energy) + 1, len(s)))
    return U[:, :k]


def residual_rows(sums, counts, min_n):
    """Within-group residual class means. sums (G, K, H), counts (G, K). Returns rows (m, H) and their (g, c) index
    (m, 2) for groups with >= 2 classes of >= min_n states (each row = class mean minus the mean of the group's
    eligible class means)."""
    rows, idx = [], []
    for g in range(sums.shape[0]):
        ok = np.flatnonzero(counts[g] >= min_n)
        if len(ok) < 2:
            continue
        m = sums[g, ok] / counts[g, ok][:, None]
        rows.append(m - m.mean(0))
        idx += [(g, c) for c in ok]
    if not rows:
        return np.zeros((0, sums.shape[2])), np.zeros((0, 2), int)
    return np.concatenate(rows), np.asarray(idx, int)


def additive_shares(parts, total):
    """{src: <part, total> / |total|^2} over arrays of equal shape (the shares of an additive decomposition sum to 1)."""
    t2 = float((total * total).sum())
    return {k: (float((v * total).sum()) / t2 if t2 > 0 else np.nan) for k, v in parts.items()}


def matched_cosine(R1, I1, R2, I2):
    """Cosine between the rows of two residual sets matched on their (g, c) index: sum <r1, r2> / sqrt(sum|r1|^2
    sum|r2|^2) over common indices; NaN when none is common."""
    k1 = {tuple(i): n for n, i in enumerate(I1)}
    pairs = [(k1[tuple(i)], n) for n, i in enumerate(I2) if tuple(i) in k1]
    if not pairs:
        return np.nan, 0
    a, b = R1[[p for p, _ in pairs]], R2[[q for _, q in pairs]]
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return (float((a * b).sum() / den) if den > 0 else np.nan), len(pairs)


def sequentiality(E):
    """E (H, B): non-negative energy per unit and bin. Each bin normalised to sum 1 over units; units kept that hold
    90% of the pooled normalised energy. Returns (peak-bin entropy / log B, mean ridge-to-background ratio
    e[peak] / mean e[other bins], n units)."""
    E = np.asarray(E, float)
    tot = E.sum(0)
    ok = tot > 0
    E = E[:, ok] / tot[ok]
    B = E.shape[1]
    if B < 2:
        return np.nan, np.nan, 0
    u = E.sum(1)
    order = np.argsort(u)[::-1]
    keep = order[:np.searchsorted(np.cumsum(u[order]) / u.sum(), 0.9) + 1]
    Ek = E[keep]
    pk = Ek.argmax(1)
    p = np.bincount(pk, minlength=B) / len(pk)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(B))
    peak = Ek[np.arange(len(keep)), pk]
    other = (Ek.sum(1) - peak) / (B - 1)
    ridge = float(np.mean(peak / np.maximum(other, 1e-30)))
    return ent, ridge, int(len(keep))


def schur_nonnormality(W):
    """(|N|_F / |D|_F, Henrici departure / |W|_F) with W = Z (D + N) Z^T the real Schur form, D the 1x1 and 2x2
    diagonal blocks and N the strictly block-upper part."""
    from scipy.linalg import schur
    T, _ = schur(np.asarray(W, float), output='real')
    n = len(T)
    D = np.zeros_like(T)
    i = 0
    while i < n:
        if i + 1 < n and abs(T[i + 1, i]) > 1e-12:
            D[i:i + 2, i:i + 2] = T[i:i + 2, i:i + 2]
            i += 2
        else:
            D[i, i] = T[i, i]
            i += 1
    N = T - D
    ev = np.linalg.eigvals(W)
    fro2 = float((np.asarray(W) ** 2).sum())
    henrici = np.sqrt(max(fro2 - float((np.abs(ev) ** 2).sum()), 0.0)) / np.sqrt(fro2)
    dn = np.linalg.norm(D)
    return (float(np.linalg.norm(N) / dn) if dn > 0 else np.inf), float(henrici)


def eff_rank(M):
    """Participation ratio of the squared singular values: (sum s^2)^2 / sum s^4."""
    s2 = np.linalg.svd(np.asarray(M, float), compute_uv=False) ** 2
    return float(s2.sum() ** 2 / (s2 ** 2).sum()) if s2.sum() > 0 else 0.0


def subspace_overlap(A, B):
    """|A^T B|_F^2 / min(kA, kB) for orthonormal columns: 1 when one subspace contains the other, kB/H for random."""
    if A.shape[1] == 0 or B.shape[1] == 0:
        return np.nan
    return float(((A.T @ B) ** 2).sum() / min(A.shape[1], B.shape[1]))


def participation_ratio(C):
    ev = np.clip(np.linalg.eigvalsh(np.asarray(C, float)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if ev.sum() > 0 else 0.0


def concentration(u):
    """For non-negative per-unit energies u: (n units holding 50%, n holding 90%, participation ratio / len)."""
    u = np.sort(np.asarray(u, float))[::-1]
    c = np.cumsum(u) / u.sum()
    return int(np.searchsorted(c, 0.5) + 1), int(np.searchsorted(c, 0.9) + 1), float(u.sum() ** 2 / (u ** 2).sum() / len(u))


def mean_cca(X, Y, k=None):
    """Mean canonical correlation between X (n, p) and Y (n, q) after centring (top k pairs; all when None)."""
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    qx, _ = np.linalg.qr(X)
    qy, _ = np.linalg.qr(Y)
    s = np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), 0, 1)
    return float(s[:k].mean() if k else s.mean())


def pca_reduce(X, k):
    X = X - X.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T


def adjacency_rate(seq, adj):
    """Fraction of consecutive decoded changes g_t != g_{t+1} with adj[g_t, g_{t+1}] (adj: bool (G, G) sparse or dense)."""
    seq = np.asarray(seq)
    a, b = seq[:-1], seq[1:]
    ch = a != b
    if not ch.any():
        return np.nan, 0
    hits = np.asarray(adj[a[ch], b[ch]]).ravel().astype(bool)
    return float(hits.mean()), int(ch.sum())


def find_fixed_points(F, H0, n_iter=1000, polish=200, tol=1e-6):
    """Relax h <- F(h) for n_iter steps from rows H0 (torch, (m, H)), then polish by L-BFGS on q(h) = |F(h) - h|^2 / 2
    per start. Returns (relaxed endpoints, polished points, q before polish, q after polish), numpy."""
    import torch
    h = H0.clone()
    with torch.no_grad():
        for _ in range(n_iter):
            h = F(h)
        q0 = 0.5 * ((F(h) - h) ** 2).sum(1)
    hp = h.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([hp], lr=0.5, max_iter=polish, tolerance_grad=1e-12, tolerance_change=1e-14,
                            line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        q = 0.5 * ((F(hp) - hp) ** 2).sum()
        q.backward()
        return q
    opt.step(closure)
    with torch.no_grad():
        q1 = 0.5 * ((F(hp) - hp) ** 2).sum(1)
    return h.numpy(), hp.detach().numpy(), q0.numpy(), q1.numpy()


def jacobian_eigs(F, h):
    """Eigenvalues of dF/dh at h (torch (H,)), sorted by modulus (descending), and the eigenvectors."""
    import torch
    J = torch.func.jacrev(lambda x: F(x[None])[0])(h).double().numpy()
    ev, V = np.linalg.eig(J)
    o = np.argsort(-np.abs(ev))
    return ev[o], V[:, o], J


def dedupe(P, tol):
    """Indices of representatives of rows of P closer than tol (Euclidean), greedy."""
    reps = []
    for i, p in enumerate(P):
        if all(np.linalg.norm(p - P[j]) > tol for j in reps):
            reps.append(i)
    return reps


# ================================================================ repo wiring
def world_of(tag):
    from project7_retention.analysis.weights import latch as lt, m6_ideal
    if tag.startswith('matched_'):
        return m6_ideal.m6_world(tag)
    return lt.world_of(tag)


def load_core(tag, ck):
    from project7_retention.analysis.weights import latch as lt
    if tag.startswith('matched_'):
        from project7_retention.analysis import symmetry_part1 as sp
        rd, step = Path(ck).parent, Path(ck).stem.split('_', 1)[1]
        core, cfg = sp.load_network(rd, step)
        return core, int(cfg['seed']), float(core.rnn.hidden_init_sigma)
    return lt.load(tag, ck)


def cell_params(core):
    import torch
    c = core.rnn.cell
    return (c.weight_ih.detach().to(torch.float64), c.weight_hh.detach().to(torch.float64), c.bias.detach().to(torch.float64),
            core.outlayer[0].weight.detach().to(torch.float64))


def make_step(Win, W, b):
    def F(x, h, noise=None):
        z = x @ Win.T + h @ W.T
        z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True, unbiased=False) + 1e-4)
        z = z + b
        if noise is not None:
            z = z + noise
        return z.clamp_min(0)
    return F


def forward_currents(Win, W, b, X, h0, obs_dim, project=None, mu=None):
    """Step-by-step forward. X (m, T, D) float64 torch. Returns h (m, T, H) and the unit-centred currents rec, obs,
    act (m, T, H) (float32 numpy). project: optional (H, k) basis whose deviations from mu are removed at every step."""
    import torch
    m, T, _ = X.shape
    F = make_step(Win, W, b)
    h = h0
    Hs, cur = [], {k: [] for k in SRC}
    for t in range(T):
        x = X[:, t]
        if project is not None:
            h = h - (h - mu) @ project @ project.T
        rec = h @ W.T
        ob = x[:, :obs_dim] @ Win[:, :obs_dim].T
        ac = x[:, obs_dim:] @ Win[:, obs_dim:].T
        h = F(x, h)
        Hs.append(h)
        for k, v in (('rec', rec), ('obs', ob), ('act', ac)):
            cur[k].append(v - v.mean(-1, keepdim=True))
    with torch.no_grad():
        Hn = torch.stack(Hs, 1).float().numpy()
        cn = {k: torch.stack(v, 1).float().numpy() for k, v in cur.items()}
    return Hn, cn


def oracle_labels(tag, n, chunk, out):
    """Per world, once: states (n, T1), latent label/base arrays, lag_discriminating and bound (n, T1)."""
    f = out / 'oracle' / f'{tag}_n{n}.npz'
    if f.exists():
        return dict(np.load(f))
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    tw, w, latent, lay, exp = world_of(tag)
    probs = RandomWalk().p[:w.A]
    L = w.latents[latent]
    S_all, lag_all, bd_all = [], [], []
    for lo in range(0, n, chunk):
        m = min(chunk, n - lo)
        st, obs, _, _ = lt.inputs(w, lay, lo, m)
        S = st[:, :lt.T1].astype(np.int64)
        res = oracle.run(w, probs, S, obs, latents=[latent], ks=(1,))[latent]
        S_all.append(S)
        lag_all.append(res['lag_discriminating'][:, :lt.T1].astype(np.int32))
        bd_all.append(res['bound'][:, :lt.T1].astype(np.float32))
        del res
    d = dict(S=np.concatenate(S_all), lag=np.concatenate(lag_all), bound=np.concatenate(bd_all),
             label=L.label.astype(np.int64), base=L.base.astype(np.int64))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **d)
    os.replace(tmp, f)
    return d


def group_adjacency(w, base):
    """bool (G, G) dense: some action moves a state of group g to a state of group g'."""
    import scipy.sparse as sp
    G = int(base.max()) + 1
    Bm = sp.csr_matrix((np.ones(len(base)), (np.arange(len(base)), base)), shape=(len(base), G))
    A = None
    for Ta in w.transition:
        M = Bm.T @ sp.csr_matrix(Ta) @ Bm
        A = M if A is None else A + M
    A = (A > 0).toarray()
    np.fill_diagonal(A, False)
    return A


# ================================================================ stage network
def stage_network(a):
    import torch
    torch.set_num_threads(4)
    from project7_retention.analysis.weights import latch as lt
    out = Path(a.out)
    t0 = time.time()
    tw, w, latent, lay, exp = world_of(a.tag)
    core, seed, init_sigma = load_core(a.tag, a.checkpoint)
    step_name = Path(a.checkpoint).stem.split('_', 1)[1]
    fo = out / 'net' / f'{a.tag}_s{seed}_c{step_name}.json'
    if fo.exists():
        raise FileExistsError(fo)
    fo.parent.mkdir(parents=True, exist_ok=True)
    orc = oracle_labels(a.tag, a.paths, a.chunk, out)
    label, base = orc['label'], orc['base']
    multi = lt.multi_class(label, base)
    gm = np.unique(base[multi])
    gidx = -np.ones(int(base.max()) + 1, int)
    gidx[gm] = np.arange(len(gm))
    G, Gall, K = len(gm), int(base.max()) + 1, int(label.max()) + 1
    Win, W, b, Wout = cell_params(core)
    H, obs_dim = W.shape[0], lay.obs_dim
    F = make_step(Win, W, b)
    gen = torch.Generator().manual_seed(seed + 7)
    doc = dict(tag=a.tag, seed=seed, step=step_name, checkpoint=a.checkpoint, H=H, K=K, n_groups_multi=G, n_paths=a.paths,
               host=os.uname().nodename, torch=torch.__version__)

    # ---------------- pass 1: accumulate
    lat = {s: np.zeros((2 if s == 'h' else 1, G, K, NB + 1, H), np.float32) for s in ('h',) + SRC}
    lat_n = np.zeros((2, G, K, NB + 1))
    pos = {s: np.zeros((Gall, NB + 1, H), np.float32) for s in ('h',) + SRC}
    pos_n = np.zeros((Gall, NB + 1))
    hsum, hh, act_frac, n_tot = np.zeros(H), np.zeros((H, H)), np.zeros(H), 0
    hsq = np.zeros(H)
    samp_h, samp_y0, samp_y1, samp_fit, samp_lag, samp_g, samp_c = [], [], [], [], [], [], []
    samp_hp, samp_x, samp_as = [], [], []
    xa_all = []
    rng = np.random.default_rng([seed, 0x1E7])
    fwd_check = None
    for lo in range(0, a.paths, a.chunk):
        m = min(a.chunk, a.paths - lo)
        st, _, xo, xa = lt.inputs(w, lay, lo, m)
        X = torch.from_numpy(np.concatenate([xo, xa], 2)).double()
        h0 = (torch.rand(m, H, generator=gen) * init_sigma).double()
        Hn, cn = forward_currents(Win, W, b, X, h0, obs_dim)
        if fwd_check is None:
            with torch.no_grad():
                ref = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0.float())
            fwd_check = float(np.abs(ref.numpy() - Hn).max())
        xa_all.append(xa.reshape(-1, xa.shape[-1]).mean(0))
        S = orc['S'][lo:lo + m]
        lagv, bd = orc['lag'][lo:lo + m], orc['bound'][lo:lo + m]
        T = min(Hn.shape[1], S.shape[1])
        Hn, S, lagv, bd = Hn[:, :T], S[:, :T], lagv[:, :T], bd[:, :T]
        cn = {k: v[:, :T] for k, v in cn.items()}
        half = (np.arange(lo, lo + m) % 2)[:, None] * np.ones((1, T), int)
        bins = lag_bin(lagv)
        fit = multi[S] & (bd >= BOUND_MIN) & (lagv >= 0)
        i, t = np.nonzero(fit)
        g, c, bb, hf = gidx[base[S[i, t]]], label[S[i, t]], bins[i, t], half[i, t]
        np.add.at(lat['h'], (hf, g, c, bb), Hn[i, t])
        for s in SRC:
            np.add.at(lat[s], (0, g, c, bb), cn[s][i, t])
        np.add.at(lat_n, (hf, g, c, bb), 1)
        gp = base[S]
        np.add.at(pos['h'], (gp.ravel(), bins.ravel()), Hn.reshape(-1, H))
        for s in SRC:
            np.add.at(pos[s], (gp.ravel(), bins.ravel()), cn[s].reshape(-1, H))
        np.add.at(pos_n, (gp.ravel(), bins.ravel()), 1)
        flat = Hn.reshape(-1, H).astype(np.float64)
        hsum += flat.sum(0); hsq += (flat ** 2).sum(0); hh += flat.T @ flat; act_frac += (flat > 0).sum(0); n_tot += len(flat)
        # readout samples (all steps, flagged fit), next-step targets
        pick = rng.random((m, T - 7)) < a.sample_frac
        ii, tt = np.nonzero(pick)
        tt = tt + 1                                     # 1 <= t <= T - 7: h_{t-1} and a 5-step rollout exist
        fw = tt[:, None] + np.arange(5)[None]
        samp_h.append(Hn[ii, tt]); samp_y0.append(xo[ii[:, None], fw]); samp_y1.append(xo[ii[:, None], fw + 1])
        samp_as.append(xa[ii[:, None], tt[:, None] + np.arange(6)[None]])
        samp_hp.append(Hn[ii, tt - 1]); samp_x.append(X[ii, tt].float().numpy())
        samp_fit.append(fit[ii, tt]); samp_lag.append(lagv[ii, tt]); samp_g.append(base[S[ii, tt]]); samp_c.append(label[S[ii, tt]])
        del Hn, cn, flat, X
        import gc
        gc.collect()
    doc['fwd_check_maxabs'] = fwd_check
    act_mean = np.mean(xa_all, 0)
    mu_h = hsum / n_tot
    C = hh / n_tot - np.outer(mu_h, mu_h)
    doc['units'] = dict(pr_dim=participation_ratio(C), frac_active=float((act_frac / n_tot).mean()),
                        lifetime_sparsity=float(np.nanmean(1 - (hsum / n_tot) ** 2 / np.maximum(hsq / n_tot, 1e-30))))

    # ---------------- subspaces
    lat_all = lat['h'].sum(0)                       # (G, K, NB+1, H)
    n_all = lat_n.sum(0)
    R, I = residual_rows(lat_all[:, :, :NB].sum(2), n_all[:, :, :NB].sum(2), 20)
    if len(R) == 0:
        doc['error'] = 'no group with two classes of >= 20 fit states'
        Q = np.zeros((H, 0))
    else:
        Q = top_subspace(R.T, ENERGY, KQ_MAX)
    pm_n = pos_n.sum(1)
    okg = pm_n >= 20
    PM = pos['h'].sum(1)[okg] / pm_n[okg][:, None]
    PMc = PM - PM.mean(0)
    P = top_subspace(PMc.T, ENERGY, KP_MAX)
    doc['subspaces'] = dict(kQ=int(Q.shape[1]), kP=int(P.shape[1]), n_latent_rows=int(len(R)), n_pose_groups=int(okg.sum()),
                            overlap_Q_in_P=subspace_overlap(Q, P), overlap_random_expect=float(P.shape[1] / H),
                            var_frac_Q=float(np.trace(Q.T @ C @ Q) / np.trace(C)) if Q.shape[1] else np.nan,
                            var_frac_P=float(np.trace(P.T @ C @ P) / np.trace(C)),
                            latent_energy_frac_in_P=float(((R @ P) ** 2).sum() / (R ** 2).sum()) if len(R) else np.nan)
    # latent geometry: fixed axis vs gain vs group-specific
    if len(R):
        cons, gain = [], []
        for cc in np.unique(I[:, 1]):
            rows = R[I[:, 1] == cc]
            if len(rows) >= 2:
                nr = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-30)
                Mx = nr @ nr.T
                cons.append(float((Mx.sum() - len(nr)) / (len(nr) * (len(nr) - 1))))
        for (gg, cc), r in zip(I, R):
            gmean = lat_all[gg, :, :NB].sum((0, 1)) / max(n_all[gg, :, :NB].sum(), 1)
            gain.append(float(abs(r @ gmean) / max(np.linalg.norm(r) * np.linalg.norm(gmean), 1e-30)))
        doc['latent_geometry'] = dict(cross_group_cos_same_class=float(np.mean(cons)) if cons else np.nan,
                                      abs_cos_with_group_mean_median=float(np.median(gain)))
    # unit concentration
    if len(R):
        ul = (R ** 2).sum(0)
        up = (PMc ** 2).sum(0)
        n50, n90, prl = concentration(ul)
        p50, p90, prp = concentration(up)
        from scipy.stats import spearmanr
        doc['units'] |= dict(latent_n50=n50, latent_n90=n90, latent_pr_frac=prl, pose_n50=p50, pose_n90=p90, pose_pr_frac=prp,
                             spearman_latent_vs_pose_energy=float(spearmanr(ul, up)[0]))

    # ---------------- per lag bin: latent signal, shares, stationarity, sequentiality
    per_bin = []
    rows_by_bin, idx_by_bin, Eunit = {}, {}, []
    for bi in range(NB):
        Rb, Ib = residual_rows(lat_all[:, :, bi], n_all[:, :, bi], a.min_bin)
        rec = dict(bin=int(BINS[bi]), n_rows=int(len(Rb)))
        if len(Rb):
            rows_by_bin[bi], idx_by_bin[bi] = Rb, Ib
            parts = {}
            for s in SRC:
                Rs, Is = residual_rows(lat[s][0, :, :, bi], n_all[:, :, bi], a.min_bin)
                parts[s] = Rs
            tot = sum(parts.values())
            rec['latent_energy_h'] = float((Rb ** 2).sum(1).mean())
            rec['latent_energy_h_inQ'] = float(((Rb @ Q) ** 2).sum(1).mean()) if Q.shape[1] else np.nan
            rec['latent_share_full'] = additive_shares(parts, tot)
            if Q.shape[1]:
                rec['latent_share_inQ'] = additive_shares({k: v @ Q for k, v in parts.items()}, tot @ Q)
            rec['latent_current_norm'] = {k: float(np.sqrt((v ** 2).sum(1).mean())) for k, v in parts.items()}
            # split-half reliability
            R0, I0 = residual_rows(lat['h'][0, :, :, bi], lat_n[0, :, :, bi], max(2, a.min_bin // 2))
            R1, I1 = residual_rows(lat['h'][1, :, :, bi], lat_n[1, :, :, bi], max(2, a.min_bin // 2))
            rec['split_half_cos'], rec['split_half_rows'] = matched_cosine(R0, I0, R1, I1)
            e = np.zeros(H)
            e += (Rb ** 2).sum(0) / len(Rb)
            Eunit.append(e)
        # pose shares in this bin
        pn = pos_n[:, bi]
        ok = pn >= a.min_bin
        if ok.sum() >= 3:
            parts = {}
            for s in SRC:
                Ms = pos[s][ok, bi] / pn[ok][:, None]
                parts[s] = Ms - Ms.mean(0)
            tot = sum(parts.values())
            rec['pose_share_full'] = additive_shares(parts, tot)
            rec['pose_share_inP'] = additive_shares({k: v @ P for k, v in parts.items()}, tot @ P)
            rec['pose_groups'] = int(ok.sum())
        per_bin.append(rec)
    # lag < 0 bin (never cued) pose shares
    doc['per_bin'] = per_bin
    keys = sorted(rows_by_bin)
    Mst = np.full((len(keys), len(keys)), np.nan)
    Mraw = np.full((len(keys), len(keys)), np.nan)
    shc = {bi: next(r['split_half_cos'] for r in per_bin if r['bin'] == BINS[bi]) for bi in keys}
    for i1, b1 in enumerate(keys):
        for i2, b2 in enumerate(keys):
            cs, _ = matched_cosine(rows_by_bin[b1], idx_by_bin[b1], rows_by_bin[b2], idx_by_bin[b2])
            Mraw[i1, i2] = cs
            den = np.sqrt(max(shc[b1], 0) * max(shc[b2], 0)) if np.isfinite(shc[b1]) and np.isfinite(shc[b2]) else np.nan
            Mst[i1, i2] = cs / den if den and den > 0 else np.nan
    doc['stationarity'] = dict(bins=[int(BINS[k]) for k in keys], ceiling_normalised_cos=Mst.tolist(), raw_cos=Mraw.tolist(),
                               raw_split_half=[shc[k] for k in keys])
    if len(Eunit) >= 2:
        ent, ridge, nu = sequentiality(np.stack(Eunit, 1))
        doc['sequentiality'] = dict(peak_entropy=ent, ridge_to_background=ridge, n_units=nu, n_bins=len(Eunit))

    # ---------------- connectivity
    Wn = W.numpy()
    nn_ratio, henrici = schur_nonnormality(Wn)
    ev = np.linalg.eigvals(Wn)
    doc['connectivity'] = dict(schur_offdiag_over_diag=nn_ratio, henrici=henrici, spectral_radius=float(np.abs(ev).max()),
                               n_eig_abs_gt1=int((np.abs(ev) > 1).sum()), eff_rank_W=eff_rank(Wn),
                               W_out_Q_enrichment=float((np.linalg.norm(Wout.numpy() @ Q) ** 2 / max(Q.shape[1], 1))
                                                        / (np.linalg.norm(Wout.numpy()) ** 2 / H)) if Q.shape[1] else np.nan)
    if a.init_checkpoint:
        core0, _, _ = load_core(a.tag, a.init_checkpoint)
        Win0, W0, b0, Wout0 = cell_params(core0)
        dW = Wn - W0.numpy()
        U, s, Vt = np.linalg.svd(dW)
        k5 = 5
        doc['connectivity'] |= dict(rel_change_W=float(np.linalg.norm(dW) / np.linalg.norm(W0.numpy())),
                                    rel_change_Win=float(np.linalg.norm(Win.numpy() - Win0.numpy()) / np.linalg.norm(Win0.numpy())),
                                    eff_rank_dW=eff_rank(dW),
                                    dW_top5_left_overlap_Q=subspace_overlap(U[:, :k5], Q) if Q.shape[1] else np.nan,
                                    dW_top5_right_overlap_Q=subspace_overlap(Vt[:k5].T, Q) if Q.shape[1] else np.nan,
                                    dW_top5_left_overlap_P=subspace_overlap(U[:, :k5], P),
                                    dW_sv_top10=(s[:10] / np.linalg.norm(dW)).tolist())
        nn0, he0 = schur_nonnormality(dW)
        doc['connectivity'] |= dict(schur_offdiag_over_diag_dW=nn0, henrici_dW=he0)

    # ---------------- mean trajectory Jacobian (fit steps, 200 samples)
    sh = np.concatenate(samp_h); sfit = np.concatenate(samp_fit)
    sy0, sy1 = np.concatenate(samp_y0), np.concatenate(samp_y1)
    slag, sg, sc = np.concatenate(samp_lag), np.concatenate(samp_g), np.concatenate(samp_c)
    xmean = torch.from_numpy(np.concatenate([np.zeros(obs_dim), act_mean])).double()

    # ---------------- ablation of the rollout predictions (horizons 1..5 from anchor h_t, zero view, real actions;
    # cg.rollout / pRNN_th._rollout_from_anchors), target obs_{t+j} (offset 1) or obs_{t+j-1} (offset 0), whichever fits
    mu_t = torch.from_numpy(mu_h)
    Wo = Wout.numpy()
    sas = np.concatenate(samp_as)
    mask = np.ones(Wo.shape[0], bool) if lay.loss_mask is None else np.asarray(lay.loss_mask, bool)

    def roll_pred(H0, As):
        h = torch.from_numpy(np.asarray(H0, np.float64))
        A_ = torch.from_numpy(np.asarray(As, np.float64))
        out = []
        with torch.no_grad():
            for j in range(1, 6):
                x = torch.cat([torch.zeros(len(h), obs_dim, dtype=torch.float64), A_[:, j]], 1)
                h = F(x, h)
                out.append(torch.sigmoid(h @ Wout.T).numpy())
        return np.stack(out, 1)                         # (m, 5, D)

    def mse(H0, As, Y):
        return float(((roll_pred(H0, As) - Y)[..., mask] ** 2).mean())
    off = {0: mse(sh[:3000], sas[:3000], sy0[:3000]), 1: mse(sh[:3000], sas[:3000], sy1[:3000])}
    d_best = min(off, key=off.get)
    y = sy1 if d_best == 1 else sy0
    sel = sfit & (slag >= 1)
    kq = Q.shape[1]
    ab = dict(rollout_mse_offset0=off[0], rollout_mse_offset1=off[1], target_offset=d_best, n_samples=int(len(sh)),
              n_hold_steps=int(sel.sum()))
    if kq and sel.sum() > 50:
        Hs, As_, ys = sh[sel].astype(np.float64), sas[sel], y[sel]
        base_l = mse(Hs, As_, ys)
        abl = lambda B: mse(Hs - (Hs - mu_h) @ B @ B.T, As_, ys) - base_l  # noqa: E731
        varf = lambda B: float(np.trace(B.T @ C @ B) / np.trace(C))  # noqa: E731
        rnd, rv = [], []
        for r in range(a.n_random):
            idx = rng.choice(len(sh), size=kq, replace=False)
            Br, _ = np.linalg.qr((sh[idx] - mu_h).T)
            rnd.append(abl(Br)); rv.append(varf(Br))
        ab |= dict(base_mse_hold=base_l, dmse_Q=abl(Q), var_frac_Q=varf(Q), dmse_random=[float(np.median(rnd)), float(np.min(rnd)),
                   float(np.max(rnd))], var_frac_random_median=float(np.median(rv)), frac_random_ge_Q=float(np.mean(np.array(rnd) >= abl(Q))),
                   dmse_P=abl(P), var_frac_P=varf(P))
        # dynamic ablation: the projection applied at every step of the main trajectory, rollout loss at hold anchors
        st, _, xo2, xa2 = lt.inputs(w, lay, 0, a.dyn_paths)
        X2 = torch.from_numpy(np.concatenate([xo2, xa2], 2)).double()
        h0 = (torch.rand(a.dyn_paths, H, generator=torch.Generator().manual_seed(seed + 11)) * init_sigma).double()
        S2 = orc['S'][:a.dyn_paths]
        fitd = multi[S2] & (orc['bound'][:a.dyn_paths] >= BOUND_MIN) & (orc['lag'][:a.dyn_paths] >= 1)
        Tn = min(xo2.shape[1], fitd.shape[1]) - 6
        pi_, ti_ = np.nonzero(fitd[:, :Tn])
        Ad = xa2[pi_[:, None], ti_[:, None] + np.arange(6)[None]]
        Yd = xo2[pi_[:, None], ti_[:, None] + np.arange(5)[None] + d_best]

        def dyn_loss(B):
            Hn, _ = forward_currents(Win, W, b, X2, h0, obs_dim, project=None if B is None else torch.from_numpy(B), mu=mu_t)
            return mse(Hn[pi_, ti_].astype(np.float64), Ad, Yd)
        b0l = dyn_loss(None)
        rq = dyn_loss(Q) - b0l
        rr = []
        for r in range(a.n_random_dyn):
            idx = rng.choice(len(sh), size=kq, replace=False)
            Br, _ = np.linalg.qr((sh[idx] - mu_h).T)
            rr.append(dyn_loss(Br) - b0l)
        ab['dynamic'] = dict(base=b0l, dmse_Q=rq, dmse_random=[float(np.median(rr)), float(np.min(rr)), float(np.max(rr))],
                             n_steps=int(len(pi_)), n_paths=a.dyn_paths)
    doc['ablation'] = ab

    # readout target alignment: which output columns the latent should move
    perm = lt.class_shift(label, base)
    O = lt.predicted_O(w, lay)
    msk = multi & (perm != np.arange(len(perm)))
    dO = ((O[msk] - O[perm[msk]]) ** 2).mean(0)
    if kq:
        from scipy.stats import spearmanr
        load = ((Wo @ Q) ** 2).sum(1)
        doc['readout'] = dict(spearman_WoutQ_vs_dO=float(spearmanr(load, dO)[0]),
                              frac_dO_top10_cols_in_top10_load=float(len(set(np.argsort(-dO)[:10]) & set(np.argsort(-load)[:10])) / 10))

    # ---------------- decoders (pose nearest centroid; latent logistic on h)
    cent = PM / np.maximum(np.linalg.norm(PM, axis=1, keepdims=True), 1e-30)
    gids = np.flatnonzero(okg)

    def dec_pose(Hm):
        Hn_ = Hm / np.maximum(np.linalg.norm(Hm, axis=1, keepdims=True), 1e-30)
        cs = Hn_ @ cent.T
        j = cs.argmax(1)
        return gids[j], cs[np.arange(len(j)), j]
    pg, pc = dec_pose(sh)
    doc['decoders'] = dict(pose_acc_online=float((pg == sg).mean()), pose_cos_online_median=float(np.median(pc)),
                           pose_chance=float(1 / okg.sum()))
    from sklearn.linear_model import LogisticRegression
    fidx = np.flatnonzero(sfit)
    lat_dec = None
    if len(np.unique(sc[fidx])) >= 2 and len(fidx) > 200:
        rng.shuffle(fidx)
        tr, te = fidx[: len(fidx) * 2 // 3], fidx[len(fidx) * 2 // 3:]
        tr = tr[:6000]                                  # memory cap (amended 22 Nov 18:20 UTC)
        lat_dec = LogisticRegression(max_iter=2000, C=1.0).fit(sh[tr], sc[tr])
        doc['decoders'] |= dict(latent_acc_online_heldout=float(lat_dec.score(sh[te], sc[te])),
                                latent_chance=float(np.bincount(sc[te]).max() / len(te)))
    adj = group_adjacency(w, base)
    # online reference on consecutive steps (20 paths): true pose sequence and decoded pose sequence
    st3, _, xo3, xa3 = lt.inputs(w, lay, 0, 20)
    X3 = torch.from_numpy(np.concatenate([xo3, xa3], 2)).double()
    H3, _ = forward_currents(Win, W, b, X3, (torch.rand(20, H, generator=torch.Generator().manual_seed(seed + 5)) * init_sigma).double(), obs_dim)
    T3 = min(H3.shape[1], orc['S'].shape[1])
    tr_ad, dec_ad, dec_ch = [], [], []
    for pth in range(20):
        gt = base[orc['S'][pth, :T3]]
        tr_ad.append(adjacency_rate(gt, adj)[0])
        dg, _ = dec_pose(H3[pth, :T3].astype(np.float64))
        dec_ad.append(adjacency_rate(dg, adj)[0]); dec_ch.append(float((dg[1:] != dg[:-1]).mean()))
    doc['decoders'] |= dict(pose_adjacency_true_seq=float(np.nanmean(tr_ad)), pose_adjacency_online_decoded=float(np.nanmean(dec_ad)),
                            pose_change_rate_online_decoded=float(np.mean(dec_ch)))

    # ---------------- dark dynamics: latent-pair separation and fixed points
    Fdark = lambda h: F(xmean[None].expand(len(h), -1), h)  # noqa: E731
    # pairs: same group, two classes, both fit steps (from the samples)
    pairs = []
    fs = np.flatnonzero(sfit)
    by = {}
    for j in fs:
        by.setdefault(int(sg[j]), {}).setdefault(int(sc[j]), []).append(j)
    for gg, dct in by.items():
        cls = sorted(dct)
        if len(cls) >= 2:
            pairs.append((dct[cls[0]][0], dct[cls[1]][0]))
        if len(pairs) >= a.n_pairs:
            break
    # control pairs: same group and same class, two different visits (separation that is not the latent)
    ctrl = []
    for gg, dct in by.items():
        for cc, js_ in dct.items():
            if len(js_) >= 2:
                ctrl.append((js_[0], js_[1]))
                break
        if len(ctrl) >= a.n_pairs:
            break
    dark = {}

    def sep_run(pp):
        ha = torch.from_numpy(sh[[p for p, _ in pp]]).double()
        hb = torch.from_numpy(sh[[q for _, q in pp]]).double()
        Qt = torch.from_numpy(Q)
        d0 = ((ha - hb) @ Qt).norm(dim=1)
        rat = {}
        with torch.no_grad():
            for tstep in range(1, 1001):
                ha, hb = Fdark(ha), Fdark(hb)
                if tstep in (1, 5, 20, 100, 1000):
                    rat[tstep] = float(np.median((((ha - hb) @ Qt).norm(dim=1) / d0).numpy()))
            spd = (Fdark(ha) - ha).norm(dim=1) / ha.norm(dim=1)
        return rat, float((spd < 1e-6).float().mean()), float(((ha - hb).norm(dim=1) > 1e-3 * ha.norm(dim=1)).float().mean())
    if pairs and kq:
        rat, conv, dist = sep_run(pairs)
        dark |= dict(pair_sep_ratio_median=rat, n_pairs=len(pairs), pairs_converged_frac=conv, endpoints_distinct_frac=dist)
    if ctrl and kq:
        rat, conv, dist = sep_run(ctrl)
        dark |= dict(ctrl_sep_ratio_median=rat, n_ctrl=len(ctrl), ctrl_converged_frac=conv, ctrl_endpoints_distinct_frac=dist)
    # fixed points from resting and online starts
    starts = [torch.rand(a.n_rest, H, generator=torch.Generator().manual_seed(seed + 13)).double() * init_sigma]
    if pairs:
        pi = np.array(pairs).ravel()[: a.n_online_starts]
        starts.append(torch.from_numpy(sh[pi]).double())
    H0 = torch.cat(starts)
    relaxed, fp, q0, q1 = find_fixed_points(Fdark, H0, n_iter=a.fp_iter, polish=a.fp_polish)
    scale = float(np.median(np.linalg.norm(fp, axis=1)))
    good = np.flatnonzero(q1 < 1e-8 * max(scale ** 2, 1e-12))
    reps = dedupe(fp[good], 1e-2 * scale) if len(good) else []
    fps = []
    for r in reps[:8]:
        hstar = fp[good[r]]
        ev_, V_, _ = jacobian_eigs(Fdark, torch.from_numpy(hstar))
        Vr = np.linalg.qr(np.real(V_[:, :5]))[0]
        rec = dict(q=float(q1[good[r]]), norm=float(np.linalg.norm(hstar)), eig_abs_top5=np.abs(ev_[:5]).tolist(),
                   n_eig_abs_gt_0p9=int((np.abs(ev_) > 0.9).sum()), slow5_overlap_Q=subspace_overlap(Vr, Q) if kq else np.nan,
                   n_basin=int(sum(np.linalg.norm(fp[good] - hstar, axis=1) < 1e-2 * scale)))
        if lat_dec is not None:
            rec['latent_proba'] = lat_dec.predict_proba(hstar[None])[0].tolist()
        rec['pose'] = int(dec_pose(hstar[None])[0][0])
        fps.append(rec)
    dark |= dict(n_starts=int(len(H0)), n_converged=int(len(good)), n_distinct_fixed_points=len(reps), fixed_points=fps,
                 q_relaxed_median=float(np.median(q0)), relaxed_speed_frac_small=float((np.sqrt(2 * q0) < 1e-6 * scale).mean()))
    doc['dark'] = dark

    # ---------------- offline runs
    off = {}
    Toff = a.off_steps
    conds = [('silent', 0.0, False), ('noise0.03', 0.03, False), ('noise0.1', 0.1, False), ('imagine', 0.0, True)]
    st_im, _, _, xa_im = lt.inputs(w, lay, a.paths, a.n_off)
    for name, sig, imagine in conds:
        g2 = torch.Generator().manual_seed(seed + 17)
        h = (torch.rand(a.n_off, H, generator=g2) * init_sigma).double()
        seqs = []
        with torch.no_grad():
            for tstep in range(Toff):
                if imagine:
                    xa_t = torch.from_numpy(xa_im[:, tstep % xa_im.shape[1]]).double()
                else:
                    xa_t = torch.zeros(a.n_off, len(act_mean), dtype=torch.float64)
                x = torch.cat([torch.zeros(a.n_off, obs_dim, dtype=torch.float64), xa_t], 1)
                nz = torch.randn(a.n_off, H, generator=g2).double() * sig if sig > 0 else None
                h = F(x, h, nz)
                seqs.append(h.float().numpy())
        Hoff = np.stack(seqs, 1)[:, a.off_burn:]              # (n, T', H)
        flat = Hoff.reshape(-1, H).astype(np.float64)
        pgo, pco = dec_pose(flat)
        pgo = pgo.reshape(Hoff.shape[:2])
        rec = dict(norm_median=float(np.median(np.linalg.norm(flat, axis=1))),
                   online_norm_median=float(np.median(np.linalg.norm(sh, axis=1))),
                   pose_cos_median=float(np.median(pco)),
                   pose_change_rate=float((pgo[:, 1:] != pgo[:, :-1]).mean()),
                   n_distinct_poses_per_run=float(np.mean([len(np.unique(r)) for r in pgo])))
        ar, nch = [], 0
        for rr in pgo:
            v, n_ = adjacency_rate(rr, adj)
            if n_:
                ar.append(v); nch += n_
        rec['pose_adjacency'] = float(np.mean(ar)) if ar else np.nan
        rec['pose_adjacency_n_changes'] = nch
        dens = adj[np.ix_(gids, gids)].mean()
        rec['pose_adjacency_shuffle'] = float(dens)
        if lat_dec is not None:
            pr = lat_dec.predict_proba(flat).reshape(Hoff.shape[0], Hoff.shape[1], -1)
            cl = pr.argmax(2)
            Kd = pr.shape[2]
            ent = -(pr * np.log(np.maximum(pr, 1e-12))).sum(2) / np.log(Kd)
            rec |= dict(latent_entropy_median=float(np.median(ent)), latent_switch_rate=float((cl[:, 1:] != cl[:, :-1]).mean()),
                        latent_dominant_frac_mean=float(np.mean([np.bincount(c, minlength=Kd).max() / len(c) for c in cl])),
                        latent_class_hist=np.bincount(cl.ravel(), minlength=Kd).tolist())
        if kq:
            rec['Q_var_frac_offline'] = float(np.var((flat - mu_h) @ Q, 0).sum() / max(np.var(flat, 0).sum(), 1e-30))
        off[name] = rec
    doc['offline'] = off
    if lat_dec is not None:
        prs = lat_dec.predict_proba(sh[sfit])
        doc['decoders']['latent_entropy_online_median'] = float(np.median(-(prs * np.log(np.maximum(prs, 1e-12))).sum(1)
                                                                         / np.log(prs.shape[1])))

    # ---------------- mean trajectory Jacobian dh_t / dh_{t-1} at real (x_t, h_{t-1}) of fit steps after the cue
    js = np.flatnonzero(sfit & (slag >= 1))[:a.n_jac]
    if len(js):
        shp, sx = np.concatenate(samp_hp), np.concatenate(samp_x)
        Jm = np.zeros((H, H))
        lead, qmov = [], []
        for j in js:
            xj = torch.from_numpy(sx[j].astype(np.float64))
            Fj = lambda h, xj=xj: F(xj[None].expand(len(h), -1), h)  # noqa: E731
            ev_, V_, J = jacobian_eigs(Fj, torch.from_numpy(shp[j].astype(np.float64)))
            Jm += J
            lead.append(float(np.abs(ev_[0])))
            if kq:
                qmov.append(float(np.linalg.norm(J @ Q) ** 2 / kq))       # mean squared gain along Q in one step
        Jm /= len(js)
        r_, he_ = schur_nonnormality(Jm)
        evj = np.linalg.eigvals(Jm)
        doc['jacobian_traj_mean'] = dict(n=int(len(js)), schur_offdiag_over_diag=r_, henrici=he_,
                                         eig_abs_top5=np.sort(np.abs(evj))[::-1][:5].tolist(),
                                         per_state_leading_abs_median=float(np.median(lead)),
                                         gain2_along_Q_median=float(np.median(qmov)) if qmov else np.nan)
    np.savez_compressed(out / 'net' / f'{a.tag}_s{seed}_c{step_name}.npz', Q=Q, P=P, mu=mu_h, act_mean=act_mean)
    doc['seconds'] = round(time.time() - t0, 1)
    doc['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    doc['script_sha256'] = _sha(__file__)
    doc['args'] = vars(a)
    with open(fo, 'x') as f:
        json.dump(_jsonable(doc), f, indent=1)
    print(json.dumps(_jsonable({k: doc[k] for k in ('tag', 'seed', 'step', 'seconds', 'peak_rss_mb', 'fwd_check_maxabs')})), flush=True)


# ================================================================ stage weights (all checkpoints of one run dir)
def stage_weights(a):
    import torch
    out = Path(a.out) / 'weights'
    out.mkdir(parents=True, exist_ok=True)
    rd = Path(a.run_dir)
    cks = sorted(rd.glob('ckpt_*.pt'), key=lambda p: (not p.stem[5:].isdigit(), int(p.stem[5:]) if p.stem[5:].isdigit() else 0))
    cks = [c for c in cks if c.stem[5:].isdigit()]
    core0, seed, _ = load_core(a.tag, str(rd / 'ckpt_0.pt'))
    _, W0, _, _ = cell_params(core0)
    W0 = W0.numpy()
    fo = out / f'{a.tag}_s{seed}.json'
    if fo.exists():
        raise FileExistsError(fo)
    Qf = None
    qn = Path(a.out) / 'net' / f'{a.tag}_s{seed}_c80000.npz'
    if qn.exists():
        Qf = np.load(qn)['Q']
    rows = []
    for ck in cks:
        core, _, _ = load_core(a.tag, str(ck))
        Win, W, b, Wout = cell_params(core)
        Wn = W.numpy()
        dW = Wn - W0
        r = dict(step=int(ck.stem[5:]), rel_change_W=float(np.linalg.norm(dW) / np.linalg.norm(W0)),
                 spectral_radius=float(np.abs(np.linalg.eigvals(Wn)).max()))
        if np.linalg.norm(dW) > 0:
            U, s, Vt = np.linalg.svd(dW)
            r |= dict(eff_rank_dW=eff_rank(dW), sv1_frac=float(s[0] ** 2 / (s ** 2).sum()))
            if Qf is not None and Qf.shape[1]:
                r |= dict(dW_top5_left_overlap_Qfinal=subspace_overlap(U[:, :5], Qf),
                          dW_top5_right_overlap_Qfinal=subspace_overlap(Vt[:5].T, Qf))
        rows.append(r)
        del core
    with open(fo, 'x') as f:
        json.dump(_jsonable(dict(tag=a.tag, seed=seed, run_dir=str(rd), rows=rows, script_sha256=_sha(__file__),
                                 host=os.uname().nodename, torch=torch.__version__)), f, indent=1)
    print(fo, len(rows), flush=True)


# ================================================================ stage universality (seeds of one world)
def stage_universality(a):
    import torch
    torch.set_num_threads(4)
    from project7_retention.analysis.weights import latch as lt
    out = Path(a.out)
    fo = out / 'universality' / f'{a.tag}_c{a.step}.json'
    if fo.exists():
        raise FileExistsError(fo)
    fo.parent.mkdir(parents=True, exist_ok=True)
    tw, w, latent, lay, exp = world_of(a.tag)
    orc = oracle_labels(a.tag, a.paths, a.chunk, out)
    n = a.n_paths_u
    st, _, xo, xa = lt.inputs(w, lay, 0, n)
    S = orc['S'][:n]
    multi = lt.multi_class(orc['label'], orc['base'])
    fit = multi[S] & (orc['bound'][:n] >= BOUND_MIN) & (orc['lag'][:n] >= 0)
    X = torch.from_numpy(np.concatenate([xo, xa], 2)).double()
    hs, Qs, names = [], [], []
    for ck in a.checkpoints:
        core, seed, init_sigma = load_core(a.tag, ck)
        Win, W, b, _ = cell_params(core)
        h0 = (torch.rand(n, W.shape[0], generator=torch.Generator().manual_seed(1234)) * init_sigma).double()
        Hn, _ = forward_currents(Win, W, b, X, h0, lay.obs_dim)
        T = min(Hn.shape[1], S.shape[1])
        hs.append(Hn[:, :T])
        stp = Path(ck).stem.split('_', 1)[1]
        z = out / 'net' / f'{a.tag}_s{seed}_c{stp}.npz'
        Qs.append(np.load(z)['Q'] if z.exists() else None)
        names.append(f's{seed}_c{stp}')
    T = min(h.shape[1] for h in hs)
    rows = []
    rng = np.random.default_rng(5)
    allsel = rng.choice(n * T, size=min(8000, n * T), replace=False)
    fitflat = np.flatnonzero(fit[:, :T].ravel())
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            Xi, Xj = hs[i].reshape(-1, hs[i].shape[2])[allsel], hs[j].reshape(-1, hs[j].shape[2])[allsel]
            r = dict(a=names[i], b=names[j], cca_pca20_mean=mean_cca(pca_reduce(Xi, 20), pca_reduce(Xj, 20)),
                     cca_pca20_top10=mean_cca(pca_reduce(Xi, 20), pca_reduce(Xj, 20), 10))
            if Qs[i] is not None and Qs[j] is not None and Qs[i].shape[1] and Qs[j].shape[1] and len(fitflat) > 100:
                fi = fitflat[:8000]
                Li = hs[i].reshape(-1, hs[i].shape[2])[fi] @ Qs[i]
                Lj = hs[j].reshape(-1, hs[j].shape[2])[fi] @ Qs[j]
                r['cca_latentQ_mean'] = mean_cca(Li, Lj)
                r['cca_latentQ_top1'] = mean_cca(Li, Lj, 1)
            rows.append(r)
    with open(fo, 'x') as f:
        json.dump(_jsonable(dict(tag=a.tag, step=a.step, names=names, rows=rows, n_paths=n, script_sha256=_sha(__file__),
                                 host=os.uname().nodename)), f, indent=1)
    print(json.dumps(_jsonable(rows)), flush=True)


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return 'inf' if np.isposinf(x) else (None if not np.isfinite(x) else float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='stage', required=True)
    for name in ('network', 'weights', 'universality', 'oracle'):
        s = sub.add_parser(name)
        s.add_argument('--tag', required=True)
        s.add_argument('--out', required=True)
        s.add_argument('--paths', type=int, default=300)
        s.add_argument('--chunk', type=int, default=10)
    sn = sub.choices['network']
    sn.add_argument('--checkpoint', required=True)
    sn.add_argument('--init-checkpoint', default=None)
    sn.add_argument('--min-bin', type=int, default=4)
    sn.add_argument('--sample-frac', type=float, default=0.33)
    sn.add_argument('--n-random', type=int, default=20)
    sn.add_argument('--n-random-dyn', type=int, default=6)
    sn.add_argument('--dyn-paths', type=int, default=40)
    sn.add_argument('--n-pairs', type=int, default=60)
    sn.add_argument('--n-rest', type=int, default=30)
    sn.add_argument('--n-online-starts', type=int, default=60)
    sn.add_argument('--fp-iter', type=int, default=1000)
    sn.add_argument('--fp-polish', type=int, default=200)
    sn.add_argument('--n-off', type=int, default=30)
    sn.add_argument('--off-steps', type=int, default=400)
    sn.add_argument('--off-burn', type=int, default=50)
    sn.add_argument('--n-jac', type=int, default=60)
    sub.choices['weights'].add_argument('--run-dir', required=True)
    su = sub.choices['universality']
    su.add_argument('--checkpoints', nargs='+', required=True)
    su.add_argument('--step', required=True)
    su.add_argument('--n-paths-u', type=int, default=100)
    a = p.parse_args(argv)
    if a.stage == 'network':
        stage_network(a)
    elif a.stage == 'weights':
        stage_weights(a)
    elif a.stage == 'universality':
        stage_universality(a)
    else:
        oracle_labels(a.tag, a.paths, a.chunk, Path(a.out))
        (Path(a.out) / 'oracle' / f'{a.tag}.DONE').touch()


if __name__ == '__main__':
    main()
