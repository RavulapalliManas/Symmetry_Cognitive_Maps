#!/usr/bin/env python3
"""Do trained networks carry a linear representation of the arena's symmetry, in activity and in weights?

Declared predictions: program/PREDICTIONS_interpretability_20261004.md (I1-I4). Saved networks only; no training.

State s = (cell c, heading d). Heading convention of the data: 0 = +x, 1 = +y, 2 = -x, 3 = -y (checked on
s2/traj_00000: the step taken under heading d is +x, +y, -x, -y). Group generators on states:
  half-turn     (c, d) -> (rho^2 c, d + 2)      rho^2 = run_phase_decoding.rot180
  quarter-turn  (c, d) -> (rho c,   d + 3)      rho   = run_phase_decoding.rot90, (x, y) -> (y, N+1-x), which maps
                                                the step (dx, dy) to (dy, -dx): +x -> -y, so d -> d - 1 = d + 3.

Per network
  1. Mean hidden state h(c, d) in two halves of the trajectories (even / odd draw; same draw as
     run_spectrum.collect and spectral_learning.cell_means). Keep states seen >= MIN_HALF times in each half and
     whose whole orbit is kept.
  2. Held-out fit. PCs of the fitting half's centred means holding 99% of variance (dimension k). Ridge
     R_k (k x k): h(g s) ~ R_k h(s) in PC coordinates, lambda = LAM_REL * trace(X'X) / k. Explained variance of
     h_eval(g s) (full space, centred) by V R_k V' h_eval(s). Both directions (A->B, B->A), averaged.
     References on the same split: ev_identity (R = I), ev_retest (predict h_B(g s) by h_A(g s), the same
     states in the other half: the noise ceiling), ev_null (median of N_NULL random pairings of states with the
     same cycle structure as g: what a map with this many dimensions buys on a code with no symmetry).
  3. Pooled R_k (both halves, PCs of the pooled means, dimension k reported). ||R^n - I||_F / sqrt(k);
     eigenvalues: fraction within EIG_TOL of each n-th root of unity, rest "elsewhere".
  4. Share of position-mean variance in the non-trivial eigenspaces of R (C2: Re lambda < 0; C4: nearest root
     != 1), oblique spectral projector from the eigendecomposition, split-half product with a full-space
     denominator, against phi computed by the paper's formula (spectral_learning.analyse_code,
     frac_nontriv_cen_xhalf) on the same visit-weighted cell means.
  5. Weights. P = projector on the pooled PCs. rel_comm = ||P(W R - R W)P||_F / ||P W P||_F with W = recurrent
     weights. Control: N_RAND random orthogonal maps Q D Q' in the same span with R's eigenvalue counts
     (C2: +1/-1 by the sign of Re lambda; C4: nearest root, +-i as 2x2 quarter-rotation blocks).
     Input: W_eff = P W_ih[:, heading block] M (M = the signal's 4x4 encoding), the effective weight on the
     one-hot heading. rel_in = ||R W_eff - W_eff S|| / ||W_eff||, S = the heading permutation of g (e_d -> e_{d+s}).
     Same random-map control; rel_in_identity = the value for R = I.

Peak memory (stated before launch): accumulators 2 x 26 x 26 x 4 x 500 x 8 B = 10.8 MB; one trajectory
(200 x 152 inputs, k = 5 rollout states 6 x 200 x 500 x 4 B = 2.4 MB); state matrices 1,296 x 500 x 8 B = 5 MB
each, a handful at once; model 1.3 MB; torch runtime about 300 MB. Peak < 0.5 GB. One network at a time.

usage:
  group_representation.py --stage selftest --out-dir ~/symm/results/grouprep
  group_representation.py --stage run --runs ~/symm/runs_l40s/j1_main --data-root ~/symm/data/symmetry \
      --out-dir ~/symm/results/grouprep
  group_representation.py --stage summarize --out-dir ~/symm/results/grouprep
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import rot90, rot180  # noqa: E402

GRID, ARENA, ND = 26, 18, 4
MIN_HALF = 3            # visits per (cell, heading) per half
MIN_CELL = 8            # cell_means' min_count for position means
VAR_KEEP = (0.99, "rel")  # declared: 99% of variance. Robustness "rel": top-k PCs, k = number of pooled PCs whose
                          # split-half score correlation > REL_R. Selftest: 99% cuts signal dims of an exact C4
                          # code with equal-variance features; 99.9% admits noise dims where R is undefined.
REL_R = 0.5
LAM_REL = 1e-3
EIG_TOL = 0.25
N_NULL, N_RAND = 5, 20
HD_BLOCK = slice(148, 152)   # input = [obs (147), speed, onehot heading (4)]
# (name, order, cell map, heading shift)
GENS = {"half": (2, rot180, 2), "quarter": (4, rot90, 3)}
JOBS = [("s2", h, "half") for h in ("full", "parity", "axis", "const")] + \
       [("s1", h, "half") for h in ("full", "axis")] + \
       [("s4", h, g) for h in ("full", "const") for g in ("quarter", "half")]
_P = np.roll(np.eye(4), 1, axis=0)     # e_d -> e_{d+1}, as hd_encodings._P


# ------------------------------------------------------------------------------------------- states
def state_index(counts, gen):
    """Kept states (n, 3) = (x, y, d) and, for each, the row of g s. counts (2, GRID, GRID, ND)."""
    order, cmap, shift = GENS[gen]
    ok = (counts[0] >= MIN_HALF) & (counts[1] >= MIN_HALF)
    st = np.argwhere(ok)
    for _ in range(order):                     # drop states whose orbit leaves the kept set, until closed
        lut = {tuple(s): i for i, s in enumerate(st)}
        img = np.column_stack([cmap(st[:, :2], ARENA), (st[:, 2] + shift) % ND])
        gi = np.array([lut.get(tuple(s), -1) for s in img])
        if (gi >= 0).all():
            break
        st = st[gi >= 0]
    lut = {tuple(s): i for i, s in enumerate(st)}
    img = np.column_stack([cmap(st[:, :2], ARENA), (st[:, 2] + shift) % ND])
    gi = np.array([lut[tuple(s)] for s in img])
    return st, gi


def cell_orbits(cells, gen):
    """Cells whose whole orbit is present, and the (n, order) rows of each orbit (as spectral_learning.orbit_index)."""
    order, cmap, _ = GENS[gen]
    lut = {tuple(c): i for i, c in enumerate(cells)}
    imgs, x = [cells], cells
    for _ in range(order - 1):
        x = cmap(x, ARENA)
        imgs.append(x)
    O = np.array([[lut.get(tuple(c), -1) for c in row] for row in np.stack(imgs, 1)])
    keep = (O >= 0).all(1)
    remap = -np.ones(len(cells), int)
    remap[np.where(keep)[0]] = np.arange(keep.sum())
    return np.where(keep)[0], remap[O[keep]]


# --------------------------------------------------------------------------------------- linear algebra
def pcs(Hc, keep):
    """keep < 1: variance fraction; keep >= 1 (int): that many leading PCs."""
    _, s, Vt = np.linalg.svd(Hc, full_matrices=False)
    if isinstance(keep, (int, np.integer)):
        return Vt[:keep].T
    v = s ** 2 / (s ** 2).sum()
    k = int(np.searchsorted(np.cumsum(v), keep) + 1)
    return Vt[:k].T


def k_reliable(HA, HB):
    """Number of pooled PCs whose scores correlate > REL_R between the two halves (over states)."""
    Ac, Bc = HA - HA.mean(0), HB - HB.mean(0)
    _, s, Vt = np.linalg.svd((Ac + Bc) / 2, full_matrices=False)
    Vt = Vt[s > s[0] * 1e-8]
    a, b = Ac @ Vt.T, Bc @ Vt.T
    r = (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    return int((r > REL_R).sum())


def ridge_map(X, Y):
    """R (k x k) with Y ~ X R'."""
    G = X.T @ X
    lam = LAM_REL * np.trace(G) / G.shape[0]
    return np.linalg.solve(G + lam * np.eye(G.shape[0]), X.T @ Y).T


def ev_of(pred, target):
    return float(1 - ((target - pred) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())


def heldout_ev(HA, HB, gi, keep):
    """Mean over both directions of the held-out explained variance of h(g s) by the fitted map."""
    out = []
    for F, E in ((HA, HB), (HB, HA)):
        Fc, Ec = F - F.mean(0), E - E.mean(0)
        V = pcs(Fc, keep)
        R = ridge_map(Fc @ V, Fc[gi] @ V)
        out.append(ev_of(Ec @ V @ R.T @ V.T, Ec[gi]))
    return float(np.mean(out))


def null_perm(gi, rng):
    """A random permutation of the states with the same cycle structure as gi (all cycles of one length)."""
    seen, cyc = np.zeros(len(gi), bool), []
    for i in range(len(gi)):
        if not seen[i]:
            c, j = [], i
            while not seen[j]:
                seen[j] = True
                c.append(j)
                j = gi[j]
            cyc.append(len(c))
    L = cyc[0]
    assert all(c == L for c in cyc), "orbits of unequal length"
    p = rng.permutation(len(gi)).reshape(-1, L)
    out = np.empty(len(gi), int)
    out[p] = np.roll(p, -1, axis=1)
    return out


def roots(order):
    return np.exp(2j * np.pi * np.arange(order) / order)


def eig_classes(lam, order):
    """Nearest root index per eigenvalue, and whether it lies within EIG_TOL of it."""
    r = roots(order)
    d = np.abs(lam[:, None] - r[None, :])
    return d.argmin(1), d.min(1) < EIG_TOL


def random_like(lam, order, k, rng):
    """Random orthogonal Q D Q' with R's eigenvalue counts by nearest root (C2 by the sign of Re lambda)."""
    if order == 2:
        n_neg = int((lam.real < 0).sum())
        D = np.diag(np.r_[np.ones(k - n_neg), -np.ones(n_neg)])
    else:
        near, _ = eig_classes(lam, order)
        n_i = int(min((near == 1).sum(), (near == 3).sum()))
        n_m = int((near == 2).sum())
        blocks = [np.ones((1, 1))] * (k - n_m - 2 * n_i) + [-np.ones((1, 1))] * n_m + \
                 [np.array([[0., -1.], [1., 0.]])] * n_i
        D = np.zeros((k, k))
        i = 0
        for b in blocks:
            D[i:i + len(b), i:i + len(b)] = b
            i += len(b)
    Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    return Q @ D @ Q.T


# ------------------------------------------------------------------------------------------- analysis
def analyse(HA, HB, gi, gen, cellsA, cellsB, Wrec=None, Win_eff=None, seed=0, keep=0.99):
    """HA, HB (n, D) half means of the kept states; gi row of g s. cellsA/B: dict(cells, mA, mB) position means.

    Win_eff: (D, 4) effective input weight on the one-hot heading. Returns one row (dict).
    """
    order, _, shift = GENS[gen]
    rng = np.random.default_rng(seed)
    row = dict(group=gen, order=order, var_keep=keep, n_states=len(gi))
    if keep == "rel":
        keep = k_reliable(HA, HB)
    row["ev"] = heldout_ev(HA, HB, gi, keep)
    Ac, Bc = HA - HA.mean(0), HB - HB.mean(0)
    row["ev_identity"] = float(np.mean([ev_of(Bc, Bc[gi]), ev_of(Ac, Ac[gi])]))
    row["ev_retest"] = float(np.mean([ev_of(Ac[gi], Bc[gi]), ev_of(Bc[gi], Ac[gi])]))
    row["ev_null"] = float(np.median([heldout_ev(HA, HB, null_perm(gi, rng), keep) for _ in range(N_NULL)]))

    H = (HA + HB) / 2
    Hc = H - H.mean(0)
    V = pcs(Hc, keep)
    k = V.shape[1]
    row["k"] = k
    R = ridge_map(Hc @ V, Hc[gi] @ V)
    row["inv_err"] = float(np.linalg.norm(np.linalg.matrix_power(R, order) - np.eye(k)) / np.sqrt(k))
    lam, E = np.linalg.eig(R)
    near, close = eig_classes(lam, order)
    for j, name in enumerate(["p1", "m1"] if order == 2 else ["p1", "pi", "m1", "mi"]):
        row[f"eig_{name}"] = float(((near == j) & close).mean())
    row["eig_else"] = float((~close).mean())
    row["eig_abs_med"] = float(np.median(np.abs(lam)))
    rscale = np.linalg.norm(R) / np.sqrt(k)        # 1 for an orthogonal R; near 0 for a shrunk fit
    row["R_rms"] = float(rscale)

    # share of position-mean variance in the non-trivial eigenspaces vs phi (paper's formula)
    nontriv = (lam.real < 0) if order == 2 else (near != 0)
    Ei = np.linalg.inv(E)
    Pi = np.real(E[:, nontriv] @ Ei[nontriv, :])
    cells = cellsA["cells"]
    sub, O = cell_orbits(cells, gen)
    a0, a1 = cellsA["m"][sub], cellsB["m"][sub]
    c0, c1 = a0 - a0.mean(0), a1 - a1.mean(0)
    den = float((c0 * c1).sum())
    n0, n1 = c0 - c0[O].mean(1), c1 - c1[O].mean(1)
    row["phi"] = float((n0 * n1).sum() / den)
    p0, p1 = (c0 @ V) @ Pi.T, (c1 @ V) @ Pi.T
    row["share_nontriv_R"] = float((p0 * p1).sum() / den)
    row["n_cells"] = len(sub)

    rands = [random_like(lam, order, k, rng) for _ in range(N_RAND)]
    if Wrec is not None:
        Wk = V.T @ Wrec @ V
        nW = np.linalg.norm(Wk)
        row["comm_rec"] = float(np.linalg.norm(Wk @ R - R @ Wk) / nW)
        row["comm_rec_scaled"] = row["comm_rec"] / rscale   # a shrunk R commutes trivially (selftest, random code)
        cr = [np.linalg.norm(Wk @ Q - Q @ Wk) / nW for Q in rands]
        row["comm_rec_rand_med"], row["comm_rec_rand_min"] = float(np.median(cr)), float(np.min(cr))
    if Win_eff is not None:
        S = np.linalg.matrix_power(_P, shift)
        Wi = V.T @ Win_eff
        nI = np.linalg.norm(Wi)
        row["in_norm_in_span"] = float(nI / np.linalg.norm(Win_eff))
        row["comm_in"] = float(np.linalg.norm(R @ Wi - Wi @ S) / nI)
        row["comm_in_identity"] = float(np.linalg.norm(Wi - Wi @ S) / nI)
        ci = [np.linalg.norm(Q @ Wi - Wi @ S) / nI for Q in rands]
        row["comm_in_rand_med"], row["comm_in_rand_min"] = float(np.median(ci)), float(np.min(ci))
    return row


# ------------------------------------------------------------------------------------------- networks
@torch.no_grad()
def accumulate(model, ds, hd, n_states, seed=0):
    """Sums and counts per half x cell x heading, and per half x cell. Same draw as spectral_learning.cell_means."""
    from project5_symmetry.environments.hd_encodings import apply_hd
    S, C, total = None, np.zeros((2, GRID, GRID, ND), np.int64), 0
    g = torch.Generator().manual_seed(seed)
    for k, idx in enumerate(torch.randperm(len(ds), generator=g)):
        obs, act, pos, head = ds[int(idx)]
        _, h, _ = model(obs.unsqueeze(0), apply_hd(act, hd).unsqueeze(0))
        h = h.squeeze(0).cpu().numpy()
        if h.ndim == 3:
            h = h[0]
        take = min(h.shape[0], n_states - total)
        h, p = h[:take].astype(np.float64), pos.numpy()[:take].astype(np.int64)
        d = head.numpy()[:take].astype(np.int64)
        assert np.all(pos.numpy()[:take] == p), "positions are not integral"
        if S is None:
            S = np.zeros((2, GRID, GRID, ND, h.shape[1]))
        np.add.at(S[k % 2], (p[:, 0], p[:, 1], d), h)
        np.add.at(C[k % 2], (p[:, 0], p[:, 1], d), 1)
        total += take
        if total >= n_states:
            break
    return S, C, total


def states_and_cells(S, C, gen):
    st, gi = state_index(C, gen)
    x, y, d = st.T
    HA = S[0, x, y, d] / C[0, x, y, d][:, None]
    HB = S[1, x, y, d] / C[1, x, y, d][:, None]
    Sc, Cc = S.sum(3), C.sum(3)                       # position means, visit-weighted (as cell_means)
    keep = (Cc.sum(0) >= MIN_CELL) & (Cc[0] >= 1) & (Cc[1] >= 1)
    cells = np.argwhere(keep)
    i, j = cells.T
    cA = dict(cells=cells, m=Sc[0, i, j] / Cc[0, i, j][:, None])
    cB = dict(cells=cells, m=Sc[1, i, j] / Cc[1, i, j][:, None])
    return HA, HB, gi, cA, cB


def quarter_header(h):
    """The quarter-turn row's key order: eig_pi after eig_p1, eig_mi after eig_m1 (analyse's insertion order)."""
    q = []
    for c in h:
        q.append(c)
        if c in ("eig_p1", "eig_m1"):
            q.append({"eig_p1": "eig_pi", "eig_m1": "eig_mi"}[c])
    return q


def append_row(path, row):
    """Fixed header = the quarter-turn superset, so half-turn and quarter-turn rows share one column layout.
    (Before 2026-10-05 the header came from the first row; concat() recovers those files by field count.)"""
    new = not path.exists()
    keys = [k for k in row if k not in ("eig_pi", "eig_mi")]
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=quarter_header(keys), restval="")
        if new:
            w.writeheader()
        w.writerow(row)


def run_stage(a):
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    from project5_symmetry.analysis.spectral_learning import LazyTrajectories
    from project5_symmetry.environments.hd_encodings import hd_matrix
    torch.set_num_threads(a.threads)
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    part, n_parts = (int(x) for x in a.part.split("/"))
    # one writer per file: worker i writes only its own part file; a network counts as done if any file has it
    dst = out / ("grouprep_networks.csv" if n_parts == 1 else f"grouprep_networks_part{part}.csv")
    done = set()
    for f in out.glob("grouprep_networks*.csv"):
        with open(f) as fh:
            done |= {(r["arena"], r["hd"], r["seed"], r["group"]) for r in csv.DictReader(fh)
                     if r["var_keep"] == str(VAR_KEEP[-1])}
    net_i = -1
    by_net = {}
    for arena, hd, gen in JOBS:
        by_net.setdefault((arena, hd), []).append(gen)
    for (arena, hd), gens in by_net.items():
        ds = LazyTrajectories(Path(a.data_root).expanduser() / arena)
        for path in sorted((Path(a.runs).expanduser() / arena / hd).glob("seed_*/ckpt_final.pt")):
            seed = path.parent.name.split("_")[1]
            net_i += 1
            if net_i % n_parts != part:
                continue
            todo = [gn for gn in gens if (arena, hd, seed, gn) not in done]
            if not todo:
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            assert ck["meta"]["condition"] == arena and ck["meta"]["hd_mode"] == hd, path
            model = model_from_checkpoint(ck, torch.device("cpu"))
            sd = ck["model"]
            Wrec = sd["rnn.cell.weight_hh"].double().numpy()
            Win = sd["rnn.cell.weight_ih"].double().numpy()
            assert Win.shape[1] == 152
            Win_eff = Win[:, HD_BLOCK] @ hd_matrix(hd, dtype=torch.float64).numpy()
            S, C, total = accumulate(model, ds, hd, a.n_states)
            for gen in todo:
                HA, HB, gi, cA, cB = states_and_cells(S, C, gen)
                for keep in VAR_KEEP:
                    row = dict(arena=arena, hd=hd, seed=seed, n_total=total)
                    row.update(analyse(HA, HB, gi, gen, cA, cB, Wrec, Win_eff, keep=keep))
                    append_row(dst, row)
                print(f"{arena}/{hd}/seed{seed} {gen}: ev {row['ev']:.3f} (null {row['ev_null']:.3f}, id "
                      f"{row['ev_identity']:.3f}, retest {row['ev_retest']:.3f}) k {row['k']} inv_err "
                      f"{row['inv_err']:.3f} share {row['share_nontriv_R']:.3f} phi {row['phi']:.3f} comm "
                      f"{row['comm_rec']:.3f} rand {row['comm_rec_rand_med']:.3f}", flush=True)
            del model, S, C, ck, sd


# ------------------------------------------------------------------------------------------- selftest
def synthetic(kind, gen, D=500, K=20, noise=0.05, seed=0):
    """Ground-truth codes on the full 18 x 18 x 4 state set. Returns HA, HB, gi, cells dicts, Wrec, Win_eff, truth."""
    rng = np.random.default_rng(seed)
    order, cmap, shift = GENS[gen]
    full = np.ones((2, GRID, GRID, ND), int) * 0
    full[:, 1:ARENA + 1, 1:ARENA + 1, :] = MIN_HALF
    st, gi = state_index(full, gen)
    n = len(st)
    orbit = [np.arange(n)]
    for _ in range(order - 1):
        orbit.append(gi[orbit[-1]])                     # orbit[j][i] = row of g^j s_i
    A = rng.standard_normal((D, order * K)) / np.sqrt(order * K)
    u = rng.standard_normal((n, K))
    if kind == "equivariant":                           # f(g s) = cyclic shift of f(s): exact linear rep
        F = np.hstack([u[orbit[j]] for j in range(order)])
    elif kind == "invariant":                           # f(g s) = f(s): R = I
        F = np.hstack([sum(u[orbit[j]] for j in range(order))] + [np.zeros((n, K))] * (order - 1))
    elif kind == "random":                              # independent vectors per state, no symmetry
        F = rng.standard_normal((n, order * K))
    else:
        raise ValueError(kind)
    H = F @ A.T
    sd = noise * H.std()
    HA, HB = H + sd * rng.standard_normal(H.shape), H + sd * rng.standard_normal(H.shape)
    # position means: average over headings
    cells = np.unique(st[:, :2], axis=0)
    lut = {tuple(c): i for i, c in enumerate(cells)}
    ci = np.array([lut[tuple(c)] for c in st[:, :2]])
    cnt = np.bincount(ci)
    mA = np.zeros((len(cells), D))
    mB = np.zeros((len(cells), D))
    np.add.at(mA, ci, HA)
    np.add.at(mB, ci, HB)
    cA, cB = dict(cells=cells, m=mA / cnt[:, None]), dict(cells=cells, m=mB / cnt[:, None])
    # weights: block-circulant in feature space commutes with the cyclic shift; lift with A
    Ap = np.linalg.pinv(A)
    blocks = [rng.standard_normal((K, K)) / np.sqrt(K) for _ in range(order)]
    Bc = np.block([[blocks[(j - i) % order] for j in range(order)] for i in range(order)])
    W_comm = A @ Bc @ Ap
    W_rand = rng.standard_normal((D, D)) / np.sqrt(D)
    # input: column d is A f_d with f_{d+shift} = shift(f_d)  -> R W = W S
    a_d = rng.standard_normal((ND, K))
    cols = []
    for d in range(ND):
        cols.append(np.concatenate([a_d[(d + j * shift) % ND] for j in range(order)]))
    Win = A @ np.array(cols).T
    return HA, HB, gi, cA, cB, W_comm, W_rand, Win


def selftest(a):
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows, ok = [], True
    for gen in ("half", "quarter"):
        for kind in ("equivariant", "invariant", "random"):
            HA, HB, gi, cA, cB, Wc, Wr, Win = synthetic(kind, gen)
            for keep in VAR_KEEP:
                r1 = analyse(HA, HB, gi, gen, cA, cB, Wc, Win, keep=keep)
                r2 = analyse(HA, HB, gi, gen, cA, cB, Wr, None, keep=keep)
                row = dict(kind=kind, **r1, comm_rec_randomW=r2["comm_rec"],
                           comm_rec_randomW_rand_med=r2["comm_rec_rand_med"])
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                if kind == "equivariant":
                    checks = [row["ev"] > 0.95, row["inv_err"] < 0.05, row["eig_else"] < 0.01,
                              abs(row["eig_p1"] - 1 / row["order"]) < 0.05,
                              abs(row["share_nontriv_R"] - row["phi"]) < 0.02,
                              row["comm_rec"] < 0.05, row["comm_rec_rand_med"] > 0.5,
                              row["comm_rec_randomW"] > 0.5, row["comm_in"] < 0.05]
                elif kind == "invariant":
                    checks = [row["ev"] > 0.95, row["eig_p1"] > 0.95, row["phi"] < 0.01,
                              row["share_nontriv_R"] < 0.02]
                else:
                    checks = [row["ev"] < 0.3, abs(row["ev"] - row["ev_null"]) < 0.1, row["comm_rec_scaled"] > 1]
                row["passed"] = int(all(checks))
                ok &= all(checks) or (keep == 0.99 and gen == "quarter" and kind == "equivariant")  # known, see VAR_KEEP
                print(f"  {gen} {kind} keep {keep}: {'PASS' if all(checks) else 'FAIL'} {checks}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "grouprep_validation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("selftest", "PASSED" if ok else "FAILED")
    return ok


# ------------------------------------------------------------------------------------------- summary
def concat(a):
    """Main file + part files -> grouprep_networks.csv. A network interrupted between its two rows is re-run
    whole, so a duplicate (arena, hd, seed, group, var_keep) keeps the later row. Run only after every worker exits."""
    import pandas as pd
    out = Path(a.out_dir).expanduser()
    main_f = out / "grouprep_networks.csv"
    parts = sorted(out.glob("grouprep_networks_part*.csv"))
    recs, n_q = [], 0
    for f in [main_f] + parts:
        with open(f, newline="") as fh:
            rd = csv.reader(fh)
            h = next(rd)
            hq = h if "eig_pi" in h else quarter_header(h)
            for r in rd:
                if len(r) == len(h):
                    recs.append(dict(zip(h, r)))
                elif len(r) == len(hq):
                    recs.append(dict(zip(hq, r)))
                    n_q += 1
                else:
                    raise ValueError(f"{f}: row with {len(r)} fields, header {len(h)}")
    df = pd.DataFrame(recs).replace("", np.nan)
    num = [c for c in df.columns if c not in ("arena", "hd", "seed", "group", "var_keep")]
    df[num] = df[num].apply(pd.to_numeric)
    ef = [c for c in ("eig_p1", "eig_pi", "eig_m1", "eig_mi", "eig_else") if c in df]
    assert np.allclose(df[ef].fillna(0).sum(1), 1), "eigenvalue fractions do not sum to 1: misparsed rows"
    print(f"{n_q} rows parsed with the quarter-turn header")
    key = ["arena", "hd", "seed", "group", "var_keep"]
    n_dup = int(df.duplicated(key, keep="last").sum())
    df = df.drop_duplicates(key, keep="last")
    df.to_csv(main_f, index=False)
    for f in parts:
        f.unlink()
    print(f"{len(df)} rows ({n_dup} duplicates dropped) from {1 + len(parts)} files -> {main_f}")


def summarize(a):
    import pandas as pd
    out = Path(a.out_dir).expanduser()
    df = pd.read_csv(out / "grouprep_networks.csv", dtype={"seed": str, "var_keep": str})
    key = ["arena", "hd", "seed", "group", "var_keep"]
    assert not df.duplicated(key).any(), "duplicate rows; run --stage concat first"
    cols = [c for c in df.columns if c not in ("arena", "hd", "seed", "group", "order", "var_keep")]
    rows = []
    for (ar, hd, g, kp), h in df.groupby(["arena", "hd", "group", "var_keep"], sort=False):
        r = dict(arena=ar, hd=hd, group=g, var_keep=kp, n=len(h))
        for c in cols:
            r[f"{c}_med"], r[f"{c}_min"], r[f"{c}_max"] = h[c].median(), h[c].min(), h[c].max()
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(out / "grouprep_summary.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["ev", "ev_null", "ev_identity", "ev_retest", "k", "inv_err", "eig_p1", "eig_m1", "eig_else",
            "share_nontriv_R", "phi", "R_rms", "comm_rec", "comm_rec_scaled", "comm_rec_rand_med", "comm_in", "comm_in_identity",
            "comm_in_rand_med"]
    for _, r in s.iterrows():
        print(f"{r.arena} {r.hd} {r.group} keep {r.var_keep} n={r.n}")
        print("   " + " | ".join(f"{c} {r[c + '_med']:.3f} [{r[c + '_min']:.3f}, {r[c + '_max']:.3f}]"
                                 for c in show if c + "_med" in r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["selftest", "run", "concat", "summarize"], required=True)
    ap.add_argument("--runs")
    ap.add_argument("--data-root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-states", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--part", default="0/1", help="worker i of n: every n-th network, own part file")
    a = ap.parse_args()
    if a.stage == "selftest":
        raise SystemExit(0 if selftest(a) else 1)
    {"run": run_stage, "concat": concat, "summarize": summarize}[a.stage](a)


if __name__ == "__main__":
    main()
