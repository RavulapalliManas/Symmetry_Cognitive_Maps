#!/usr/bin/env python3
"""Can kernel-learning theory explain the frozen-readout results from the spectrum of the code?

Frameworks (quotes in scratch/rewrite/LIT_CHECK_round2.md, section F):
  Canatar, Bordelon & Pehlevan 2021 (Nat Commun 12:2914), Eq. 4, checked against PMC8131612:
      E_g = 1/(1-gamma) sum_rho eta_rho (kappa^2 wbar_rho^2 + sigma^2 P eta_rho) / (kappa + P eta_rho)^2
      kappa = lambda + sum_rho kappa eta_rho / (kappa + P eta_rho),  gamma = sum_rho P eta_rho^2 / (kappa + P eta_rho)^2
    for f = argmin sum_mu (f(x_mu) - y_mu)^2 + lambda ||f||_H^2, P i.i.d. samples of p(x). eta_rho are the
    eigenvalues of the integral operator under p(x); eta_rho wbar_rho^2 = a_rho^2 is the target's power in mode
    rho (written in a-form here, so that eta = 0 modes keep their power).
  Bietti, Venturi & Bruna 2021: an invariant kernel gains up to |G| in sample complexity on invariant targets.
  Bhandari, Russo & Singal 2018: linear TD; rate set by the minimum eigenvalue of Phi^T D Phi.

Stages
  cells     one network -> position-conditioned mean states (run_tda.position_means' estimator: the mean
            state at each cell, min_count 8), streamed, for all states and for the two trajectory halves
            (even / odd draw), -> one npz per network. Same trajectory draw as run_spectrum.collect.
  analyse   one arena: every npz + ideal place codes -> steps 1, 2, 4 -> spectra_/curves_/fits_<arena>.csv
  td        one compartment network or ideal code -> step 3 (LSTD fixed point vs the TD of c2_td_discrimination)
  summarize all CSVs -> summary CSVs (mean, min, max, n)
  selftest  ideal place codes with known answers (steps 1, 2, 4)

Choices fixed before any network was run:
  kernel   linear, uncentered, on the cell means: K(x, x') = h(x).h(x') / D. p(x) uniform over cells with a
           complete orbit under the group. Readout = kernel ridge regression = ridge without intercept on h.
  lambda   set, not fitted: lambda = lam_rel * sum(eta) (= lam_rel * mean K(x, x)); lam_rel 1e-3 (main) and 1e-5
           (near ridgeless). sigma^2 = 0 (labels are noiseless). Nothing in the theory is fitted.
  targets  goal field on the canonical (within-copy) coordinate, Gaussian sigma 3 cells, centre = median
           canonical cell (as c1_group_transfer). invariant: the same in every copy. copy-specific: copy 0 only.
  curves   P in 2..512 cells drawn i.i.d. WITH replacement (the theory's sampling), 20 draws per P; E_g = mean
           over all cells of the squared error, divided by the target's mean square.
  pass     err = mean over P of |log10 E_theory - log10 E_measured|; pass if err(theory) < min over 20
           eigenvalue shuffles of err(shuffled theory).
  P*(eps)  P at which the relative error first reaches eps (log-log interpolation), eps 0.1 (main) and 0.03.

Peak memory: cells 2 x 26 x 26 x 500 x 8 bytes (5 MB) + one trajectory; analyse 324 x 324 kernel + 512 x 512
solves (< 50 MB); td 1,200 x 195 x 500 x 4 bytes (468 MB) of states + 200 x 195 x 500 x 8 (156 MB) eval +
three 500 x 500 matrices, about 0.9 GB.
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.run_phase_decoding import canonical, images, orbit_and_phase  # noqa: E402
from project5_symmetry.analysis.srsa_reference import place_code  # noqa: E402
from utils.data_schema import TRAJECTORY_FMT, check_trajectory  # noqa: E402

GRID = 26
MIN_COUNT = 8                       # run_tda.position_means
SIGMA = 3.0                         # c1_group_transfer goal width
LAM_RELS = (1e-3, 1e-5)
P_GRID = (2, 4, 8, 16, 32, 64, 128, 256, 512)
P_FINE = np.geomspace(1, 8192, 400)
N_DRAWS, N_SHUF = 20, 20
EPS = (0.1, 0.03)
GROUPS = {"s1": ("c2",), "s2": ("c2",), "a2": ("c2",), "s4": ("c4", "c2")}
ORDER = {"c2": 2, "c4": 4}
RHOS = (1, 3, 10, 30, 100)


class LazyTrajectories:
    """TrajectoryDataset's files, order and item format, loaded on demand (preloading 10,000 is 1.2 GB)."""

    def __init__(self, data_dir):
        self.files = sorted(glob.glob(str(Path(data_dir) / TRAJECTORY_FMT.replace("{i:05d}", "*"))))
        if not self.files:
            raise FileNotFoundError(f"no trajectories in {data_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        check_trajectory(d, name=self.files[i])
        return (torch.from_numpy(d["obs"]), torch.from_numpy(d["act_enc"]),
                torch.from_numpy(d["pos"].astype(np.float32)), torch.from_numpy(d["heading"]))


# ----------------------------------------------------------------------------------------------- cells
@torch.no_grad()
def cell_means(model, ds, hd, n_states, seed=0):
    from project5_symmetry.environments.hd_encodings import apply_hd
    S, C, total = None, np.zeros((2, GRID, GRID), np.int64), 0
    g = torch.Generator().manual_seed(seed)                     # run_spectrum.collect's draw
    for k, idx in enumerate(torch.randperm(len(ds), generator=g)):
        obs, act, pos, _ = ds[int(idx)]
        _, h, _ = model(obs.unsqueeze(0), apply_hd(act, hd).unsqueeze(0))
        h = h.squeeze(0).cpu().numpy()
        if h.ndim == 3:
            h = h[0]
        take = min(h.shape[0], n_states - total)
        h, p = h[:take].astype(np.float64), pos.numpy()[:take].astype(np.int64)
        assert np.all(pos.numpy()[:take] == p), "positions are not integral"
        if S is None:
            S = np.zeros((2, GRID, GRID, h.shape[1]))
        np.add.at(S[k % 2], (p[:, 0], p[:, 1]), h)
        np.add.at(C[k % 2], (p[:, 0], p[:, 1]), 1)
        total += take
        if total >= n_states:
            break
    tot = C.sum(0)
    keep = (tot >= MIN_COUNT) & (C[0] >= 1) & (C[1] >= 1)
    cells = np.argwhere(keep)                                   # (col, row), 1-based as in the data
    i, j = cells[:, 0], cells[:, 1]
    return dict(cells=cells, counts=C[:, i, j], mean=(S[0, i, j] + S[1, i, j]) / tot[i, j][:, None],
                mean_h0=S[0, i, j] / C[0, i, j][:, None], mean_h1=S[1, i, j] / C[1, i, j][:, None],
                n_states=total)


def cells_stage(a):
    from project5_symmetry.analysis.c2_td_discrimination import untrained
    from project5_symmetry.analysis.run_spectrum import identify, model_from_checkpoint
    torch.set_num_threads(a.threads)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for line in Path(a.jobs).read_text().split("\n"):
        if not line.strip():
            continue
        f = line.split()
        if f[0] == "untrained":                                  # untrained <arena> <hd> <seed> <meta ckpt>
            arena, hd, seed = f[1], f[2], int(f[3])
            meta = torch.load(f[4], map_location="cpu", weights_only=False)["meta"]
            model, kind, src = untrained(meta, seed), "untrained", f[4]
        else:
            ck = torch.load(f[0], map_location="cpu", weights_only=False)
            arena, hd, seed = identify(Path(f[0]), ck["meta"])
            model, kind, src = model_from_checkpoint(ck, torch.device("cpu")), "trained", f[0]
        dst = out / f"{arena}_{kind}_{hd}_seed{seed:02d}.npz"
        if dst.exists():
            print("exists", dst, flush=True)
            continue
        r = cell_means(model, LazyTrajectories(Path(a.data_root) / arena), hd, a.n_states)
        np.savez(dst, arena=arena, kind=kind, hd=hd, seed=seed, src=src, **r)
        print(f"{dst.name}: {len(r['cells'])} cells, {r['n_states']} states, "
              f"min count {r['counts'].sum(0).min()}", flush=True)
        del model, r


# ---------------------------------------------------------------------------------------------- theory
def kappa_of(eta, P, lam):
    """Root of 1 - lam/k - sum eta/(P eta + k): increasing in k, < 0 at k = lam, >= 0 at k = lam + sum eta."""
    g = lambda k: 1.0 - lam / k - np.sum(eta / (P * eta + k))
    hi = lam + eta.sum()
    return hi if g(hi) <= 0 else brentq(g, lam, hi, xtol=1e-14 * hi, rtol=1e-12, maxiter=500)


def theory(eta, a2, P, lam):
    """Canatar et al. Eq. 4 with sigma^2 = 0, in a-form: E_g = 1/(1-gamma) sum kappa^2 a^2 / (kappa + P eta)^2."""
    k = kappa_of(eta, P, lam)
    gam = np.sum(P * eta ** 2 / (P * eta + k) ** 2)
    return float(np.sum(k ** 2 * a2 / (P * eta + k) ** 2) / (1.0 - gam))


def measured(K, f, lam, seed=0):
    """Kernel ridge on P cells drawn i.i.d. (with replacement); E_g over all cells. (len(P_GRID), N_DRAWS)."""
    rng, N = np.random.default_rng(seed), len(f)
    E = np.zeros((len(P_GRID), N_DRAWS))
    for i, P in enumerate(P_GRID):
        for d in range(N_DRAWS):
            idx = rng.integers(0, N, P)
            alpha = solve(K[np.ix_(idx, idx)] + lam * np.eye(P), f[idx], assume_a="pos")
            E[i, d] = np.mean((K[:, idx] @ alpha - f) ** 2)
    return E


def p_star(P, E, eps):
    """First P with E <= eps, log-log interpolated; nan if never (right-censored), P[0] if already at P[0]."""
    P, E = np.asarray(P, float), np.asarray(E, float)
    hit = np.where(E <= eps)[0]
    if not len(hit):
        return float("nan")
    i = hit[0]
    if i == 0:
        return float(P[0])
    t = (np.log(eps) - np.log(E[i - 1])) / (np.log(E[i]) - np.log(E[i - 1]))
    return float(np.exp(np.log(P[i - 1]) + t * (np.log(P[i]) - np.log(P[i - 1]))))


# ------------------------------------------------------------------------------------------ geometry
def orbit_index(cells, group):
    """Cells whose whole orbit is present, and (n_keep, |G|) row indices of each orbit (element 0 = self)."""
    lut = {tuple(c): i for i, c in enumerate(cells)}
    O = np.array([[lut.get(tuple(x), -1) for x in row] for row in images(cells, group)])
    keep = (O >= 0).all(1)
    remap = -np.ones(len(cells), int)
    remap[np.where(keep)[0]] = np.arange(keep.sum())
    return np.where(keep)[0], remap[O[keep]]


def targets(cells, group):
    canon = canonical(cells, group).astype(float)
    f_inv = np.exp(-((canon - np.median(canon, 0)) ** 2).sum(1) / (2 * SIGMA ** 2))
    phase = orbit_and_phase(cells, group)[1]
    return {"inv": f_inv, "spec": f_inv * (phase == 0)}


def nontriv(X, O):
    """Fraction of sum-of-squares outside the G-invariant subspace (X - its orbit average)."""
    X = X if X.ndim == 2 else X[:, None]
    return float(((X - X[O].mean(1)) ** 2).sum() / (X ** 2).sum())


def analyse_code(meta, H, cells, group, sym, halves=None):
    sub, O = orbit_index(cells, group)
    H, c = H[sub], cells[sub]
    hv = None if halves is None else [x[sub] for x in halves]
    if sym:                                                       # step 4: impose the fold by hand
        H = H[O].mean(1)
        hv = None if hv is None else [x[O].mean(1) for x in hv]
    N, D = H.shape
    n_orb = N // ORDER[group]
    Hc = H - H.mean(0)
    row = dict(meta, group=group, sym=int(sym), n_cells=N, n_orbits=n_orb,
               frac_nontriv_unc=nontriv(H, O), frac_nontriv_cen=nontriv(Hc, O))
    if hv is not None:
        c0, c1 = hv[0] - hv[0].mean(0), hv[1] - hv[1].mean(0)
        a0, a1 = c0 - c0[O].mean(1), c1 - c1[O].mean(1)
        row["frac_nontriv_cen_xhalf"] = float((a0 * a1).sum() / (c0 * c1).sum())
    else:
        row["frac_nontriv_cen_xhalf"] = float("nan")
    K = H @ H.T / D
    eta, U = np.linalg.eigh(K / N)
    eta, U = np.clip(eta[::-1], 0, None), U[:, ::-1]
    row["eff_dim"] = float(eta.sum() ** 2 / (eta ** 2).sum())
    row["top1_frac"] = float(eta[0] / eta.sum())
    row["eigs"] = eta[:50] / eta.sum()                       # popped into eigs_<arena>.csv
    tg = targets(c, group)
    O2 = orbit_index(c, "c2")[1] if group == "c4" else O
    curves, fits = [], []
    for tn, f in tg.items():
        a2 = (U.T @ f) ** 2 / N
        C = np.cumsum(a2) / a2.sum()
        for r in RHOS:
            row[f"C_{tn}_{r}"] = float(C[min(r, N) - 1])
        row[f"C_{tn}_norb"] = float(C[n_orb - 1])
        row[f"{tn}_nontriv_G"] = nontriv(f, O)
        row[f"{tn}_nontriv_C2"] = nontriv(f, O2)
        pw = float(np.mean(f ** 2))
        for lr in LAM_RELS:
            lam = lr * eta.sum()
            Em = measured(K, f, lam) / pw
            mm = Em.mean(1)
            Et = np.array([theory(eta, a2, P, lam) for P in P_GRID]) / pw
            rng = np.random.default_rng(1)
            Es = np.array([[theory(eta[perm], a2, P, lam) for P in P_GRID]
                           for perm in (rng.permutation(N) for _ in range(N_SHUF))]) / pw
            err = lambda e: float(np.mean(np.abs(np.log10(e) - np.log10(mm))))
            e_t, e_s = err(Et), np.array([err(e) for e in Es])
            Ef = np.array([theory(eta, a2, P, lam) for P in P_FINE]) / pw
            fit = dict(meta, group=group, sym=int(sym), target=tn, lam_rel=lr, err_theory=e_t,
                       err_shuf_min=float(e_s.min()), err_shuf_med=float(np.median(e_s)), passed=int(e_t < e_s.min()),
                       floor_G=row[f"{tn}_nontriv_G"], floor_C2=row[f"{tn}_nontriv_C2"])
            for P in (2, 8, 16, 64, 512):
                i = P_GRID.index(P)
                fit[f"Emeas_P{P}"], fit[f"Eth_P{P}"] = float(mm[i]), float(Et[i])
            for eps in EPS:
                fit[f"Pstar_meas_{eps}"] = p_star(P_GRID, mm, eps)
                fit[f"Pstar_th_{eps}"] = p_star(P_FINE, Ef, eps)
            fits.append(fit)
            for i, P in enumerate(P_GRID):
                curves.append(dict(meta, group=group, sym=int(sym), target=tn, lam_rel=lr, P=P,
                                   E_mean=float(mm[i]), E_min=float(Em[i].min()), E_max=float(Em[i].max()),
                                   E_theory=float(Et[i]), E_shuf_med=float(np.median(Es[:, i]))))
    return row, curves, fits


def ideal_codes(cells, arena, seed):
    centres = np.random.default_rng(seed).uniform(1, 18, size=(500, 2))     # srsa_reference / c1 convention
    folds = {"s4": (None, "C2", "C4")}.get(arena, (None, "C2"))
    return {("ideal" if f is None else f"ideal_fold{f}"): place_code(cells, centres, 2.4, f) for f in folds}


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def analyse_stage(a):
    files = sorted(Path(a.cells_dir).glob(f"{a.arena}_*.npz"))
    if not files:
        raise SystemExit(f"no npz for {a.arena}")
    spectra, curves, fits, eigs, ref = [], [], [], [], None
    jobs = []
    for fp in files:
        z = np.load(fp)
        cells = z["cells"]
        if ref is None:
            ref = cells
        assert np.array_equal(cells, ref), f"{fp.name}: cell set differs from {files[0].name}"
        meta = dict(arena=a.arena, kind=str(z["kind"]), hd=str(z["hd"]), seed=int(z["seed"]),
                    n_states=int(z["n_states"]), min_count=int(z["counts"].sum(0).min()))
        jobs.append((meta, z["mean"], cells, [z["mean_h0"], z["mean_h1"]]))
    for s in range(3):
        for name, H in ideal_codes(ref, a.arena, s).items():
            jobs.append((dict(arena=a.arena, kind=name, hd="", seed=s, n_states=0, min_count=0), H, ref, None))
    for meta, H, cells, hv in jobs:
        for g in GROUPS[a.arena]:
            for sym in ((False,) if a.arena == "s1" else (False, True)):
                r, c, f = analyse_code(meta, H, cells, g, sym, hv)
                ev = r.pop("eigs")
                eigs += [dict(meta, group=g, sym=int(sym), rho=i + 1, eta_norm=float(e)) for i, e in enumerate(ev)]
                spectra.append(r); curves += c; fits += f
                fi = [x for x in f if x["target"] == "inv" and x["lam_rel"] == LAM_RELS[0]][0]
                fs = [x for x in f if x["target"] == "spec" and x["lam_rel"] == LAM_RELS[0]][0]
                print(f"{meta['kind']:>14s} {meta['hd']:>6s} s{meta['seed']:02d} {g} sym={int(sym)} "
                      f"nontriv_cen={r['frac_nontriv_cen']:.4f} x={r['frac_nontriv_cen_xhalf']:.4f} "
                      f"inv: err {fi['err_theory']:.3f}/{fi['err_shuf_min']:.3f} P*={fi['Pstar_meas_0.1']:.1f} | "
                      f"spec: err {fs['err_theory']:.3f}/{fs['err_shuf_min']:.3f} E512={fs['Emeas_P512']:.3f} "
                      f"floor={fs['floor_G']:.3f}", flush=True)
    out = Path(a.out_dir)
    write_csv(out / f"spectra_{a.arena}.csv", spectra)
    write_csv(out / f"curves_{a.arena}.csv", curves)
    write_csv(out / f"fits_{a.arena}.csv", fits)
    write_csv(out / f"eigs_{a.arena}.csv", eigs)


# ------------------------------------------------------------------------------------------------ TD
def td_fixed_point(train, ev, mode, mask_b, sc):
    """LSTD on the transitions TD(0) of c2_td_discrimination.td_curve uses: A = E[x_t (x_t - g x_{t+1})^T],
    b = E[r_t x_t], Sigma = E[x_t x_t^T] (Bhandari et al.'s Phi^T D Phi). TD from w = 0 never leaves
    S = span{x_t updated}, so its limit is the Galerkin solution in S: w = Q (Q^T A Q)^-1 Q^T b, Q = eigenvectors of
    Sigma above 1e-10 x the largest. (The min-norm lstsq solution of A w = b is NOT this limit when room B is
    masked: x_{t+1} can leave S. Ground truth caught it: masked unfolded ideal code, lstsq leak 9.6 and 564.)
    Mean-path TD after T updates of step alpha: w_T = alpha sum_{k<T} (I - alpha A)^k b.
    sigma2_fp = E[delta_t^2] at the fixed point: the noise term of Bhandari et al.'s constant-step bound."""
    from project5_symmetry.analysis.c2_td_discrimination import ALPHA0, GAMMA, zones
    D = train[0][0].shape[1]
    A, b, Sig, n = np.zeros((D, D)), np.zeros(D), np.zeros((D, D)), 0
    Mdd, c, r2 = np.zeros((D, D)), np.zeros(D), 0.0
    for h, p in train:
        X = sc.transform(h).astype(np.float64)
        room_t, gA_t = zones(p, mode)[:2]
        use = np.ones(len(X) - 1, bool) if not mask_b else room_t[:-1] != 1
        X0, X1, r0 = X[:-1][use], X[1:][use], gA_t[:-1][use].astype(float)
        dX = GAMMA * X1 - X0
        A -= X0.T @ dX
        b += X0.T @ r0
        Sig += X0.T @ X0
        Mdd += dX.T @ dX
        c += dX.T @ r0
        r2 += float(r0 @ r0)
        n += int(use.sum())
    A, b, Sig, Mdd, c, r2 = A / n, b / n, Sig / n, Mdd / n, c / n, r2 / n
    om, Vs = np.linalg.eigh(Sig)
    Q = Vs[:, om > 1e-10 * om[-1]]
    QAQ = Q.T @ A @ Q
    w_fp = Q @ np.linalg.solve(QAQ, Q.T @ b)
    sigma2 = float(r2 + 2 * c @ w_fp + w_fp @ Mdd @ w_fp)
    alpha = ALPHA0 / D
    M, I = np.eye(D) - alpha * A, np.eye(D)
    Mp, S, bp, bS, t = I.copy(), np.zeros((D, D)), M.copy(), I.copy(), n
    while t:                                                       # S_{a+b} = S_a + M^a S_b
        if t & 1:
            S, Mp = S + Mp @ bS, Mp @ bp
        bS, bp, t = bS + bp @ bS, bp @ bp, t >> 1
    w_mp = alpha * S @ b
    sigma2_mp = float(r2 + 2 * c @ w_mp + w_mp @ Mdd @ w_mp)
    return w_fp, w_mp, dict(n_updates=n, omega_min=float(om[0]), omega_max=float(om[-1]), rank_S=int(Q.shape[1]),
                            omega_min_S=float(om[om > 1e-10 * om[-1]][0]),
                            n_slow=int((alpha * n * om < 1).sum()), fp_resid=float(np.linalg.norm(A @ w_fp - b) / np.linalg.norm(b)),
                            minre_eigA_S=float(np.linalg.eigvals(QAQ).real.min()), sigma2_fp=sigma2, sigma2_mp=sigma2_mp,
                            w_dist_mp_fp=float(np.linalg.norm(w_mp - w_fp) / np.linalg.norm(w_fp)))


def td_eval(w, Hev, gA, gB, farA):
    from sklearn.metrics import roc_auc_score
    from project5_symmetry.analysis.c2_td_discrimination import leak
    V = Hev @ w
    return dict(leak=leak(V, gA, gB, farA),
                auc_within=float(roc_auc_score(np.r_[np.ones(gA.sum()), np.zeros(farA.sum())], np.r_[V[gA], V[farA]])),
                auc_cross=float(roc_auc_score(np.r_[np.ones(gA.sum()), np.zeros(gB.sum())], np.r_[V[gA], V[gB]])),
                V_goalA=float(V[gA].mean()), V_partnerB=float(V[gB].mean()), V_farA=float(V[farA].mean()))


def td_rows(data, mode, base, max_eps):
    from sklearn.preprocessing import StandardScaler
    from project5_symmetry.analysis.c2_td_discrimination import td_curve, zones
    train, ev = data[:max_eps], data[max_eps:]
    sc = StandardScaler().fit(np.concatenate([h for h, _ in train[:200]], 0))      # td_curve's scaler
    Hev = sc.transform(np.concatenate([h for h, _ in ev], 0)).astype(np.float64)
    _, gA, gB, farA = zones(np.concatenate([p for _, p in ev], 0), mode)
    rows = []
    for mask_b in (False, True):
        w_fp, w_mp, diag = td_fixed_point(train, ev, mode, mask_b, sc)
        _, summ = td_curve(train, ev, mode, max_eps, mask_b=mask_b)            # TD(0) replication
        row = dict(base, mask_b=int(mask_b), **diag, td_leak=summ["leak_final"],
                   td_auc_within=summ["auc_within_final"], td_auc_cross=summ["auc_cross_final"])
        row.update({f"fp_{k}": v for k, v in td_eval(w_fp, Hev, gA, gB, farA).items()})
        row.update({f"mp_{k}": v for k, v in td_eval(w_mp, Hev, gA, gB, farA).items()})
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "checkpoint"}, flush=True)
    return rows


def td_stage(a):
    from project5_symmetry.analysis import c2_td_discrimination as C2
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    torch.set_num_threads(a.threads)
    rows = []
    if a.ideal:
        mode = a.ideal
        trajs = C2.trajectories(LazyTrajectories(Path(a.data_root) / mode), a.max_eps + a.n_eval, seed=1000)
        for name in ("ideal", "ideal_folded"):
            data = [C2.ideal_codes([t], mode)[name][0] for t in trajs]   # deterministic (centres seeded)
            rows += td_rows(data, mode, dict(kind=name, mode=mode, seed=0, checkpoint=""), a.max_eps)
            del data
    else:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        mode, seed = ck["meta"]["mode"], ck["meta"]["seed"]
        trajs = C2.trajectories(LazyTrajectories(Path(a.data_root) / mode), a.max_eps + a.n_eval, seed=1000 + seed)
        data = C2.hidden(model_from_checkpoint(ck, torch.device("cpu")), trajs)
        del trajs
        base = dict(kind="network", mode=mode, seed=seed, checkpoint=a.checkpoint)
        for sub, key in (("c2v2", 0), ("c2_maskB", 1)):
            fp = Path(a.measured_root) / sub / f"net_{mode}_seed_{seed}.csv"
            with open(fp) as fh:
                last = list(csv.DictReader(fh))[-1]
            base[f"csv_{sub}_leak"] = float(last["leak_final"])
            base[f"csv_{sub}_auc_within"] = float(last["auc_within_final"])
        rows += td_rows(data, mode, base, a.max_eps)
    write_csv(a.out, rows)


# -------------------------------------------------------------------------------------------- summary
def summarize_stage(a):
    import pandas as pd
    d = Path(a.out_dir)
    agg = lambda df, keys, cols: (df.groupby(keys, dropna=False)[cols]
                                  .agg(["mean", "min", "max", "count"]).reset_index())
    sp = pd.concat([pd.read_csv(f) for f in sorted(d.glob("spectra_*.csv"))])
    ft = pd.concat([pd.read_csv(f) for f in sorted(d.glob("fits_*.csv"))])
    keys = ["arena", "kind", "hd", "group", "sym"]
    sp["hd"] = sp["hd"].fillna(""); ft["hd"] = ft["hd"].fillna("")
    scols = ["frac_nontriv_cen", "frac_nontriv_cen_xhalf", "frac_nontriv_unc", "eff_dim", "top1_frac",
             "C_inv_10", "C_spec_10", "C_spec_norb", "spec_nontriv_G", "spec_nontriv_C2"]
    s = agg(sp, keys, scols)
    s.columns = ["_".join(c).strip("_") for c in s.columns]
    s.to_csv(d / "summary_spectra.csv", index=False)
    fcols = ["passed", "err_theory", "err_shuf_min", "err_shuf_med", "Emeas_P8", "Eth_P8", "Emeas_P16",
             "Emeas_P512", "Eth_P512", "floor_G", "floor_C2", "Pstar_meas_0.1", "Pstar_th_0.1",
             "Pstar_meas_0.03", "Pstar_th_0.03"]
    f = agg(ft, keys + ["target", "lam_rel"], fcols)
    f.columns = ["_".join(c).strip("_") for c in f.columns]
    f.to_csv(d / "summary_fits.csv", index=False)
    cv = pd.concat([pd.read_csv(f_) for f_ in sorted(d.glob("curves_*.csv"))])
    cv["hd"] = cv["hd"].fillna("")
    cs = agg(cv, keys + ["target", "lam_rel", "P"], ["E_mean", "E_theory", "E_shuf_med"])
    cs.columns = ["_".join(c).strip("_") for c in cs.columns]
    cs.to_csv(d / "summary_curves.csv", index=False)
    # step 4: gain from imposing the fold, per code (same code, sym 1 vs sym 0), invariant target
    inv = ft[ft.target == "inv"]
    idx = ["arena", "kind", "hd", "seed", "group", "lam_rel"]
    m = inv[inv.sym == 0].merge(inv[inv.sym == 1], on=idx, suffixes=("", "_sym"))
    for eps in EPS:
        for src in ("meas", "th"):
            m[f"gain_{src}_{eps}"] = m[f"Pstar_{src}_{eps}"] / m[f"Pstar_{src}_{eps}_sym"]
    gcols = [c for c in m.columns if c.startswith("gain_")]
    m[idx + gcols].to_csv(d / "gain_per_code.csv", index=False)
    g = agg(m, ["arena", "kind", "hd", "group", "lam_rel"], gcols)
    g.columns = ["_".join(c).strip("_") for c in g.columns]
    g.to_csv(d / "summary_gain.csv", index=False)
    # trained networks, per (lifted encoding, folded encoding) pair: P*(lifted), P*(lifted with the fold imposed),
    # P*(trained folded); ratios of means across networks. Folded = folded under exactly this group (s4 const folds
    # all of C4, so it cannot represent a target invariant under the half-turn only, and is not a C2 comparison).
    folded = {("s2", "c2"): ("axis", "const"), ("a2", "c2"): ("axis", "const"), ("s4", "c2"): ("axis",),
              ("s4", "c4"): ("const",)}
    rows = []
    for (arena, grp), fhds in folded.items():
        for lr in LAM_RELS:
            sel = inv[(inv.arena == arena) & (inv.group == grp) & (inv.lam_rel == lr) & (inv.kind == "trained")]
            for lhd in ("full", "parity"):
                for fhd in fhds:
                    for eps in EPS:
                        for src in ("meas", "th"):
                            c = f"Pstar_{src}_{eps}"
                            p_l = sel[(sel.hd == lhd) & (sel.sym == 0)][c]
                            p_ls = sel[(sel.hd == lhd) & (sel.sym == 1)][c]
                            p_f = sel[(sel.hd == fhd) & (sel.sym == 0)][c]
                            rows.append(dict(arena=arena, group=grp, G=ORDER[grp], lam_rel=lr, eps=eps, src=src,
                                             lifted=lhd, folded=fhd, P_lifted=p_l.mean(), P_lifted_sym=p_ls.mean(),
                                             P_folded=p_f.mean(), P_folded_min=p_f.min(), P_folded_max=p_f.max(),
                                             n_lifted=int(p_l.notna().sum()), n_lifted_sym=int(p_ls.notna().sum()),
                                             n_folded=int(p_f.notna().sum()), gain_sym=p_l.mean() / p_ls.mean(),
                                             gain_trained=p_l.mean() / p_f.mean(),
                                             folded_over_sym=p_f.mean() / p_ls.mean()))
    pd.DataFrame(rows).to_csv(d / "gain_trained.csv", index=False)
    tds = sorted(d.glob("td_*.csv"))
    if tds:
        td = pd.concat([pd.read_csv(f_) for f_ in tds])
        tcols = [c for c in td.columns if c.startswith(("fp_", "mp_", "td_", "csv_", "omega", "n_slow", "minre", "sigma2", "rank_S", "w_dist"))]
        t = agg(td, ["kind", "mode", "mask_b"], tcols)
        t.columns = ["_".join(c).strip("_") for c in t.columns]
        t.to_csv(d / "summary_td.csv", index=False)
        # pre-declared pass: |mean predicted - mean measured| <= across-seed range of the measured value
        net, rows = td[td.kind == "network"], []
        for (mode, mb), x in net.groupby(["mode", "mask_b"]):
            src = "c2_maskB" if mb else "c2v2"
            for q in ("leak", "auc_within"):
                meas = x[f"csv_{src}_{q}"]
                for pred in ("fp", "mp", "td"):
                    p = x[f"{pred}_{q}"]
                    gap = abs(p.mean() - meas.mean())
                    rows.append(dict(mode=mode, mask_b=mb, quantity=q, predictor=pred, n=len(x),
                                     pred_mean=p.mean(), pred_min=p.min(), pred_max=p.max(),
                                     meas_mean=meas.mean(), meas_min=meas.min(), meas_max=meas.max(),
                                     gap=gap, meas_range=meas.max() - meas.min(),
                                     max_abs_seed_diff=float((p - meas).abs().max()),
                                     passed=int(gap <= meas.max() - meas.min())))
        pd.DataFrame(rows).to_csv(d / "td_pass.csv", index=False)
    print("wrote summaries to", d, flush=True)


# ------------------------------------------------------------------------------------------- selftest
def selftest():
    cells = np.array([(c, r) for c in range(1, 19) for r in range(1, 19)])
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + f"  [{detail}]", flush=True)

    res = {}
    for name, H in ideal_codes(cells, "s4", 0).items():
        for g in ("c2", "c4"):
            for sym in (False, True):
                r, _, f = analyse_code(dict(kind=name), H, cells, g, sym)
                res[(name, g, sym)] = (r, {(x["target"], x["lam_rel"]): x for x in f})
    for g, G in (("c2", 2), ("c4", 4)):
        fold = f"ideal_fold{g.upper()}"
        r_u, f_u = res[("ideal", g, False)]
        r_f, f_f = res[(fold, g, False)]
        r_s, f_s = res[("ideal", g, True)]
        check(f"{g}: folded code has no non-invariant power", r_f["frac_nontriv_cen"] < 1e-12, f"{r_f['frac_nontriv_cen']:.2e}")
        check(f"{g}: unfolded code has non-invariant power > 0.3", r_u["frac_nontriv_cen"] > 0.3, f"{r_u['frac_nontriv_cen']:.3f}")
        check(f"{g}: copy-specific target power off the invariant subspace = 1 - 1/|G|",
              abs(r_u["spec_nontriv_G"] - (1 - 1 / G)) < 1e-12, f"{r_u['spec_nontriv_G']:.6f}")
        for lr in LAM_RELS:
            for code, ff in (("ideal", f_u), (fold, f_f), ("ideal_sym", f_s)):
                for t in ("inv", "spec"):
                    x = ff[(t, lr)]
                    check(f"{g} lam {lr} {code} {t}: theory beats every eigenvalue shuffle", x["passed"],
                          f"err {x['err_theory']:.3f} vs shuffle min {x['err_shuf_min']:.3f}")
            x = f_f[("spec", lr)]
            check(f"{g} lam {lr} folded copy-specific error at P=512 within 0.05 of 1 - 1/|G|",
                  abs(x["Emeas_P512"] - (1 - 1 / G)) < 0.05, f"{x['Emeas_P512']:.4f}")
            gain = f_u[("inv", lr)]["Pstar_meas_0.1"] / f_f[("inv", lr)]["Pstar_meas_0.1"]
            gain_s = f_u[("inv", lr)]["Pstar_meas_0.1"] / f_s[("inv", lr)]["Pstar_meas_0.1"]
            check(f"{g} lam {lr} folded code needs fewer samples on the invariant target", gain > 1,
                  f"P*(0.1) gain folded {gain:.2f}, symmetrized {gain_s:.2f}, |G| = {G}")
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cells", "analyse", "td", "summarize", "selftest"], required=True)
    ap.add_argument("--jobs", help="cells: file with one checkpoint path (or 'untrained arena hd seed meta_ckpt') per line")
    ap.add_argument("--data-root")
    ap.add_argument("--n-states", type=int, default=200_000)
    ap.add_argument("--out-dir")
    ap.add_argument("--cells-dir")
    ap.add_argument("--arena", choices=list(GROUPS))
    ap.add_argument("--checkpoint")
    ap.add_argument("--ideal", choices=["translation", "rotation"])
    ap.add_argument("--measured-root", help="dir holding c2v2/ and c2_maskB/")
    ap.add_argument("--max-eps", type=int, default=1000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.stage == "selftest":
        raise SystemExit(0 if selftest() else 1)
    {"cells": cells_stage, "analyse": analyse_stage, "td": td_stage, "summarize": summarize_stage}[a.stage](a)


if __name__ == "__main__":
    main()
