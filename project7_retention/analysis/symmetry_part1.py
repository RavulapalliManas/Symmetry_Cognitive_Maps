#!/usr/bin/env python3
"""Part 1 measures (Y1, Y2, Y4-Y7 of docs/brief_full_paper_20261120.md): metrics, network collection,
early plots and world pictures. Every metric has a known-answer test in
tests/project7_retention/test_symmetry_part1.py (planted positive and negative cases).

Metrics (numpy; a "code" is an array of hidden states or of per-place mean states):
  cell_perm(world, k)          the cell permutation of a rotation by k heading steps (theory.symmetry.harmonic)
  centroid_decoder(...)        nearest class mean on z-scored units, fitted on one path half, read on the other
  fold_profile(...)            position decoding modulo each group: P(decoded cell = g(true cell)) per rotation g,
                               and P(decoded cell in the G-orbit of the true cell) per subgroup G. The quotient
                               law predicts equal mass on every g of G_q and none elsewhere.
  invariant_fraction(M, perms) the trivial isotypic component of per-cell rate maps under a group: per unit
                               ||mean_g M[g]||^2 / ||M||^2 after removing the unit mean, then normalised as
                               (f - f_null) / (1 - f_null), f_null from cell-shuffled maps of the same units
                               (1: invariant, 0: no more invariant than chance). RA of the fold paper is the
                               C4 case; this form serves C2, C3 and C6 and the hexagonal lattice.
  partner_map(M, pairs, ...)   Y2: ridge map from codes at places to codes at their partners, fitted on half
                               the pairs and scored (R^2) on the other half, in the top-d principal components;
                               against the identity map and a map fitted on random pairings; eigenvalues of the
                               fitted map (a reflection-equivariant code gives eigenvalues near +1 and -1; an
                               invariant code gives the identity).
  separation(H, y)             Y4: held-out code separation of a binary latent: shrinkage LDA axis fitted on one
                               half, d' and accuracy on the other.
  direction_stats(...)         Y6: travel-direction decoding and the outbound-inbound rate-map correlation, at
                               the same position and through the track's reflection.
  srsa(M, cells)               Spearman correlation of code distance and Euclidean cell distance (sRSA).
  time_to_threshold(...)       Y7: first training step where a curve crosses a level (linear interpolation).

Network collection: collect(run_dir, world, n_paths) loads a train.py network (config.json, ckpt_<step>.pt),
runs it on held-out paths (bridge.paths, key (HELDOUT_STREAM,), as the trainer's held-out set) and returns
states and hidden states (the forward pass of pRNN_th, eval mode). Peak memory: n_paths x (T - k) x hidden x 4
bytes (200 x 195 x 500 x 4 = 78 MB) plus the per-state sums N x hidden x 8 (5 MB at N = 1,296).

CLI:
  symmetry_part1.py pictures --out DIR                     one picture per world family (layout, frames per
                                                           sense, a sample trajectory)
  symmetry_part1.py measure --experiment Y1 --runs DIR --predictions FILE --out DIR [--step final]
                                                           every network of the experiment found under DIR;
                                                           one JSON line per network; heartbeat
  symmetry_part1.py early --experiment Y1 --rows FILE --png FILE
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# ================================================================ metrics


def cell_perm(world, k: int) -> np.ndarray | None:
    """(n_cells,) the cell index reached by rotating cell c by k heading steps (None if not a symmetry
    of the cell set). Cells are indexed by the `position` latent."""
    from theory.symmetry import harmonic as hm
    g = hm.rotation_perm(world, k)
    if g is None:
        return None
    pos = world.latents['position'].label
    out = np.full(pos.max() + 1, -1, np.int64)
    out[pos] = pos[g]
    return out


def zscore_fit(X):
    mu, sd = X.mean(0), X.std(0)
    return mu, np.where(sd > 1e-8, sd, 1.0)


def centroid_decoder(Xtr, ytr, Xte, n_classes):
    """Labels of Xte by the nearest class centroid of (Xtr, ytr), units z-scored on Xtr. Classes absent from
    the training half are never predicted."""
    mu, sd = zscore_fit(Xtr)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    C = np.zeros((n_classes, A.shape[1]))
    cnt = np.bincount(ytr, minlength=n_classes)
    np.add.at(C, ytr, A)
    ok = cnt > 0
    C[ok] /= cnt[ok, None]
    d = (B ** 2).sum(1)[:, None] - 2 * B @ C.T + (C ** 2).sum(1)[None]
    d[:, ~ok] = np.inf
    return d.argmin(1)


def fold_profile(y_true, y_pred, perms: dict, groups: dict) -> dict:
    """perms: rotation name -> cell permutation; groups: subgroup name -> list of rotation names (identity
    included). Returns per rotation P(pred = g(true)) and per subgroup P(pred in G true), with n."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per = {g: float(np.mean(y_pred == p[y_true])) for g, p in perms.items()}
    mod = {}
    for G, members in groups.items():
        hit = np.zeros(len(y_true), bool)
        for g in members:
            hit |= y_pred == perms[g][y_true]
        mod[G] = float(hit.mean())
    return dict(per_rotation=per, modulo=mod, n=int(len(y_true)))


def _unit_fraction(M, perms):
    Mc = M - M.mean(0)
    avg = np.mean([Mc[p] for p in perms], 0)
    den = (Mc ** 2).sum(0)
    ok = den > 1e-12 * max(den.max(), 1e-300)
    return (avg ** 2).sum(0)[ok] / den[ok]


def invariant_fraction(M, perms, n_null: int = 20, seed: int = 0) -> dict:
    """M (n_cells, units) per-cell means; perms: the cell permutations of a group (identity included)."""
    f = _unit_fraction(M, perms)
    rng = np.random.default_rng(seed)
    null = [_unit_fraction(M[rng.permutation(len(M))], perms).mean() for _ in range(n_null)]
    f0 = float(np.mean(null))
    raw = float(f.mean())
    return dict(raw=raw, null=f0, normalised=(raw - f0) / (1 - f0) if f0 < 1 else float('nan'),
                n_units=int(len(f)), order=len(perms))


def _pca(X, d):
    mu = X.mean(0)
    U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:d]


def _r2(Y, Yhat):
    return float(1 - ((Y - Yhat) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def partner_map(M, pairs, d: int = 20, ridge: float = 1e-3, seed: int = 0, n_random: int = 10) -> dict:
    """M (n_places, units) codes; pairs (m, 2) place indices (a place, its partner). Both directions of each
    pair are used (the map of an involution is its own inverse). Split by pair, half to fit, half to test."""
    rng = np.random.default_rng(seed)
    pairs = np.asarray(pairs)
    mu, V = _pca(M, d)
    Z = (M - mu) @ V.T
    perm = rng.permutation(len(pairs))
    tr, te = pairs[perm[:len(pairs) // 2]], pairs[perm[len(pairs) // 2:]]

    def both(p):
        return np.concatenate([p[:, 0], p[:, 1]]), np.concatenate([p[:, 1], p[:, 0]])

    def fit(a, b):
        X, Y = Z[a], Z[b]
        return np.linalg.solve(X.T @ X + ridge * len(X) * np.eye(d), X.T @ Y)

    a, b = both(tr)
    W = fit(a, b)
    ta, tb = both(te)
    r2 = _r2(Z[tb], Z[ta] @ W)
    r2_id = _r2(Z[tb], Z[ta])
    rand = []
    for _ in range(n_random):
        q = rng.permutation(len(M))
        ra, rb = both(np.stack([tr[:, 0], q[tr[:, 0]]], 1))
        Wr = fit(ra, rb)
        sa, sb = both(np.stack([te[:, 0], q[te[:, 0]]], 1))
        rand.append(_r2(Z[sb], Z[sa] @ Wr))
    ev = np.linalg.eigvals(W)
    return dict(r2=r2, r2_identity=r2_id, r2_random=float(np.mean(rand)), r2_random_sd=float(np.std(rand)),
                eig_real=sorted(np.real(ev).tolist()), eig_imag_max=float(np.abs(np.imag(ev)).max()),
                n_near_minus1=int(np.sum(np.abs(ev + 1) < 0.25)), n_near_plus1=int(np.sum(np.abs(ev - 1) < 0.25)),
                d=d, n_pairs_fit=int(len(tr)), n_pairs_test=int(len(te)))


def separation(H, y, shrink: float = 0.1, seed: int = 0) -> dict:
    """H (n, units), y (n,) in {0, 1}. Random half split; LDA axis with covariance shrunk toward its diagonal."""
    H, y = np.asarray(H, float), np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    tr, te = idx[: len(y) // 2], idx[len(y) // 2:]
    if min(np.bincount(y[tr], minlength=2).min(), np.bincount(y[te], minlength=2).min()) < 2:
        return dict(dprime=float('nan'), acc=float('nan'), n=int(len(y)))
    mu, sd = zscore_fit(H[tr])
    A, B = (H[tr] - mu) / sd, (H[te] - mu) / sd
    m0, m1 = A[y[tr] == 0].mean(0), A[y[tr] == 1].mean(0)
    S = np.cov(A.T)
    S = (1 - shrink) * S + shrink * np.diag(np.diag(S)) + 1e-6 * np.eye(len(S))
    w = np.linalg.solve(S, m1 - m0)
    p, q = B @ w, A @ w
    thr = 0.5 * (q[y[tr] == 0].mean() + q[y[tr] == 1].mean())
    p0, p1 = p[y[te] == 0], p[y[te] == 1]
    pooled = np.sqrt(0.5 * (p0.var() + p1.var()))
    return dict(dprime=float((p1.mean() - p0.mean()) / pooled) if pooled > 0 else float('nan'),
                acc=float(np.mean((p > thr) == (y[te] == 1))), n=int(len(y)), n_test=int(len(te)))


def direction_stats(Mdir: np.ndarray, valid: np.ndarray, reflect: np.ndarray, H=None, ydir=None, ypos=None) -> dict:
    """Mdir (2, n_pos, units): per-position mean code for direction 0 (outbound) and 1 (inbound); valid
    (2, n_pos) bool; reflect (n_pos,) the position index of the track's reflection. Per unit Pearson r over
    positions between the two directions, at the same position and through the reflection (median over units
    with variance). H, ydir, ypos: samples for direction decoding: the centroid decoder of the joint label
    (direction, position), fitted on alternate samples, read on the others; the score is its direction
    marginal. A code folded through the reflection confuses (x, out) with (reflect x, in): chance."""
    def corr(a, b, ok):
        a, b = a[ok], b[ok]
        a, b = a - a.mean(0), b - b.mean(0)
        den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
        keep = den > 1e-12
        return float(np.median((a * b).sum(0)[keep] / den[keep])) if keep.any() else float('nan')
    same = corr(Mdir[0], Mdir[1], valid[0] & valid[1])
    refl = corr(Mdir[0], Mdir[1][reflect], valid[0] & valid[1][reflect])
    out = dict(r_same_position=same, r_reflected=refl)
    if H is not None:
        half = np.arange(len(ydir)) % 2 == 0           # alternate samples: both halves hold both directions
        npos = Mdir.shape[1]
        joint = ydir * npos + ypos
        pred = centroid_decoder(H[half], joint[half], H[~half], 2 * npos) // npos
        out['direction_acc'] = float(np.mean(pred == ydir[~half]))
    return out


def srsa(M, cells, max_pairs: int = 200_000, seed: int = 0) -> float:
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    n = len(M)
    i, j = np.triu_indices(n, 1)
    if len(i) > max_pairs:
        k = rng.choice(len(i), max_pairs, replace=False)
        i, j = i[k], j[k]
    dc = np.linalg.norm(M[i] - M[j], axis=1)
    dp = np.linalg.norm(np.asarray(cells, float)[i] - np.asarray(cells, float)[j], axis=1)
    return float(spearmanr(dc, dp)[0])


def time_to_threshold(steps, values, level) -> float:
    """First step at which `values` reaches `level`, linearly interpolated; nan if never."""
    steps, values = np.asarray(steps, float), np.asarray(values, float)
    above = np.flatnonzero(values >= level)
    if not above.size:
        return float('nan')
    i = above[0]
    if i == 0:
        return float(steps[0])
    x0, x1, y0, y1 = steps[i - 1], steps[i], values[i - 1], values[i]
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))


# ================================================================ networks
def load_network(run_dir: Path, step='final'):
    """(model, config) of a train.py network directory."""
    import torch
    from project7_retention.training import train
    cfg = json.load(open(run_dir / 'config.json'))
    lay = cfg['layout']
    obs_dim = sum(c['width'] for c in lay['obs'])
    act_dim = sum(c['width'] for c in lay['act'])
    net = train.build_net(obs_dim, act_dim, cfg['k'], cfg['hidden'], 0, cell=cfg.get('cell', train.DEFAULT_CELL))
    ck = torch.load(run_dir / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)
    net.core.load_state_dict(ck['model']) if hasattr(net, 'core') else net.load_state_dict(ck['model'])
    core = net.core if hasattr(net, 'core') else net
    core.eval()
    return core, cfg


def collect(run_dir: Path, world, n_paths: int = 200, T: int = 200, step='final', batch: int = 25,
            keep=None) -> dict:
    """Held-out states (n, T - k) and hidden states (n, T - k, H) float32 of one network on `world`. With
    keep (a function of the (b, T - k) states of a batch returning a bool mask), only the kept steps are held:
    states (m,) and hidden (m, H), so a rare event can be read on many paths (Y4: 10,000 paths) in bounded
    memory (m x H x 4 bytes)."""
    import torch
    from project7_retention.training import bridge
    core, cfg = load_network(Path(run_dir), step)
    if world.spec_hash() != cfg['spec_hash']:
        raise ValueError('world spec_hash differs from the network config')
    lay = bridge.layout(world)
    pol = cfg.get('policy', 'random_walk')
    if pol == 'random_walk':
        st, ac = bridge.paths(world, n_paths, T, (bridge.HELDOUT_STREAM,))
    else:                                   # held-out paths of the network's own training policy
        from project7_retention import rodent
        st, ac = rodent.policy_paths(world, n_paths, T, (bridge.HELDOUT_STREAM,), policy=pol)
    hs = []
    torch.manual_seed(0)
    with torch.no_grad():
        for lo in range(0, n_paths, batch):
            enc = bridge.encode(world, lay, st[lo:lo + batch], ac[lo:lo + batch], bridge.HELDOUT_STREAM, lo // batch)
            parts = []
            if enc['u8'] is not None:
                parts.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
            if enc['extra'] is not None:
                parts.append(enc['extra'])
            obs = torch.from_numpy(np.concatenate(parts, -1))
            _, h, _ = core(obs, torch.from_numpy(enc['act']))
            h = h.numpy().astype(np.float32)
            if keep is not None:
                s_b = st[lo:lo + batch, :h.shape[1]]
                m = keep(s_b)
                hs.append((s_b[m], h[m]))
            else:
                hs.append(h)
    if keep is not None:
        return dict(states=np.concatenate([a for a, _ in hs]), hidden=np.concatenate([b for _, b in hs]), config=cfg)
    H = np.concatenate(hs)
    return dict(states=st[:, :H.shape[1]], hidden=H, config=cfg)


def state_means(states, H, N):
    s, h = states.ravel(), H.reshape(-1, H.shape[-1])
    sums = np.zeros((N, h.shape[1]))
    np.add.at(sums, s, h)
    cnt = np.bincount(s, minlength=N)
    return sums, cnt


# ================================================================ per-network measures
MIN_VISITS = 5


def _halves(states):
    """Path index parity: even paths fit, odd paths test."""
    n = states.shape[0]
    return np.repeat(np.arange(n) % 2 == 0, states.shape[1])


def cell_xy(world) -> np.ndarray:
    """(n_cells, 2) Euclidean coordinates of the cells of the `position` latent (hexagonal: axial to Cartesian)."""
    v = np.array(world.latents['position'].values, float)
    if world.params.get('family') == 'hex_arena':
        q, r = v[:, 0] - world.params['R'], v[:, 1] - world.params['R']
        return np.stack([np.sqrt(3) * (q + r / 2), 1.5 * r], 1)
    return v


def sham_perms(world, perms: dict, seed: int = 0) -> dict:
    """For each rotation k != 0, a distance-matched sham: each cell x goes to a cell y outside the arena-group
    orbit of x whose distance from x is the nearest available to the distance from x to its rotation g_k(x)
    (ties broken by default_rng(seed)). Confusion with sham(x) is the generic confusion an untrained decoder makes
    at that distance, against which a merge with g_k(x) is judged."""
    xy = cell_xy(world)
    n = len(xy)
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    orbit = np.zeros((n, n), bool)
    for p in perms.values():
        orbit[np.arange(n), p] = True
    rng = np.random.default_rng(seed)
    out = {}
    for k, p in perms.items():
        if k == 0:
            continue
        sig = np.empty(n, np.int64)
        for x in range(n):
            cand = np.flatnonzero(~orbit[x])
            gap = np.abs(D[x, cand] - D[x, p[x]])
            best = cand[gap <= gap.min() + 1e-9]
            sig[x] = best[int(rng.integers(len(best)))]
        out[k] = sig
    return out


def measure_fold(world, states, H) -> dict:
    """Y1 (and the Y5 control): position decoding modulo each subgroup of the arena's rotations, the fold mass
    on G_q and outside it, invariant fractions, sRSA, and for square arenas the fold paper's RA and SCI."""
    from theory.symmetry import harmonic as hm
    gr = hm.groups(world)
    perms = {k: cell_perm(world, k) for k in gr['arena']}
    pos = world.latents['position'].label[states].ravel()
    X = H.reshape(-1, H.shape[-1])
    fit = _halves(states)
    pred = centroid_decoder(X[fit], pos[fit], X[~fit], world.latents['position'].K)
    order = len(gr['arena'])
    subgroups = {f'C{m}': [k for k in gr['arena'] if (k * m) % gr['H'] == 0] for m in range(1, order + 1)
                 if order % m == 0}
    subgroups = {g: v for g, v in subgroups.items() if len(v) == int(g[1:])}
    fp = fold_profile(pos[~fit], pred, perms, subgroups)
    fp['per_rotation_sham'] = {k: float(np.mean(pred == sg[pos[~fit]])) for k, sg in sham_perms(world, perms).items()}
    c = fp['per_rotation']
    e = c[0]
    q = [k for k in gr['quotient'] if k != 0]
    off = [k for k in gr['arena'] if k not in gr['quotient']]
    sums, cnt = state_means(world.latents['position'].label[states], H, world.latents['position'].K)
    ok = cnt >= MIN_VISITS
    M = sums / np.maximum(cnt, 1)[:, None]
    out = dict(groups=gr, fold=fp, F_q=float(np.mean([c[k] for k in q]) / e) if q and e > 0 else float('nan'),
               off_quotient=float(np.sum([c[k] for k in off]) / e) if e > 0 else float('nan'),
               cells_visited=int(ok.sum()), n_cells=int(len(ok)))
    if ok.all():
        out['invariant_fraction'] = {g: invariant_fraction(M, [perms[k] for k in v]) for g, v in subgroups.items()
                                     if len(v) > 1}
    cells = np.array(world.latents['position'].values)
    out['srsa'] = srsa(M[ok], cells[ok])
    if world.params['family'] == 'arena' and ok.all():
        from project5_symmetry.analysis import isotypic
        from project5_symmetry.evaluation import metrics
        P = isotypic.isotypic_spectrum(X, world.pose[states.ravel(), :2])
        out['RA'] = float(isotypic.ra_from_spectrum(P))
        for k in (1, 2):
            if k in gr['arena']:
                pairs = [(tuple(cells[i]), tuple(cells[perms[k][i]])) for i in range(len(cells))]
                out[f'SCI_rot{90 * k}'] = float(metrics.sci(M, cells.astype(float), pairs))
    return out


def measure_partners(world, states, H, latents=('mirror', 'half_turn', 'reflection_class')) -> dict:
    """Y2 and Y5: partner_map on per-state mean codes for every two-member twin latent present."""
    sums, cnt = state_means(states, H, world.N)
    M = sums / np.maximum(cnt, 1)[:, None]
    out = {}
    for k in latents:
        if k not in world.latents:
            continue
        pr = twin_pairs(world.latents[k])
        pr = pr[(cnt[pr[:, 0]] >= MIN_VISITS) & (cnt[pr[:, 1]] >= MIN_VISITS)]
        if len(pr) >= 20:
            out[k] = partner_map(M, pr)
    return out


def measure_graded(world, states, H) -> dict:
    """Y4: separation of last_room at the prediction steps (timer j = L - 1)."""
    L = world.params['L']
    j = world.latents['timer'].label[states] - 1
    room = world.latents['last_room'].label[states]
    sel = (j == L - 1) & (room < 2)
    return dict(separation=separation(H[sel], room[sel]), n_prediction_steps=int(sel.sum()))


def _loop_direction(world):
    """(N,) 0 for clockwise travel (on screen: E on the top row, S on the right column, W on the bottom row,
    N on the left column), 1 for counter-clockwise, -1 at corners and for headings across the ring."""
    c, r, h = world.pose.T
    W, Hh = world.params['width'], world.params['height']
    cw = np.full(world.N, -1)
    cw = np.where((r == 1) & (c > 1) & (c < W), 0, cw)
    cw = np.where((c == W) & (r > 1) & (r < Hh), 1, cw)
    cw = np.where((r == Hh) & (c > 1) & (c < W), 2, cw)
    cw = np.where((c == 1) & (r > 1) & (r < Hh), 3, cw)
    return np.where(cw < 0, -1, np.where(h == cw, 0, np.where(h == (cw + 2) % 4, 1, -1)))


def measure_track(world, states, H) -> dict:
    """Y6: direction decoding and outbound-inbound correlations; position = cell, reflection = c -> W + 1 - c."""
    fam = world.params['family']
    h = world.pose[:, 2]
    d = np.where(h == 0, 0, np.where(h == 2, 1, -1)) if fam == 'track_linear' else _loop_direction(world)
    pos_lab = world.latents['position'].label
    cells = world.latents['position'].values
    width = world.params['length'] if fam == 'track_linear' else world.params['width']
    idx = {tuple(x): i for i, x in enumerate(cells)}
    reflect = np.array([idx[(width + 1 - c, r)] for c, r in cells])
    n_pos = len(cells)
    s = states.ravel()
    X = H.reshape(-1, H.shape[-1])
    keep = d[s] >= 0
    ydir, ypos = d[s][keep], pos_lab[s][keep]
    Mdir = np.zeros((2, n_pos, X.shape[1]))
    cnt = np.zeros((2, n_pos))
    np.add.at(Mdir, (ydir, ypos), X[keep])
    np.add.at(cnt, (ydir, ypos), 1)
    Mdir /= np.maximum(cnt, 1)[..., None]
    out = direction_stats(Mdir, cnt >= MIN_VISITS, reflect, X[keep], ydir, ypos)
    out['partners'] = measure_partners(world, states, H)
    return out


MEASURES = {'Y1': measure_fold, 'Y2': measure_partners, 'Y4': measure_graded, 'Y5': None, 'Y6': measure_track,
            'Y7': measure_fold}


Y4_PATHS = 10_000


def measure_network(run_dir: Path, world, experiment: str, step='final', n_paths: int = 200) -> dict:
    if experiment == 'Y4':
        L = world.params['L']
        j, room = world.latents['timer'].label - 1, world.latents['last_room'].label
        col = collect(run_dir, world, Y4_PATHS, step=step, batch=100,
                      keep=lambda s: (j[s] == L - 1) & (room[s] < 2))
        return dict(run=str(run_dir), tag=col['config']['world'], seed=col['config']['seed'], step=step,
                    spec_hash=col['config']['spec_hash'], n_paths=Y4_PATHS,
                    **measure_graded(world, col['states'][:, None], col['hidden'][:, None]))
    col = collect(run_dir, world, n_paths, step=step)
    st, H = col['states'], col['hidden']
    if experiment == 'Y5':
        res = measure_partners(world, st, H) if world.params['family'] == 'mirror' else measure_fold(world, st, H)
    else:
        res = MEASURES[experiment](world, st, H)
    out = dict(run=str(run_dir), tag=col['config']['world'], seed=col['config']['seed'], step=step,
               spec_hash=col['config']['spec_hash'], n_paths=n_paths, policy=col['config'].get('policy', 'random_walk'))
    if out['policy'] != 'random_walk':       # held-out paths come from this file; it must match the training copy
        import hashlib
        from project7_retention import rodent
        out['rodent_sha256'] = hashlib.sha256(Path(rodent.__file__).read_bytes()).hexdigest()
    return dict(out, **res)


def run_measure(experiment: str, runs: Path, predictions: Path, out: Path, step='final', seeds=None):
    """Every network directory under runs/ whose config names a tag of the prediction file (and, with seeds, whose
    config seed is in that set)."""
    from project7_retention.training import bridge
    entries = json.load(open(predictions))['entries']
    out.mkdir(parents=True, exist_ok=True)
    target = out / f'{experiment}_{step}.jsonl'
    done = set()
    if target.exists():
        done = {(json.loads(l)['run']) for l in open(target)}
    worlds = {}
    import glob
    cfgs = sorted({Path(c) for root in glob.glob(str(runs)) for c in Path(root).rglob('config.json')})
    for cfg in cfgs:                       # runs may be a glob: ~/symm/results/project7/gpu_mirror_*/runs/<ID>
        rd_ = cfg.parent
        c = json.load(open(cfg))
        if c.get('world') not in entries or str(rd_) in done or not (rd_ / f'ckpt_{step}.pt').exists():
            continue
        if seeds is not None and int(c.get('seed', -1)) not in seeds:
            continue
        if c['world'] not in worlds:
            worlds[c['world']] = bridge.world_from_entry(entries[c['world']]['document'])
        row = measure_network(rd_, worlds[c['world']], experiment, step)
        with open(target, 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')
        (out / f'HEARTBEAT_{experiment}_{step}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {rd_}\n')


# ================================================================ pictures
def _trajectory(world, T=60, seed=1, policy=None):
    from project7_retention.policies import RandomWalk
    return world.sample_paths(policy or RandomWalk(), 1, T, seed)


def _cell_colours(world) -> dict:
    """(col, row) -> RGB in [0, 1] of the landmark tiles; plain floor is light grey."""
    from project7_retention.pomdp import layouts as lo, symmetry_worlds as sw
    fam = world.params['family']
    if fam == 'hex_arena':
        R = world.params['R']
        tiles = sw.hex_tiles(world.params['symmetry'], R)
        return {(q + R, r + R): np.array(sw.HEX_COLOURS[c]) / 115.0 for (q, r), c in tiles.items()}
    if fam in ('track_linear', 'track_loop'):
        p = world.params
        _, _, tiles = sw._track_tables(fam, p.get('length', p.get('width')), p.get('height', 0), p['seed'])
        return {(c, r): np.clip(np.array(v) / 0.45, 0, 1) for (r, c), v in tiles.items()}
    if fam in lo.FAMILIES:
        q = {k: v for k, v in world.params.items() if k != 'family'}
        m = lo.landmark_map(fam, **q)
        return {(int(c) + 1, int(r) + 1): np.clip(np.array(lo.COLOURS[m[r, c] - 1]) / 0.45, 0, 1)
                for r, c in zip(*np.nonzero(m > 0))}
    return {}


def world_picture(world, path, title, policy=None, n_frames=4, seed=1):
    """Layout (cells coloured by the mean view of their states), frames of every sense along a sample path,
    and the path itself."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frames = None
    if world.params['family'] == 'graded_lag':     # a path with a delivered payoff: frames around cue and payoff
        L = world.params['L']
        j = world.latents['timer'].label - 1
        for sd in range(seed, seed + 400):
            st, ac = _trajectory(world, 600, sd, policy)
            cue = np.flatnonzero(j[st[0]] == 0)
            if cue.size and cue[0] + L < st.shape[1]:
                t0 = int(cue[0])
                frames = [max(t0 - 1, 0), t0, t0 + L - 1, t0 + L]
                seed = sd
                break
        st, ac = st[:, :frames[-1] + 3], ac[:, :frames[-1] + 2]
    else:
        st, ac = _trajectory(world, 60, seed, policy)
    obs = world.observe(st, ac, seed)
    pose = world.pose
    chans = sorted(world.channels)
    fig = plt.figure(figsize=(3.2 * (1 + n_frames), 2.6 * (1 + len(chans))))
    gs = fig.add_gridspec(1 + len(chans), 1 + n_frames)
    ax = fig.add_subplot(gs[:, 0])
    hexw = world.params.get('family') == 'hex_arena'

    def xy(c, r):
        if hexw:
            R = world.params['R']
            q, rr = c - R, r - R
            return np.sqrt(3) * (q + rr / 2), 1.5 * rr
        return c, r
    colours = _cell_colours(world)
    for c, r in {(int(c), int(r)) for c, r, _ in pose.tolist()}:
        x, y = xy(c, r)
        ax.scatter([x], [y], s=120 if hexw else 60, c=[colours.get((c, r), np.array([0.85, 0.85, 0.85]))],
                   marker='h' if hexw else 's', edgecolors='0.5', linewidths=0.3)
    tx = [xy(*pose[s][:2]) for s in st[0]]
    ax.plot([p[0] for p in tx], [p[1] for p in tx], '-', color='tab:orange', lw=1.2)
    ax.plot(*tx[0], 'o', color='tab:green')
    ax.plot(*tx[-1], 'x', color='tab:red')
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title(title, fontsize=7, wrap=True)
    ax.axis('off')
    if frames is None:
        frames = np.linspace(0, len(st[0]) - 1, n_frames).astype(int)
    for row, ch in enumerate(chans):
        for j, t in enumerate(frames):
            a = fig.add_subplot(gs[row, 1 + j])
            o = np.asarray(obs[ch][0, t], float).ravel()
            if ch == 'vision' and o.size == 147:
                img = o.reshape(7, 7, 3)
                a.imshow(np.clip(img / max(img.max(), 1e-9), 0, 1))
            elif o.size == 1 and np.issubdtype(np.asarray(obs[ch]).dtype, np.integer):
                a.text(0.5, 0.5, f'symbol {int(o[0])}', ha='center', va='center')
            else:
                a.bar(np.arange(o.size), o, color='0.3')
                a.set_ylim(min(-1.0, float(o.min())), max(1.0, float(o.max())))
                a.axhline(0, color='0.6', lw=0.5)
            c, r, h = pose[st[0, t]]
            a.set_title(f'{ch}, t = {t}, cell ({c}, {r}), h {h}', fontsize=7)
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


FAMILY_PICTURES = {
    'hex_arena': [('hex_arena', dict(symmetry=s, hd='harmonic1')) for s in ('C1', 'C2', 'C3', 'C6')],
    'graded_lag': [('graded_lag', dict(L=2, mu=0.5)), ('graded_lag', dict(L=16, mu=0.5))],
    'track_linear': [('track_linear', dict(hd='const'))],
    'track_loop': [('track_loop', dict(hd='const'))],
    'mirror_turning_bias': [('mirror', dict(hd='const'))],
}


def pictures(out: Path):
    from project7_retention.pomdp import layouts as lo, symmetry_worlds as sw
    made = []
    for fam, items in FAMILY_PICTURES.items():
        for i, (f, kw) in enumerate(items):
            w = lo.make(f, **kw)
            pol = sw.TurningBias(1.0) if fam == 'mirror_turning_bias' else (
                sw.Shuttle(w) if fam.startswith('track') else None)
            name = fam if len(items) == 1 else f'{fam}_{i}'
            p = out / f'{name}.png'
            world_picture(w, p, f'{w.name}; policy {getattr(pol, "name", "random_walk")}', policy=pol)
            made.append(str(p))
    return made


# ================================================================ oracle sheets
def flip_views(V):
    """Left-right flip of 7 x 7 x 3 egocentric views (N, 147): the view of a mirror twin (tested on the
    mirror arena: exact on 648 of 648 pairs)."""
    return np.flip(np.asarray(V).reshape(-1, 7, 7, 3), axis=2).reshape(len(V), -1)


def twin_pairs(latent):
    """(m, 2) state pairs of a two-member twin class of `latent` (larger classes give every pair)."""
    out = []
    order = np.argsort(latent.base, kind='stable')
    for g in np.split(order, np.flatnonzero(np.diff(latent.base[order])) + 1):
        out += [(g[i], g[j]) for i in range(len(g)) for j in range(i + 1, len(g))]
    return np.array(out, np.int64).reshape(-1, 2)


def equivariance_defect(world, probs, latent='mirror', ks=(1, 5)) -> dict:
    """Mean over the twin pairs (s, g s) of || P^k O_vision (g s) - flip(P^k O_vision (s)) ||^2 / D, the
    expected view k steps ahead. 0 when the policy commutes with the reflection (left and right swapped)."""
    P = world.policy_matrix(probs)
    O = world.channels['vision'].mean()
    pr = twin_pairs(world.latents[latent])
    out, G = {}, O.copy()
    for k in range(1, max(ks) + 1):
        G = P @ G
        if k in ks:
            d = G[pr[:, 1]] - flip_views(G[pr[:, 0]])
            out[k] = float((d ** 2).sum(1).mean() / O.shape[1])
    return dict(defect=out, n_pairs=int(len(pr)))


def equivalent_fraction(world, probs, latent, h_max=400) -> dict:
    """Fraction of the latent's twin pairs that are predictively equivalent (same bisimulation block, labels
    = every state channel, inputs included)."""
    from project7_retention.pomdp import derived
    label = derived.emission_code(world, derived.channel_names(world, include_inputs=True))
    bis = derived.bisimulation(world, probs, label, h_max=h_max)
    blk = bis['rounds'][-1]
    pr = twin_pairs(world.latents[latent])
    return dict(frac_equivalent=float(np.mean(blk[pr[:, 0]] == blk[pr[:, 1]])) if len(pr) else float('nan'),
                n_pairs=int(len(pr)), converged=bool(bis['converged']), n_blocks=int(blk.max()) + 1)


def world_sheet(world, policy=None, latents=None, n=200, T=200, seed=0, ks=(1, 5)) -> dict:
    """Which places are predictively equivalent, the ideal-observer bound, the predictive value and the delay
    of every symmetry latent, under `policy` (None: the paper's random walk)."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.symmetry_worlds import WALK
    pol = policy or RandomWalk()
    probs = policy.probs(world) if policy is not None else np.array(WALK)
    latents = latents or [k for k in world.latents if k not in ('position', 'heading')]
    states, actions = world.sample_paths(pol, n, T, seed)
    obs = world.observe(states, actions, seed)
    res = oracle.run(world, probs, states, obs, latents=latents, ks=ks)
    out = dict(name=world.name, params=world.params, spec_hash=world.spec_hash(), N=world.N,
               policy=getattr(pol, 'name', 'random_walk'), n=n, T=T, seed=seed, latents={})
    for k in latents:
        r = res[k]
        out['latents'][k] = dict(
            bound=dict(mean=float(r['bound'].mean()), late=float(r['bound'][:, T // 2:].mean()), n=int(r['bound'].size)),
            value={kk: float(v.mean()) for kk, v in r['value'].items()},
            delay=oracle.delay_table(res, k), equivalence=equivalent_fraction(world, probs, k))
        if k == 'mirror' and world.channels['vision'].mean().shape[1] == 147:
            out['latents'][k]['equivariance_defect'] = equivariance_defect(world, probs, k)
    return out


# ================================================================ prediction files (light rule)
SEEDS = [20, 21, 22, 23, 24]
TRAIN = dict(hidden=500, k=5, n_steps=80_000, log_ckpts=20, init='seed', source='online', seeds=SEEDS)
SQUARE_HD = [('full', {}), ('absent', {}), ('harmonic1', {}), ('harmonic2', {}), ('harmonic4', {}),
             ('harmonic1', {'hd_sigma': 2.0})]
HEX_HD = ('harmonic1', 'harmonic2', 'harmonic3', 'harmonic6')
Y4_MU = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)
Y5_BIAS = (0.0, 0.25, 0.5, 0.75, 1.0)
Y7_PRE = (10_000, 40_000, 160_000)
Y7_POST = 40_000


def _entry(tag, family, training=None, **params):
    from project7_retention.pomdp import layouts as lo
    w = lo.make(family, **params)
    return tag, dict(document=dict(params=dict(w.params), spec_hash=w.spec_hash(), tag=tag),
                     training=dict(TRAIN, **(training or {})))


def prediction_documents() -> dict:
    """The six light prediction files (brief: direction, one primary measure, seeds), with trainer entries."""
    docs = {}
    e = []
    for sym in ('s1', 's2', 's4'):
        for hd, extra in SQUARE_HD:
            e.append(_entry(f'Y1_{sym}_{hd}' + ('_noisy' if extra else ''), 'arena', symmetry=sym, hd=hd, **extra))
    for sym in sw_symmetries():
        for hd in HEX_HD:
            e.append(_entry(f'Y1_hex{sym}_{hd}', 'hex_arena', symmetry=sym, hd=hd))
    e.append(_entry('Y1_hexC6_harmonic4', 'hex_arena', symmetry='C6', hd='harmonic4'))
    docs['Y1'] = dict(
        experiment='Y1', title='Harmonic head direction: the quotient by 360/n intersected with the arena group',
        direction='In every condition the network folds exactly the rotations of G_q = G_arena ∩ G_hd: fold mass '
                  'F_q >= 0.5 where |G_q| > 1 and off-quotient mass <= 0.1 everywhere. Decisive cells: hex C2 x n = 3 '
                  'and hex C3 x n = 2, where the arena and the input are each symmetric but G_q is trivial: F_arena <= 0.1.',
        primary_measure='fold_profile on held-out paths (centroid decoder of the cell, symmetry_part1.fold_profile): '
                        'F_q = mean over g in G_q minus identity of P(decoded = g true) / P(decoded = true); off-quotient '
                        'mass = sum over rotations outside G_q of P(decoded = g true) / P(decoded = true). Unit: network.',
        secondary=['invariant_fraction under G_q and under G_arena', 'PAA, RA, SCI, sRSA (square arenas, published code)',
                   'position decoding modulo each subgroup'],
        seeds=SEEDS, oracle='theory/symmetry/run_checks.py harmonic: 51 of 51 worlds, classes = G_q orbits',
        policies='random walk; the rodent-like policy goes in a separate file when policies/rodent.py exists',
        notes=['harmonic6 on the square arena is the table of harmonic2 (tested), so it is not trained twice; '
               'n = 6 and C3, C6 run on the hexagonal lattice (6 headings)'])
    docs['Y1']['entries'] = dict(e)
    e = [_entry('Y2_mirror_const', 'mirror', hd='const'), _entry('Y2_rectangle_const', 'rectangle', hd='const'),
         _entry('Y2_arena_s2_const', 'arena', symmetry='s2', hd='const')]
    docs['Y2'] = dict(
        experiment='Y2', title='Invariance against equivariance',
        direction='Mirror twins (mirror arena; reflection pairs of the rectangle): equivariant codes, fitted partner '
                  'map R^2 >= identity R^2 + 0.2 and at least one eigenvalue within 0.25 of -1. Half-turn twins '
                  '(arena s2; rectangle): invariant codes, identity R^2 within 0.1 of the fitted R^2. Random pairings '
                  'below both.',
        primary_measure='partner_map on per-state mean codes (20 principal components, half the twin pairs to fit, '
                        'half to test): fitted R^2 minus identity R^2, and the eigenvalues of the fitted map. Unit: network.',
        seeds=SEEDS, oracle='mirror twins: views are exact left-right flips (648 of 648 pairs); half-turn twins: equal views')
    docs['Y2']['entries'] = dict(e)
    e = [_entry(f'Y4_L{L}_mu{mu:g}', 'graded_lag', L=L, mu=mu, sigma0=0.5) for L in (2, 16) for mu in Y4_MU]
    docs['Y4'] = dict(
        experiment='Y4', title='Approximate symmetry: graded cue (equal structure on both sides) at two delays',
        direction='Code separation of last_room at the prediction step rises with cue strength from merged (mu = 0) '
                  'to separate; the boundary (cue strength at half the maximal separation) is higher at L = 16 than '
                  'at L = 2 in at least 4 of 5 seeds.',
        primary_measure='separation d\' of last_room at the prediction step (timer j = L - 1) on held-out paths '
                        '(symmetry_part1.separation), normalised by its value at mu = 2; boundary = interpolated mu at 0.5.',
        seeds=SEEDS, oracle='theory/symmetry/run_checks.py rd: V_1 at the prediction step per (L, mu); x^2 = V_1',
        notes=['d\' of one cue observation = 2 mu / sigma0 = 0, 0.25, 0.5, 1, 2, 4, 8',
               'value at the prediction step does not depend on L (section 20 of the ledger), so L changes the delay only'])
    docs['Y4']['entries'] = dict(e)
    e = [_entry(f'Y5_mirror_bias{b:g}', 'mirror', training=dict(policy=dict(name='turning_bias', bias=b)), hd='const')
         for b in Y5_BIAS]
    e += [_entry(f'Y5_arena_s2_bias{b:g}', 'arena', training=dict(policy=dict(name='turning_bias', bias=b)),
                 symmetry='s2', hd='const') for b in (0.0, 1.0)]
    docs['Y5'] = dict(
        experiment='Y5', title='Symmetry broken by movement alone',
        direction='The mirror equivariance degrades as the turning bias grows: the fitted partner-map R^2 of mirror '
                  'twins falls monotonically over bias 0 to 1 (Spearman < 0 in at least 4 of 5 seeds). Control: the '
                  'half-turn fold of arena s2 (a rotation keeps left and right) does not change with bias 1.',
        primary_measure='partner_map fitted R^2 of mirror twins against bias; control: fold_profile F_q of arena s2.',
        seeds=SEEDS, needs=['trainer policy hook: training.policy = {name: turning_bias, bias} '
                            '(project7_retention.pomdp.symmetry_worlds.TurningBias; Markov, probs(world))'],
        notes=['the C4 arena with the rodent home base waits for policies/rodent.py (another workstream)'])
    docs['Y5']['entries'] = dict(e)
    e = []
    for fam in ('track_linear', 'track_loop'):
        for hd in ('const', 'full'):
            e.append(_entry(f'Y6_{fam}_{hd}_walk', fam, hd=hd))
            e.append(_entry(f'Y6_{fam}_{hd}_shuttle', fam, training=dict(policy=dict(name='shuttle', eps=0.05)), hd=hd))
    docs['Y6'] = dict(
        experiment='Y6', title='Symmetry in time: linear track and loop track',
        direction='Linear track, uninformative heading: outbound at x and inbound at length + 1 - x share a code '
                  '(r_reflected >= 0.8, direction decoding near chance at reflected positions); with full heading '
                  'the codes split (r_reflected < 0.5). Loop track: mirror-equivariant direction codes (direction '
                  'decoding >= 0.9 under both headings; partner map with eigenvalues near -1).',
        primary_measure='direction_stats: r_reflected (outbound-inbound rate-map correlation through the reflection) '
                        'and direction decoding accuracy.',
        seeds=SEEDS, needs=['trainer policy hook for the *_shuttle entries: training.policy = {name: shuttle, eps} '
                            '(symmetry_worlds.Shuttle(world, eps))'])
    docs['Y6']['entries'] = dict(e)
    e = []
    for pre in Y7_PRE:
        t, d = _entry(f'Y7_pre{pre // 1000}k', 'arena', training=dict(
            n_steps=pre + Y7_POST, log_ckpts=40,
            switch=dict(at_step=pre, to=_entry('Y7_break', 'arena', symmetry='s4', hd='full')[1]['document'])),
            symmetry='s4', hd='const')
        e.append((t, d))
    e.append(_entry('Y7_pre0k', 'arena', training=dict(n_steps=Y7_POST, log_ckpts=40), symmetry='s4', hd='full'))
    docs['Y7'] = dict(
        experiment='Y7', title='Unfolding after a symmetry breaks',
        direction='Time to separate after the break grows with the symmetric training before it (10k < 40k < 160k; '
                  'Spearman > 0 over the 15 networks, and pre0k fastest).',
        primary_measure='updates after the break until the held-out quarter-turn fold mass F_q (C4) falls below half '
                        'its pre-break value (symmetry_part1.time_to_threshold on log-spaced checkpoints).',
        seeds=SEEDS, needs=['trainer world switch: training.switch = {at_step, to: document}; the networks continue '
                            'from their own weights and optimiser state on the new world'],
        notes=['the break is the compass switched on (hd const -> full) in the C4 arena: the heading resolves the '
               'quarter turn at once and pays at the next views; the input graph is unchanged (hd block of 4 columns)',
               'a visual alternative (tint C4 -> C1) depends on the Y3 tint option and changes the view encoding'])
    docs['Y7']['entries'] = dict(e)
    return docs


def extra_documents() -> dict:
    """Prediction files written after the first six (never edited; each gets its own name)."""
    e = [_entry('Y5b_s4_const_home_corner', 'arena', training=dict(policy='rodent_home_corner'), symmetry='s4', hd='const'),
         _entry('Y5b_s4_const_rodent', 'arena', training=dict(policy='rodent'), symmetry='s4', hd='const'),
         _entry('Y5b_s4_const_walk', 'arena', symmetry='s4', hd='const')]
    doc = dict(
        experiment='Y5b', title='Symmetry broken by movement alone: home base in one corner of the C4 arena',
        direction='Under an uninformative heading the quarter-turn fold is present with the random walk and with '
                  'the default rodent policy (home = start cell, uniform, so rotated places are treated alike): '
                  'F_q >= 0.5. With the home fixed in one corner (rodent_home_corner) the fold weakens: F_q at most '
                  'half its value under the default rodent policy, in at least 4 of 5 seeds.',
        primary_measure='fold_profile F_q under C4 (mean over the three non-identity quarter turns of P(decoded = g '
                        'true) / P(decoded = true)), held-out paths of the same policy, per network.',
        seeds=SEEDS,
        oracle='no exact bound: the rodent policy is not Markov in the world state (continuous agent, home-base state '
               'machine), so the oracle cannot filter under it. The world-level quantity is the twin-pair action leak '
               '(rodent.twin_test; Part 4 workstream, leak_v5)',
        notes=['policy strings are passed by the trainer to rodent.policy_paths (Part 4 workstream, 20 November 2026)',
               'heading const: under the full compass the quarter_turn bound is 1.000 for every policy, so the effect '
               'can only show without it'])
    doc['entries'] = dict(e)
    return {'Y5b': doc}


def write_extra(out_dir: Path, names) -> list:
    import hashlib
    made = []
    docs = extra_documents()
    for name in names:
        p = Path(out_dir) / f'{name}.json'
        if p.exists():
            raise FileExistsError(f'{p} exists; a prediction file is never edited')
        d = dict(docs[name], written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 rule='light (brief 20 Nov 2026)', defaults=TRAIN)
        d['content_sha256'] = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
        with open(p, 'x') as f:
            json.dump(d, f, indent=1, sort_keys=True, default=str)
        p.chmod(0o444)
        made.append(str(p))
    return made


def sw_symmetries():
    from project7_retention.pomdp.symmetry_worlds import HEX_SYMMETRIES
    return HEX_SYMMETRIES


def write_predictions(out_dir: Path) -> list:
    import hashlib
    made = []
    for name, d in prediction_documents().items():
        p = Path(out_dir) / f'{name}.json'
        if p.exists():
            raise FileExistsError(f'{p} exists; a prediction file is never edited')
        d = dict(d, written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), rule='light (brief 20 Nov 2026)',
                 defaults=TRAIN)
        body = json.dumps(d, sort_keys=True, default=str)
        d['content_sha256'] = hashlib.sha256(body.encode()).hexdigest()
        with open(p, 'x') as f:
            json.dump(d, f, indent=1, sort_keys=True, default=str)
        p.chmod(0o444)
        made.append(str(p))
    return made


SHEET_WORLDS = [
    ('Y2_mirror_const', 'mirror', dict(hd='const'), None),
    ('Y2_rectangle_const', 'rectangle', dict(hd='const'), None),
    ('Y2_arena_s2_const', 'arena', dict(symmetry='s2', hd='const'), None),
    *[(f'Y5_mirror_bias{b:g}', 'mirror', dict(hd='const'), ('turning_bias', b)) for b in Y5_BIAS],
    *[(f'Y5_arena_s2_bias{b:g}', 'arena', dict(symmetry='s2', hd='const'), ('turning_bias', b)) for b in (0.0, 1.0)],
    *[(f'Y6_{f}_{hd}_{p}', f, dict(hd=hd), (('shuttle', 0.05) if p == 'shuttle' else None))
      for f in ('track_linear', 'track_loop') for hd in ('const', 'full') for p in ('walk', 'shuttle')],
]


def run_sheets(out: Path, only=None):
    from project7_retention.pomdp import layouts as lo, symmetry_worlds as sw
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'sheets.jsonl'
    for tag, fam, kw, pol in SHEET_WORLDS:
        if only and tag not in only:
            continue
        w = lo.make(fam, **kw)
        policy = None if pol is None else (sw.TurningBias(pol[1]) if pol[0] == 'turning_bias' else sw.Shuttle(w, pol[1]))
        t0 = time.time()
        row = dict(tag=tag, **world_sheet(w, policy))
        row['seconds'] = time.time() - t0
        with open(target, 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')
        (out / 'HEARTBEAT_sheets').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {tag}\n')
    (out / 'DONE_sheets').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')


# ================================================================ oracle table and figure
def _rows_jsonl(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def aggregate(res: Path) -> list:
    """Long table (experiment, key, quantity, value, n, source) from theory/harmonic.jsonl, theory/rd.jsonl and
    sheets/sheets.jsonl under the results directory `res`."""
    rows = []
    H = _rows_jsonl(res / 'theory' / 'harmonic.jsonl')
    for r in H:
        p, c = r['params'], r['check']
        key = f"{p['family']}_{p['symmetry']}_{p['hd']}" + ('_noisy' if p.get('hd_sigma') else '')
        for q, v in (('order_arena', len(c['groups']['arena'])), ('order_hd', len(c['groups']['hd'])),
                     ('order_quotient', c['order_quotient']), ('n_blocks', c['n_blocks']), ('n_orbits', c['n_orbits']),
                     ('orbit_pairs_split', c['orbit_pairs_split']), ('extra_merges', c['extra_merges']),
                     ('holds', int(c['holds']))):
            rows.append(dict(experiment='Y1', key=key, quantity=q, value=v, n=c['N'], source='theory/harmonic.jsonl'))
        if r['late_bound']:
            lb = r['late_bound']
            rows.append(dict(experiment='Y1', key=key, quantity='late_bound', value=lb['mean_late'], n=lb['n_steps'],
                             source='theory/harmonic.jsonl'))
            rows.append(dict(experiment='Y1', key=key, quantity='late_bound_predicted', value=lb['predicted_asymptote'],
                             n=lb['n_steps'], source='theory/harmonic.jsonl'))
    if H:
        rows.append(dict(experiment='Y1', key='all', quantity='worlds', value=len(H), n=len(H),
                         source='theory/harmonic.jsonl'))
        rows.append(dict(experiment='Y1', key='all', quantity='worlds_holding', value=sum(r['check']['holds'] for r in H),
                         n=len(H), source='theory/harmonic.jsonl'))
    for r in _rows_jsonl(res / 'theory' / 'rd.jsonl'):
        key = f"L{r['L']}_mu{r['mu']:g}"
        for q in ('d_prime', 'n_events', 'v1_pred_mean', 'vk_all_mean', 'x2_minus_v1_max', 'tau_c_closed',
                  'tau_c_closed_centred', 'tau_c_anneal'):
            if q in r:
                rows.append(dict(experiment='Y4', key=key, quantity=q, value=r[q], n=r['n_events'],
                                 source='theory/rd.jsonl'))
    for r in _rows_jsonl(res / 'sheets' / 'sheets.jsonl'):
        for lat, v in r['latents'].items():
            k = f"{r['tag']}:{lat}"
            src = 'sheets/sheets.jsonl'
            rows += [dict(experiment=r['tag'][:2], key=k, quantity='bound', value=v['bound']['mean'], n=v['bound']['n'],
                          source=src),
                     dict(experiment=r['tag'][:2], key=k, quantity='late_bound', value=v['bound']['late'],
                          n=v['bound']['n'] // 2, source=src),
                     dict(experiment=r['tag'][:2], key=k, quantity='V1', value=v['value']['1'], n=v['bound']['n'], source=src),
                     dict(experiment=r['tag'][:2], key=k, quantity='frac_equivalent',
                          value=v['equivalence']['frac_equivalent'], n=v['equivalence']['n_pairs'], source=src)]
            if 'equivariance_defect' in v:
                for kk, d in v['equivariance_defect']['defect'].items():
                    rows.append(dict(experiment=r['tag'][:2], key=k, quantity=f'defect_k{kk}', value=d,
                                     n=v['equivariance_defect']['n_pairs'], source=src))
    return rows


def write_table(rows, path: Path):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['experiment', 'key', 'quantity', 'value', 'n', 'source'])
        w.writeheader()
        w.writerows(rows)


def oracle_figure(res: Path, png: Path):
    """Four panels from the oracle results: (a) Y1 late bound against 1 / |G_q ∩ C_m|; (b) Y5 equivariance
    defect against turning bias, with the half-turn control; (c) Y4 value at the prediction step against d'
    at both delays; (d) Y4 rate-distortion split amplitude against V / V*."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    H = _rows_jsonl(res / 'theory' / 'harmonic.jsonl')
    R = _rows_jsonl(res / 'theory' / 'rd.jsonl')
    S = {r['tag']: r for r in _rows_jsonl(res / 'sheets' / 'sheets.jsonl')}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    a = ax[0]
    for r in H:
        if not r['late_bound']:
            continue
        lb = r['late_bound']
        hexw = r['params']['family'] == 'hex_arena'
        a.scatter(lb['predicted_asymptote'], lb['mean_late'], marker='h' if hexw else 's',
                  c='tab:orange' if hexw else 'tab:blue', s=30, alpha=0.7)
    a.plot([0, 1], [0, 1], color='0.6', lw=0.8)
    a.set_xlabel('predicted 1 / |G_q ∩ C_m|')
    a.set_ylabel('ideal-observer bound, t >= 150')
    a.set_title(f'a  Y1: quotient law, {sum(r["check"]["holds"] for r in H)} of {len(H)} worlds', fontsize=9)
    a = ax[1]
    bias = [0, 0.25, 0.5, 0.75, 1.0]
    dm = [S[f'Y5_mirror_bias{b:g}']['latents']['mirror']['equivariance_defect']['defect']['1'] for b in bias
          if f'Y5_mirror_bias{b:g}' in S]
    a.plot(bias[:len(dm)], dm, 'o-', label='mirror twins: defect at k = 1')
    a.set_xlabel('turning bias b')
    a.set_ylabel('equivariance defect')
    ctl = [S[f'Y5_arena_s2_bias{b:g}']['latents']['half_turn']['equivalence']['frac_equivalent'] for b in (0.0, 1.0)
           if f'Y5_arena_s2_bias{b:g}' in S]
    a2 = a.twinx()
    a2.plot([0, 1][:len(ctl)], ctl, 's--', color='tab:green', label='half-turn twins equivalent (control)')
    a2.set_ylim(0, 1.05)
    a2.set_ylabel('fraction equivalent', color='tab:green')
    a.set_title('b  Y5: movement breaks the reflection, not the rotation', fontsize=9)
    a.legend(fontsize=7, loc='upper left')
    a = ax[2]
    for L, col in ((2, 'tab:blue'), (16, 'tab:red')):
        rr = [r for r in R if r['L'] == L and r['mu'] > 0]
        a.loglog([r['d_prime'] for r in rr], [r['v1_pred_mean'] for r in rr], 'o-', color=col, label=f'L = {L}')
    if R:
        d = np.array([0.25, 1.0])
        r0 = [r for r in R if r['L'] == 2 and r['mu'] == 0.0625]
        if r0:
            a.loglog(d, r0[0]['v1_pred_mean'] * (d / 0.25) ** 2, ':', color='0.5', label='slope 2')
    a.set_xlabel("cue d' (one observation)")
    a.set_ylabel('V_1 at the prediction step')
    a.legend(fontsize=7)
    a.set_title('c  Y4: value of the distinction, two delays', fontsize=9)
    a = ax[3]
    for r in R:
        if r['L'] == 2 and r.get('split_curve') and r['mu'] in (0.0625, 0.5, 2.0):
            f, y = np.array(r['split_curve']).T
            ymax = max(y.max(), 1e-30)
            a.plot(1 / f, y / ymax, 'o-', ms=3, label=f"d' = {r['d_prime']:g}")
    a.axvline(1, color='0.6', lw=0.8)
    a.set_xscale('log')
    a.set_xlabel('V_1 / V*  (= tau_c / tau)')
    a.set_ylabel('split amplitude (normalised)')
    a.legend(fontsize=7)
    a.set_title('d  Y4: merged below V*, split above', fontsize=9)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)


# ================================================================ figure 1: the quotient as the starting point
def merge_indices(row) -> dict:
    """From one fold row: required = mean over g in G_q minus identity of c_g / c_e (merges the quotient
    requires); forbidden = mean over g in G_arena minus G_q of c_g / c_e (merges the heading forbids). 1 means
    the decoder confuses g(true) with true as often as it names true; 0 means never. nan where the set is empty."""
    c = {int(k): v for k, v in row['fold']['per_rotation'].items()}
    gr = row['groups']
    e = c[0]
    req = [c[k] / e for k in gr['quotient'] if k != 0]
    forb = [c[k] / e for k in gr['arena'] if k not in gr['quotient']]
    out = dict(required=float(np.mean(req)) if req else float('nan'),
               forbidden=float(np.mean(forb)) if forb else float('nan'), c_e=float(e),
               order_arena=len(gr['arena']), order_quotient=len(gr['quotient']))
    sh = {int(k): v for k, v in row['fold'].get('per_rotation_sham', {}).items()}
    if sh:                                   # the same means over distance-matched sham targets
        fs = [sh[k] / e for k in gr['arena'] if k not in gr['quotient']]
        rs = [sh[k] / e for k in gr['quotient'] if k != 0]
        out['forbidden_sham'] = float(np.mean(fs)) if fs else float('nan')
        out['required_sham'] = float(np.mean(rs)) if rs else float('nan')
    return out


def _step_of(path: Path):
    s = path.stem.split('_', 1)[1]
    return 80_000 if s == 'final' else int(s)


def figure1_rows(netdir: Path) -> list:
    """Per network and step: tag, seed, step, run and the merge indices."""
    out = []
    for f in sorted(Path(netdir).glob('Y1_*.jsonl')):
        step = _step_of(f)
        for l in open(f):
            r = json.loads(l)
            out.append(dict(tag=r['tag'], seed=r['seed'], step=step, run=r['run'], final=f.stem.endswith('final'),
                            **merge_indices(r)))
    return out


def t_interval(x, level=0.95):
    from scipy.stats import t
    x = np.asarray([v for v in x if v == v], float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float('nan'), float('nan'), float('nan'), len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = t.ppf(0.5 + level / 2, len(x) - 1) * se
    return float(m), float(m - h), float(m + h), len(x)


def figure1_effects(rows) -> list:
    """Per condition: the paired change (final minus step 0) of the forbidden and required indices over seeds,
    mean and 95% t-interval, with the step-0 and final means."""
    by = {}
    for r in rows:
        if r['step'] == 0 or r['final']:
            by.setdefault(r['tag'], {}).setdefault(r['run'], {})['final' if r['final'] else 'zero'] = r
    out = []
    for tag, runs in sorted(by.items()):
        pairs = [v for v in runs.values() if 'zero' in v and 'final' in v]
        if not pairs:
            continue
        row = dict(tag=tag, n=len(pairs), order_arena=pairs[0]['final']['order_arena'],
                   order_quotient=pairs[0]['final']['order_quotient'])
        for k in ('forbidden', 'required'):
            z = [p['zero'][k] for p in pairs]
            f = [p['final'][k] for p in pairs]
            d = [b - a for a, b in zip(z, f)]
            row[f'{k}_zero'], row[f'{k}_final'] = t_interval(z)[0], t_interval(f)[0]
            row[f'{k}_delta'], row[f'{k}_lo'], row[f'{k}_hi'], _ = t_interval(d)
        row['c_e_zero'] = t_interval([p['zero']['c_e'] for p in pairs])[0]
        row['c_e_final'] = t_interval([p['final']['c_e'] for p in pairs])[0]
        out.append(row)
    return out


def registered_y1(netdir: Path) -> list:
    """The Y1 rule as registered in predictions/Y1.json, on the final checkpoints: a network passes when its
    off-quotient mass (sum over rotations outside G_q of c_g / c_e) is <= 0.1 and, where |G_q| > 1, F_q >= 0.5.
    Per condition: networks passing, n, the largest off-quotient mass; plus a row 'all'."""
    cond = {}
    for l in open(Path(netdir) / 'Y1_final.jsonl'):
        r = json.loads(l)
        q = len(r['groups']['quotient'])
        ok = r['off_quotient'] <= 0.1 and (r['F_q'] >= 0.5 if q > 1 else True)
        c = cond.setdefault(r['tag'], dict(tag=r['tag'], passing=0, n=0, off_quotient_max=0.0))
        c['passing'] += int(ok)
        c['n'] += 1
        c['off_quotient_max'] = max(c['off_quotient_max'], r['off_quotient'])
    out = [cond[k] for k in sorted(cond)]
    out.append(dict(tag='all', passing=sum(c['passing'] for c in out), n=sum(c['n'] for c in out),
                    off_quotient_max=max(c['off_quotient_max'] for c in out)))
    return out


Y2_KIND = {('Y2_mirror_const', 'mirror'): 'equivariant', ('Y2_rectangle_const', 'mirror'): 'equivariant',
           ('Y2_arena_s2_const', 'half_turn'): 'invariant', ('Y2_rectangle_const', 'half_turn'): 'invariant'}


def y2_pass(kind: str, pm: dict) -> bool:
    """The Y2 rule as registered (predictions/Y2.json) for one network and one twin latent. equivariant: fitted R^2
    at least identity R^2 + 0.2 and at least one eigenvalue within 0.25 of -1; invariant: identity R^2 within 0.1
    of the fitted R^2; both: random-pairing R^2 below the fitted and the identity R^2."""
    below = pm['r2_random'] < pm['r2'] and pm['r2_random'] < pm['r2_identity']
    if kind == 'equivariant':
        return pm['r2'] - pm['r2_identity'] >= 0.2 and pm['n_near_minus1'] >= 1 and below
    return pm['r2'] - pm['r2_identity'] <= 0.1 and below


def y2_effects(netdir: Path) -> list:
    """Per (condition, twin latent) of Y2_KIND: the equivariance gap g = fitted R^2 - identity R^2 at step 0 and
    trained (mean and 95% t-interval over seeds), its change, the mean count of eigenvalues near -1, and the
    networks passing the registered rule (trained)."""
    rows = {}
    for step in ('0', 'final'):
        f = Path(netdir) / f'Y2_{step}.jsonl'
        for l in (open(f) if f.exists() else []):
            r = json.loads(l)
            rows.setdefault((r['tag'], r['run']), {})[step] = r
    out = []
    for (tag, lat), kind in Y2_KIND.items():
        nets = [v for (t, _), v in rows.items() if t == tag and 'final' in v and lat in v['final']]
        if not nets:
            continue
        gf = [v['final'][lat]['r2'] - v['final'][lat]['r2_identity'] for v in nets]
        g0 = [v['0'][lat]['r2'] - v['0'][lat]['r2_identity'] for v in nets if '0' in v and lat in v['0']]
        dg = [v['final'][lat]['r2'] - v['final'][lat]['r2_identity'] - (v['0'][lat]['r2'] - v['0'][lat]['r2_identity'])
              for v in nets if '0' in v and lat in v['0']]
        row = dict(tag=tag, latent=lat, kind=kind, n=len(nets),
                   passing=sum(y2_pass(kind, v['final'][lat]) for v in nets),
                   near_minus1_final=float(np.mean([v['final'][lat]['n_near_minus1'] for v in nets])))
        for name, x in (('gap_final', gf), ('gap_zero', g0), ('gap_change', dg)):
            m, lo, hi, n = t_interval(x)
            row.update({name: m, f'{name}_lo': lo, f'{name}_hi': hi})
        out.append(row)
    return out


COHORT_RULES = dict(
    decisive=('Y1_hexC2_harmonic3', 'Y1_hexC3_harmonic2'),
    decisive_final_max=0.10,
    full_merge_band=(0.85, 1.15),          # O3, trained, per condition mean
    pooled_full_merge_band=(0.90, 1.10),   # O4, step 0, pooled over networks: 95% t-interval inside the band
    min_rise=0.02,                         # O6: exploratory peak minus step 0, seed means, to enter the test
    # O6: the logged step of the exploratory peak (seeds 20-24) of the seed-mean forbidden index, per condition where
    # it rose above step 0; filled by peak_steps() on the exploratory rows and copied into the frozen file
    peak_steps={},
    rise_min_conditions=5,
    y2_min_passing=4,
)


def nearest_step(steps, s):
    """The logged step nearest to s on a log scale (cohort checkpoints may differ by rounding)."""
    steps = np.asarray(sorted(steps), float)
    return int(steps[np.argmin(np.abs(np.log10(np.maximum(steps, 1)) - np.log10(max(s, 1))))])


def peak_steps(rows, lo=10, hi=1133, min_rise=0.02) -> dict:
    """Per condition: the logged step in [lo, hi] where the seed-mean forbidden index is largest, kept only where
    that maximum exceeds the step-0 seed mean by at least min_rise."""
    by = {}
    for r in rows:
        if r['forbidden'] == r['forbidden'] and not r['final']:
            by.setdefault(r['tag'], {}).setdefault(r['step'], []).append(r['forbidden'])
    out = {}
    for tag, d in by.items():
        if 0 not in d:
            continue
        cand = sorted(s for s in d if lo <= s <= hi)
        means = [np.mean(d[s]) for s in cand]
        k = int(np.argmax(means))
        if means[k] >= np.mean(d[0]) + min_rise:
            out[tag] = dict(step=int(cand[k]), mean_peak=float(means[k]), mean_zero=float(np.mean(d[0])))
    return out


def cohort_outcomes(netdir: Path, rules=None) -> dict:
    """Every frozen outcome of predictions/cohortA_fig1.json on one scored folder: effect, 95% t-interval over seeds,
    pass flag per condition, and the overall verdict per outcome."""
    R = dict(COHORT_RULES, **(rules or {}))
    rows = figure1_rows(netdir)
    eff = {e['tag']: e for e in figure1_effects(rows)}
    out = {}
    # O1: training removes the forbidden merges
    o1 = {}
    for tag, e in eff.items():
        if e['forbidden_zero'] == e['forbidden_zero']:
            ok = e['forbidden_hi'] < 0
            if tag in R['decisive']:
                ok = ok and e['forbidden_final'] <= R['decisive_final_max']
            o1[tag] = dict(delta=e['forbidden_delta'], lo=e['forbidden_lo'], hi=e['forbidden_hi'], n=e['n'],
                           final=e['forbidden_final'], passed=bool(ok))
    out['O1_forbidden_split'] = dict(per_condition=o1, passed=bool(o1) and all(v['passed'] for v in o1.values())
                                     and all(t in o1 for t in R['decisive']))
    # O2: within-network control
    con = {c['tag']: c for c in within_contrast(rows)}
    pooled = con.get('pooled', dict(hi=float('nan')))
    out['O2_within_network_control'] = dict(per_condition=con, passed=bool(pooled['hi'] < 0))
    # O3 and O4: required merges, trained (check) and at step 0 (confirmatory)
    lo_b, hi_b = R['full_merge_band']
    o3, o4 = {}, {}
    by = {}
    for r in rows:
        if r['required'] == r['required'] and (r['step'] == 0 or r['final']):
            by.setdefault(r['tag'], {}).setdefault('final' if r['final'] else 'zero', []).append(r['required'])
    for tag, d in by.items():
        if 'final' in d:
            m = float(np.mean(d['final']))
            o3[tag] = dict(mean=m, n=len(d['final']), passed=bool(lo_b <= m <= hi_b))
        if 'zero' in d:
            m, lo, hi, n = t_interval(d['zero'])
            o4[tag] = dict(mean=m, lo=lo, hi=hi, n=n)           # per condition: reported, not the rule
    pooled0 = [x for d in by.values() for x in d.get('zero', [])]
    m, lo, hi, n = t_interval(pooled0)
    plo, phi = R['pooled_full_merge_band']
    out['O3_required_kept_trained'] = dict(per_condition=o3, passed=bool(o3) and all(v['passed'] for v in o3.values()))
    out['O4_full_merge_at_step0'] = dict(per_condition=o4, pooled=dict(mean=m, lo=lo, hi=hi, n=n),
                                         passed=bool(n >= 2 and plo <= lo and hi <= phi))
    # O5: partial merge at step 0, above the distance-matched sham and below 1
    o5 = {}
    z = {}
    for r in rows:
        if r['step'] == 0 and r['forbidden'] == r['forbidden'] and 'forbidden_sham' in r:
            z.setdefault(r['tag'], []).append(r)
    for tag, rs in z.items():
        d = [r['forbidden'] - r['forbidden_sham'] for r in rs]
        m, lo, hi, n = t_interval(d)
        fm, flo, fhi, _ = t_interval([r['forbidden'] for r in rs])
        o5[tag] = dict(excess=m, lo=lo, hi=hi, n=n, forbidden=fm, forbidden_hi=fhi, passed=bool(lo > 0 and fhi < 1))
    out['O5_partial_merge_at_step0'] = dict(per_condition=o5, passed=bool(o5) and all(v['passed'] for v in o5.values()))
    # O6: transient rise at the frozen exploratory peak step
    o6 = {}
    for tag, pk in R['peak_steps'].items():
        series = {}
        for r in rows:
            if r['tag'] == tag and not r['final'] and r['forbidden'] == r['forbidden']:
                series.setdefault(r['run'], {})[r['step']] = r['forbidden']
        if not series:
            continue
        s_star = nearest_step({s for v in series.values() for s in v}, pk['step'])
        d = [v[s_star] - v[0] for v in series.values() if 0 in v and s_star in v]
        m, lo, hi, n = t_interval(d)
        o6[tag] = dict(step=s_star, rise=m, lo=lo, hi=hi, n=n, passed=bool(lo > 0))
    out['O6_transient_rise'] = dict(per_condition=o6, n_passed=sum(v['passed'] for v in o6.values()),
                                    passed=sum(v['passed'] for v in o6.values()) >= R['rise_min_conditions'])
    # O7: the Y1 rule as registered (reported)
    out['O7_registered_Y1'] = registered_y1(netdir)
    # O8: Y2 as registered, a condition passes with at least y2_min_passing networks
    y2 = y2_effects(netdir)
    out['O8_registered_Y2'] = dict(per_condition=y2, passed=bool(y2) and all(r['passing'] >= R['y2_min_passing']
                                                                             for r in y2))
    return out


def within_contrast(rows) -> list:
    """The control against a general gain in position decoding: in conditions with both forbidden and required
    rotations, per network (change in forbidden index) minus (change in required index), step 0 to final, same
    network and decoder. Per condition and pooled over networks: mean and 95% t-interval."""
    by = {}
    for r in rows:
        if r['step'] == 0 or r['final']:
            by.setdefault(r['run'], {})['final' if r['final'] else 'zero'] = r
    per = {}
    for run, v in by.items():
        if 'zero' in v and 'final' in v and v['zero']['forbidden'] == v['zero']['forbidden'] \
                and v['zero']['required'] == v['zero']['required']:
            d = (v['final']['forbidden'] - v['zero']['forbidden']) - (v['final']['required'] - v['zero']['required'])
            per.setdefault(v['final']['tag'], []).append(d)
    out = []
    for tag, d in sorted(per.items()):
        m, lo, hi, n = t_interval(d)
        out.append(dict(tag=tag, contrast=m, lo=lo, hi=hi, n=n))
    m, lo, hi, n = t_interval([x for d in per.values() for x in d])
    out.append(dict(tag='pooled', contrast=m, lo=lo, hi=hi, n=n))
    return out


def split_steps(rows, frac=0.5) -> dict:
    """Per network: the first logged step at which the forbidden index falls below frac of its step-0 value."""
    by = {}
    for r in rows:
        if r['forbidden'] == r['forbidden'] and not r['final']:
            by.setdefault((r['tag'], r['run']), []).append((r['step'], r['forbidden']))
    out = {}
    for (tag, run), v in by.items():
        v.sort()
        steps, f = np.array(v).T
        if steps[0] != 0 or f[0] <= 0:
            continue
        rel = 1 - f / f[0]                          # 0 at step 0, 1 when fully split
        out.setdefault(tag, []).append(time_to_threshold(np.log10(np.maximum(steps, 1)), rel, 1 - frac))
    return {k: [10 ** x if x == x else float('nan') for x in v] for k, v in out.items()}


def figure1(netdir: Path, png: Path, csv_path: Path):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = figure1_rows(netdir)
    eff = figure1_effects(rows)
    spl = split_steps(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(eff[0]) + ['split_step_median', 'split_n'])
        w.writeheader()
        for e in eff:
            s = [x for x in spl.get(e['tag'], []) if x == x]
            w.writerow(dict(e, split_step_median=float(np.median(s)) if s else float('nan'), split_n=len(s)))
    con = within_contrast(rows)
    with open(csv_path.with_name(csv_path.stem + '_contrast.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(con[0]))
        w.writeheader()
        w.writerows(con)
    reg = registered_y1(netdir)
    with open(csv_path.with_name(csv_path.stem + '_registered.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(reg[0]))
        w.writeheader()
        w.writerows(reg)
    forb = [e for e in eff if e['forbidden_zero'] == e['forbidden_zero']]
    req = [e for e in eff if e['required_zero'] == e['required_zero']]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    a = ax[0]
    for i, e in enumerate(forb):
        a.plot([0, 1], [e['forbidden_zero'], e['forbidden_final']], 'o-', color='tab:red', alpha=0.7)
    for i, e in enumerate(req):
        a.plot([0, 1], [e['required_zero'], e['required_final']], 's-', color='tab:blue', alpha=0.7)
    a.set_xticks([0, 1], ['step 0 (untrained)', 'trained (80,000)'])
    a.set_ylabel('merge index (c_g / c_e)')
    a.set_title(f'a  forbidden merges (red, {len(forb)} conditions) and\nrequired merges (blue, {len(req)}), '
                'condition means', fontsize=9)
    a = ax[1]
    labels = [e['tag'].replace('Y1_', '') for e in forb]
    y = np.arange(len(forb))
    a.errorbar([e['forbidden_delta'] for e in forb], y,
               xerr=[[e['forbidden_delta'] - e['forbidden_lo'] for e in forb],
                     [e['forbidden_hi'] - e['forbidden_delta'] for e in forb]], fmt='o', color='tab:red')
    a.axvline(0, color='0.5', lw=0.8)
    a.set_yticks(y, labels, fontsize=7)
    a.set_xlabel('change in forbidden-merge index, trained - step 0 (mean, 95% CI over seeds)')
    a.set_title('b  training removes the merges the heading forbids', fontsize=9)
    a = ax[2]
    show = [e['tag'] for e in forb]
    for tag in show:
        pts = {}
        for r in rows:
            if r['tag'] == tag and not r['final'] and r['forbidden'] == r['forbidden']:
                pts.setdefault(r['step'], []).append(r['forbidden'])
        st = sorted(pts)
        a.plot([max(s, 1) for s in st], [np.median(pts[s]) for s in st], '-', lw=1, label=tag.replace('Y1_', ''))
    a.set_xscale('log')
    a.set_xlabel('training step (step 0 drawn at 1)')
    a.set_ylabel('forbidden-merge index (median over seeds)')
    a.legend(fontsize=6, ncol=2)
    a.set_title('c  when each forbidden merge splits', fontsize=9)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return eff, spl


# ================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pictures')
    p.add_argument('--out', required=True)
    p = sub.add_parser('predictions')
    p.add_argument('--out', required=True)
    p.add_argument('--extra', nargs='*', default=None, help='write only these later files (for example Y5b)')
    p = sub.add_parser('sheets')
    p.add_argument('--out', required=True)
    p = sub.add_parser('measure')
    p.add_argument('--experiment', required=True, choices=sorted(MEASURES))
    p.add_argument('--runs', required=True)
    p.add_argument('--predictions', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--step', default='final')
    p.add_argument('--seeds', default=None, help='lo-hi: score only networks whose config seed is in this range')
    p = sub.add_parser('outcomes')
    p.add_argument('--net', required=True)
    p.add_argument('--frozen', required=True, help='predictions/cohortA_fig1.json: its rules are used')
    p.add_argument('--out', required=True)
    p = sub.add_parser('oracle')
    p.add_argument('--res', required=True)
    p.add_argument('--csv', required=True)
    p.add_argument('--png', required=True)
    p = sub.add_parser('figure1')
    p.add_argument('--net', required=True)
    p.add_argument('--png', required=True)
    p.add_argument('--csv', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'outcomes':
        rules = json.load(open(a.frozen))['rules']
        res = cohort_outcomes(Path(a.net), rules)
        with open(a.out, 'x') as f:
            json.dump(res, f, indent=1, default=float)
        for k, v in res.items():
            if isinstance(v, dict) and 'passed' in v:
                print(k, 'PASS' if v['passed'] else 'FAIL')
        return
    if a.cmd == 'figure1':
        figure1(Path(a.net), Path(a.png), Path(a.csv))
        return
    if a.cmd == 'oracle':
        write_table(aggregate(Path(a.res)), Path(a.csv))
        oracle_figure(Path(a.res), Path(a.png))
        return
    if a.cmd == 'measure':
        seeds = None
        if a.seeds:
            lo, _, hi = a.seeds.partition('-')
            seeds = set(range(int(lo), int(hi or lo) + 1))
        run_measure(a.experiment, Path(a.runs), Path(a.predictions), Path(a.out), a.step, seeds)
        return
    if a.cmd == 'pictures':
        for f in pictures(Path(a.out)):
            print(f)
    elif a.cmd == 'predictions':
        for f in (write_extra(Path(a.out), a.extra) if a.extra else write_predictions(Path(a.out))):
            print(f)
    else:
        run_sheets(Path(a.out))


if __name__ == '__main__':
    main()
