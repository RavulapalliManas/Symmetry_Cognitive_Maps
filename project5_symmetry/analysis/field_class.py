#!/usr/bin/env python3
"""Extra place fields: forced by the input symmetry, over-folded, or unexplained.

Question. For each place unit with more than one field, take the strongest field (the main field,
centroid x0). Each extra field is
  forced        at a symmetry image g.x0 on visits where the exact ideal observer cannot separate
                x0 from g.x0;
  over-folded   at a symmetry image g.x0 on visits where the ideal observer can separate them;
  unexplained   not within 1 cell (Euclidean, remapping_class.SHIFT_MAX) of any image g.x0.
Images: the non-identity elements of C2 (s2), C4 (s4, run_phase_decoding.images) or the
compartment element (compartment_arenas.group). setup() checks that each element is an exact
symmetry of the views, obs(x, h) == obs(g.x, h + k) for one heading shift k, on every cell.

Ideal observer. The exact forward filter of ceiling_exact.py (build_world tables, the run_filter
likelihood and prediction), run on the SAME dataset trajectories the network is rolled over
(run_spectrum.collect order, torch.randperm seed 0). Every rendered view is checked against the
state table. Per step t at cell x_t and element g:
    B_g(t) = P(x_t | H_t) / (P(x_t | H_t) + P(g.x_t | H_t)),   P summed over heading,
the posterior on the true member of the pair {x_t, g.x_t}. A visit is resolved if
min_g B_g(t) >= tau, tau = 0.99 (teleport_jezek convention) and 0.9 (sensitivity).
Separability is per visit, not per position: in translated rooms early visits are unresolved
and later visits are resolved.

Visit sets. Rate maps are built on all steps, on resolved steps and on unresolved steps. On a
resolved or unresolved map, an extra field F1 at image g of the main field F0 has the pair
separability sep = mean of B_g(t) over the set's steps in F0 and of B_{g^-1}(t) over its steps in
F1; sep < tau -> forced, sep >= tau -> over-folded. With one element (s2, two rooms) every image
field on the resolved map is over-folded and every one on the unresolved map is forced; with C4
the rule follows the element that the field sits at. The all-steps map mixes resolved and
unresolved visits, so it gives image versus unexplained only (frac_forced, frac_overfolded NaN).

Fields. all_fields: field_stats._smooth (sigma 0.9) per region, threshold = field_frac x the
unit's largest smoothed rate over all regions ON THE ALL-STEPS MAP, on every visit-set map
(field_frac 0.5 and 0.3; a set that never visits the unit's field would otherwise turn the tails
of that field into fields: validation, permutation test), 4-connectivity, >= 3 cells,
centroid weighted by the smoothed rate (remapping_class.main_field). Regions: the 18 x 18 arena;
in the two-room arena each 6 x 6 room on its own, so a corridor cell never joins fields across
rooms. Invalid bins: cells with < MIN_OCC = 10 steps in the visit set (the same rule on every
map). They carry no weight in the smoothing, no field may contain one, and the shuffle never
draws one. Image tests lost: for each unit with a main field on a map and each element g, the
test (could a field at g.x0 be seen?) is lost to invalid bins if no valid bin lies within 1 cell
of g.x0, and lost to the main field if the only valid bins there belong to the main field (x0
near the centre of rotation). frac_image_tests_lost_invalid, frac_image_tests_lost_main and
frac_invalid_bins are reported per row.
Place unit: Skaggs information >= 0.3
bits on the all-steps map over the region cells (cell_properties criterion) and >= 1 field.

Shuffle baseline (chance rate of hitting an image), mean over extra fields:
  shuffle_image_rate  the extra field is moved, shape kept, by every integer translation that
                      keeps all its cells on valid cells (region, >= MIN_OCC steps in the set) and
                      neither overlapping nor 4-adjacent to the main field (else the two would be
                      one field); the rate is the share of placements whose centroid lies within
                      1 cell of an image of x0.
  shuffle_cell_rate   the share of valid non-main-field cells within 1 cell of an image of x0.
  shuffle_borrow_rate the cell shuffle of harland_partner.py at the level of fields: each extra-field
                      slot of a unit gets an extra field drawn from the OTHER multi-field units of
                      the same network, visit set and field_frac, lying in the same region (room)
                      as the slot's own field (harland_partner borrows donor fields of the same
                      compartment j; without this a unit whose extras sit in the other room is
                      tested against same-room donor fields: borrow selftest run 1) and outside
                      the recipient's main field and its 4-neighbours (no separate field can lie
                      there); hit =
                      within 1 cell (Euclidean, as for frac_image; harland_partner uses Chebyshev
                      1 bin) of an image of the recipient's x0. N_BORROW = 1000 draws, seed 0: mean,
                      2.5 and 97.5 percentiles; p_image_vs_borrow = (1 + #draws >= observed) / 1001
                      with the observed image share over the same slots (frac_image_borrow_slots).
The second counts cells next to the main field, where no separate field can lie, so in a 6 x 6
room it is lower than the first.

Limits.
  * The filter is noise-free; training used input dropout p = 0.15 and hidden noise 0.03. The
    observer separates at least as well as any noisy one, so the over-folded share is an upper
    bound.
  * Rate maps pool heading. A pooled field at g.x0 can come from the twin state (g.x, theta + k)
    or from another heading; --heading-check splits each forced / over-folded field by heading
    (analyse, hd argument; validated by --heading-selftest).
  * Classes 1 and 2 are restricted to images of the main field; a field at an image of another
    extra field counts as unexplained.

Peak memory (stated before launch, per process): hidden states n_states x 500 x 4 B = 200 MB at
100,000 states; per-set rate sums 5 x 24 x 24 x 500 x 8 B = 12 MB; chunked float64 copies
10,000 x 500 x 8 B = 40 MB; filter beliefs n_traj x N x 8 B = 500 x 1,296 x 8 = 5 MB; torch and
the model about 400 MB (ceiling_exact measured 387 MB). Estimate < 1 GB. Selftest: synthetic H
at most 100,000 x 800 x 4 B = 320 MB, built one unit at a time.

usage: field_class.py --selftest --out-dir DIR
       field_class.py --env translation --seeds 20 21 22 23 24 25 26 27 --out-dir DIR
       field_class.py --env s2 --hd const --seeds 20 21 --out-dir DIR
       field_class.py --summarize --out-dir DIR
       field_class.py --heading-selftest --out-dir DIR
       field_class.py --env rotation --seeds 20 21 --heading-check --out-dir DIR
       field_class.py --heading-summary --out-dir DIR
       field_class.py --borrow-selftest --out-dir DIR
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis.cell_properties import _skaggs  # noqa: E402
from project5_symmetry.analysis.ceiling_exact import build_world, make_world_env  # noqa: E402
from project5_symmetry.analysis.field_stats import _smooth  # noqa: E402
from project5_symmetry.analysis.run_phase_decoding import images  # noqa: E402
from project5_symmetry.environments import compartment_arenas as ca  # noqa: E402
from project5_symmetry.environments.hd_encodings import _matrix  # noqa: E402

RUNS = Path.home() / 'symm/runs_l40s'
DATA = Path.home() / 'symm/data'
OPEN, ROOMS = ('s2', 's4'), ('translation', 'rotation')
OPEN_ARENA = 18
TAUS = (0.99, 0.9)
FIELD_FRACS = (0.5, 0.3)
SI_MIN, MIN_AREA, TOL, MIN_OCC = 0.3, 3, 1.0, 10
N_STATES = 100_000
N_BORROW = 1000
CLASSES = ('forced', 'overfolded', 'unexplained')
UPPER_BOUND_NOTE = ('observer is noise-free (training used input dropout 0.15 and hidden noise '
                    '0.03): the over-folded share is an upper bound')


# ---------------------------------------------------------------- geometry
def grid_size(env):
    return OPEN_ARENA + 2 if env in OPEN else ca.ARENA


def regions(env):
    """(row0, col0, height, width) blocks in raw (row, col) coordinates; fields never cross them."""
    if env in OPEN:
        return [(1, 1, OPEN_ARENA, OPEN_ARENA)]
    if env in ROOMS:
        return [(ca.A0[0], ca.A0[1], ca.SIZE, ca.SIZE), (ca.B0[0], ca.B0[1], ca.SIZE, ca.SIZE)]
    raise ValueError(env)


def region_mask(env):
    R = grid_size(env)
    m = np.zeros((R, R), bool)
    for r0, c0, h, w in regions(env):
        m[r0:r0 + h, c0:c0 + w] = True
    return m


def image_points(env, rc):
    """(n, 2) raw (row, col) points, float allowed -> (n, J, 2) images under the non-identity
    elements; NaN where a point has no image (outside both rooms)."""
    rc = np.asarray(rc, float).reshape(-1, 2)
    if env in OPEN:
        xy = rc[:, ::-1]                                    # (col, row) = (x, y)
        im = images(xy, 'c2' if env == 's2' else 'c4', OPEN_ARENA)[:, 1:]
        return im[..., ::-1].copy()
    g, _ = ca.group(env)
    out = np.full((len(rc), 1, 2), np.nan)
    eps = 1e-9
    for k, (r, c) in enumerate(rc):
        for src, dst in ((ca.A0, ca.B0), (ca.B0, ca.A0)):
            i, j = r - src[0], c - src[1]
            if -eps <= i <= ca.SIZE - 1 + eps and -eps <= j <= ca.SIZE - 1 + eps:
                gi, gj = g(i, j)
                out[k, 0] = (dst[0] + gi, dst[1] + gj)
    return out


def hd_classes(mode):
    """(4,) class of each heading under the network's HD encoding: headings whose columns of
    hd_encodings._matrix(mode) are equal are indistinguishable to the network."""
    M = _matrix(mode)
    return np.unique(np.round(M.T, 6), axis=0, return_inverse=True)[1].ravel()


def setup(env):
    """World tables, image cell maps, inverse elements, and the view-symmetry check."""
    world = build_world(make_world_env(env))
    cells = np.array([(r, c) for c, r, _ in world['states'][::4]])      # (ncell, 2) (row, col)
    R = grid_size(env)
    rmask = region_mask(env)
    in_reg = rmask[cells[:, 0], cells[:, 1]]
    if env in OPEN and not in_reg.all():
        raise AssertionError('open arena: a passable cell lies outside the 18 x 18 region')
    lut = np.full((R, R), -1)
    lut[cells[:, 0], cells[:, 1]] = np.arange(len(cells))
    im = image_points(env, cells)                                       # (ncell, J, 2)
    J = im.shape[1]
    img = np.full((J, len(cells)), -1)
    for j in range(J):
        ok = in_reg & ~np.isnan(im[:, j, 0])
        rr, cc = im[ok, j].round().astype(int).T
        if not np.allclose(im[ok, j], np.stack([rr, cc], 1)):
            raise AssertionError('image of a cell centre is not a cell centre')
        img[j, ok] = lut[rr, cc]
        if np.any(img[j, ok] < 0) or not rmask[rr, cc].all():
            raise AssertionError(f'element {j} maps a region cell outside the region')
    dom = np.where(img[0] >= 0)[0]
    inv = []
    for j in range(J):
        ks = [k for k in range(J) if np.array_equal(img[k, img[j, dom]], dom)]
        if len(ks) != 1:
            raise AssertionError(f'element {j}: no unique inverse')
        inv.append(ks[0])
    oid = world['obs_id'].reshape(-1, 4)                                # (ncell, heading)
    shifts = []
    for j in range(J):
        ks = [k for k in range(4)
              if all(np.array_equal(oid[dom, h], oid[img[j, dom], (h + k) % 4]) for h in range(4))]
        if len(ks) != 1:
            raise AssertionError(f'element {j} is not an exact view symmetry (shifts {ks})')
        shifts.append(ks[0])
    return dict(env=env, world=world, cells=cells, lut=lut, img=img, inv=np.array(inv),
                J=J, heading_shift=shifts, rmask=rmask, R=R)


# ---------------------------------------------------------------- trajectories and observer
def dataset_dir(env):
    return DATA / ('compartment' if env in ROOMS else 'symmetry') / env


def load_paths(ds, n_states, seed=0):
    """Dataset trajectories in run_spectrum.collect / collect_with_ids order (randperm, seed)."""
    import torch
    out, tot = [], 0
    g = torch.Generator().manual_seed(seed)
    for idx in torch.randperm(len(ds), generator=g):
        obs, act, pos, hd = ds[int(idx)]
        T = act.shape[0]
        take = min(T, n_states - tot)
        if take < T:
            raise ValueError(f'n_states must be a multiple of the trajectory length {T}')
        out.append(dict(idx=int(idx), obs=obs.numpy()[:T], act=act.numpy(),
                        pos=pos.numpy()[:T].astype(np.int64), heading=hd.numpy()[:T].astype(np.int64)))
        tot += take
        if tot >= n_states:
            break
    return out


def states_from_paths(S_, paths):
    """(n, T) state indices and forward bits; every view is checked against the state table."""
    world = S_['world']
    obs_f = world['obs'].astype(np.float32) / 255.0
    st = np.stack([np.array([world['index'][(int(c), int(r), int(h))]
                             for (c, r), h in zip(p['pos'], p['heading'])]) for p in paths])
    for k, p in enumerate(paths):
        if not np.array_equal(p['obs'], obs_f[st[k]]):
            raise AssertionError(f'trajectory {p["idx"]}: dataset view differs from the state table')
        if not np.array_equal(p['act'][:, 1:].argmax(1), p['heading']):
            raise AssertionError(f'trajectory {p["idx"]}: heading block misaligned')
    speed = np.stack([p['act'][:, 0] for p in paths]).astype(np.int8)
    if not np.isin(speed, (0, 1)).all():
        raise AssertionError('speed bit is not binary')
    return st, speed


def pair_posteriors(S_, cls, st, speed):
    """(n, T, J) B_g(t); NaN where the current cell has no image. The update is run_filter's:
    b_0 ~ mu L_0, b_{t+1} ~ L_{t+1} M_speed^T b_t, L = 1[view and HD class match]."""
    world, img = S_['world'], S_['img']
    N = world['N']
    n, T = st.shape
    ncell = N // 4
    key = world['obs_id'] * 4 + cls[world['states'][:, 2]]
    mu = np.full(N, 1.0 / N)
    rows = np.arange(n)
    cell = st // 4
    B = np.full((n, T, len(img)), np.nan)
    b = None
    for t in range(T):
        L = key[None, :] == key[st[:, t]][:, None]
        b = (mu[None, :] if t == 0 else b) * L
        z = b.sum(1)
        if np.any(z <= 0) or np.any(b[rows, st[:, t]] <= 0):
            raise AssertionError(f'filter lost the true state at t={t}')
        b /= z[:, None]
        p = b.reshape(n, ncell, 4).sum(2)
        c = cell[:, t]
        px = p[rows, c]
        for j in range(len(img)):
            gc = img[j, c]
            ok = gc >= 0
            B[ok, t, j] = px[ok] / (px[ok] + p[rows[ok], gc[ok]])
        if t < T - 1:
            fwd = speed[:, t] == 1
            nb = np.empty_like(b)
            if fwd.any():
                nb[fwd] = (world['M1'].T @ b[fwd].T).T
            if (~fwd).any():
                nb[~fwd] = (world['M0'].T @ b[~fwd].T).T
            b = nb
    return B


def observer(S_, paths, hd_mode):
    """Per step (row, col) and B (n_steps, J), trajectory-major like the collected hidden states."""
    st, speed = states_from_paths(S_, paths)
    B = pair_posteriors(S_, hd_classes(hd_mode), st, speed)
    rc = S_['cells'][st // 4].reshape(-1, 2)
    return rc, B.reshape(-1, B.shape[-1])


# ---------------------------------------------------------------- fields
def smoothed_peak(m, mask, regs):
    """Largest smoothed rate over the unmasked region cells (-inf if none)."""
    sm = []
    for r0, c0, h, w in regs:
        mk = mask[r0:r0 + h, c0:c0 + w]
        s = _smooth(m[r0:r0 + h, c0:c0 + w], mk)
        sm.append(np.where(mk, -np.inf, s))
    return max(s.max() for s in sm), sm


def all_fields(m, mask, regs, peak_frac, min_area=MIN_AREA, ref_peak=None):
    """Every field of one (R, R) raw-grid map, strongest first. mask True = cell excluded.
    Threshold = peak_frac x ref_peak; ref_peak defaults to this map's own smoothed peak. On a
    visit-set map pass the unit's all-steps peak: a map whose set never visits the unit's field
    must not turn the tails of that field into fields."""
    peak, sm = smoothed_peak(m, mask, regs)
    if ref_peak is not None:
        peak = ref_peak
    if not np.isfinite(peak) or peak <= 0:
        return []
    out = []
    for (r0, c0, h, w), s in zip(regs, sm):
        lab, n = label(s >= peak_frac * peak)
        for k in range(1, n + 1):
            f = lab == k
            if f.sum() < min_area:
                continue
            ii, jj = np.nonzero(f)
            wt = s[ii, jj]
            out.append(dict(peak=float(wt.max()), area=int(f.sum()),
                            centroid=np.array([r0 + (ii * wt).sum() / wt.sum(),
                                               c0 + (jj * wt).sum() / wt.sum()]),
                            rows=ii + r0, cols=jj + c0))
    out.sort(key=lambda d: -d['peak'])
    return out


def visit_sets(B):
    """Boolean step masks: all, and resolved / unresolved per tau (steps with an image only)."""
    has = ~np.isnan(B).any(1)
    bmin = np.where(has, np.nan_to_num(B, nan=1.0).min(1), np.nan)
    sets = {('all', np.nan): np.ones(len(B), bool)}
    for tau in TAUS:
        sets[('resolved', tau)] = has & (bmin >= tau)
        sets[('unresolved', tau)] = has & (bmin < tau)
    return sets


def accumulate(H, flat, B, m, n_cells, chunk=10_000):
    """Rate sums (n_cells, U), counts (n_cells,), sums of B_g (n_cells, J) over the steps in m."""
    idx = np.nonzero(m)[0]
    S = np.zeros((n_cells, H.shape[1]))
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        A = sp.csr_matrix((np.ones(len(ii)), (flat[ii], np.arange(len(ii)))), shape=(n_cells, len(ii)))
        S += A @ H[ii].astype(np.float64)
    cnt = np.bincount(flat[idx], minlength=n_cells).astype(float)
    sb = np.zeros((n_cells, B.shape[1]))
    np.add.at(sb, flat[idx], np.nan_to_num(B[idx]))
    return S, cnt, sb


def dilate4(r, c, R):
    m = np.zeros((R, R), bool)
    for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < R) & (cc >= 0) & (cc < R)
        m[rr[ok], cc[ok]] = True
    return m


def placement_hit_rate(f, valid, im0, R):
    """Share of shape-keeping integer translations of field f onto valid cells whose centroid
    lies within TOL of an image in im0 (J, 2). valid excludes the dilated main field."""
    v = np.arange(-R + 1, R)
    dr, dc = np.meshgrid(v, v, indexing='ij')
    dr, dc = dr.ravel(), dc.ravel()
    rr = f['rows'][None, :] + dr[:, None]
    cc = f['cols'][None, :] + dc[:, None]
    inb = ((rr >= 0) & (rr < R) & (cc >= 0) & (cc < R)).all(1)
    ok = np.zeros(len(dr), bool)
    ok[inb] = valid[rr[inb], cc[inb]].all(1)
    if not ok.any():
        return np.nan
    cen = f['centroid'][None, :] + np.stack([dr[ok], dc[ok]], 1)
    d = np.full(len(cen), np.inf)
    for j in range(len(im0)):
        if not np.isnan(im0[j, 0]):
            d = np.minimum(d, np.linalg.norm(cen - im0[j][None], axis=1))
    return float((d <= TOL).mean())


def heading_rates(Sh, ch, u, rows_, cols_, R):
    """(4,) mean rate of unit u over the given cells at each heading (NaN if never visited)."""
    idx = (rows_ * R + cols_)[:, None] * 4 + np.arange(4)[None, :]
    num, den = Sh[idx, u].sum(0), ch[idx].sum(0)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def region_of(env, p):
    """Index of the region block holding point p (row, col), -1 if none."""
    for k, (r0, c0, h, w) in enumerate(regions(env)):
        if r0 - 0.5 <= p[0] <= r0 + h - 0.5 and c0 - 0.5 <= p[1] <= c0 + w - 0.5:
            return k
    return -1


def borrow_null(recs, pool, im_all, R, n_draws=N_BORROW, seed=0):
    """recs: per multi-field unit (unit, {region: (n_extra, n_image)}, dilated main-field mask);
    pool: (unit, centroid, region) of every extra field on the map; im_all[unit] = (J, 2) images of
    the unit's x0. Each slot borrows from donors' extra fields in the slot's own region.
    Returns (rates (n_draws,), n_slots, observed image share over the same slots)."""
    if not recs or not pool:
        return None, 0, np.nan
    rng = np.random.default_rng(seed)
    pu = np.array([q[0] for q in pool])
    pc = np.array([q[1] for q in pool])
    preg = np.array([q[2] for q in pool])
    cell = np.clip(np.rint(pc).astype(int), 0, R - 1)
    hits, slots, n_img = np.zeros(n_draws), 0, 0
    for u, per_region, dil in recs:
        for reg_k, (n_x, n_i) in per_region.items():
            cand = (pu != u) & (preg == reg_k) & ~dil[cell[:, 0], cell[:, 1]]
            if not cand.any():
                continue
            d = np.full(int(cand.sum()), np.inf)
            for im in im_all[u]:
                if not np.isnan(im[0]):
                    d = np.minimum(d, np.linalg.norm(pc[cand] - im[None], axis=1))
            h = d <= TOL
            hits += h[rng.integers(0, len(h), (n_draws, n_x))].sum(1)
            slots += n_x
            n_img += n_i
    if not slots:
        return None, 0, np.nan
    return hits / slots, slots, n_img / slots


def analyse(H, rc, B, S_, extra_cols=None, hd=None):
    """Field classes on every visit set and field threshold. Returns (rows, field_rows).
    hd (n_steps,) true heading: adds the heading check to every forced / over-folded field. With
    theta* the unit's dominant heading in the main field and k the element's heading shift (the
    twin of (x, theta) is (g.x, theta + k), setup), frac_s{s} = rate in the image field at heading
    theta* + s over the sum of its 4 heading rates; frac_twin = frac_s{k}; frac_d{d} = the same at
    heading theta* + k + d (offset d from the twin). Heading-untuned: 0.25.
    With hd, a third list (no selection at the image) is returned: for every place unit with a main
    field on a resolved / unresolved map and every element g, the heading rates on g.F0 (the image of
    the main-field cells, invalid bins dropped), act_d{d} at heading theta* + k + d, act_total, and
    the unit's n_fields on that map. Pooled frac_d = sum act_d / sum act_total (activity-weighted)."""
    env, R, J, inv = S_['env'], S_['R'], S_['J'], S_['inv']
    regs, rmask = regions(env), S_['rmask']
    extra_cols = extra_cols or {}
    U = H.shape[1]
    flat = rc[:, 0] * R + rc[:, 1]
    rows, frows, urows = [], [], []
    acc = {key: accumulate(H, flat, B, m, R * R) for key, m in visit_sets(B).items()}
    hacc = {} if hd is None else {key: accumulate(H, flat * 4 + hd, B, m, R * R * 4)[:2]
                                  for key, m in visit_sets(B).items() if key[0] != 'all'}
    # place units: Skaggs on the all-steps map over region cells
    S0, c0, _ = acc[('all', np.nan)]
    reg = np.where(rmask.ravel() & (c0 >= MIN_OCC))[0]
    p = c0[reg] / c0[reg].sum()
    rate0 = S0[reg] / c0[reg, None]
    si = _skaggs(rate0.T, p)
    maps_all = (S0 / np.maximum(c0, 1)[:, None]).T.reshape(U, R, R)
    mask_all = (c0 < MIN_OCC).reshape(R, R)
    ref = np.array([smoothed_peak(maps_all[u], mask_all, regs)[0] for u in range(U)])
    for frac in FIELD_FRACS:
        place = [u for u in range(U) if si[u] >= SI_MIN and all_fields(maps_all[u], mask_all, regs, frac)]
        for (vset, tau), (Ssum, cnt, sb) in acc.items():
            maps = (Ssum / np.maximum(cnt, 1)[:, None]).T.reshape(U, R, R)
            mask = (cnt < MIN_OCC).reshape(R, R)
            n = dict.fromkeys(CLASSES + ('image',), 0)
            n_multi, n_extra, shuffle, shuffle_cell = 0, 0, [], []
            n_main, n_tests, n_lost_inv, n_lost_main = 0, 0, 0, 0
            recs, pool, im_all = [], [], {}
            vr_all, vc_all = np.nonzero(rmask & ~mask)                  # valid bins, main included
            for u in place:
                F = all_fields(maps[u], mask, regs, frac, ref_peak=ref[u])
                if not F:
                    continue
                n_main += 1
                F0 = F[0]
                im0 = image_points(env, F0['centroid'][None])[0]          # (J, 2)
                if hacc and vset != 'all':
                    Sh, ch = hacc[(vset, tau)]
                    a0 = heading_rates(Sh, ch, u, F0['rows'], F0['cols'], R)
                    th = int(np.nanargmax(a0))
                    for j in range(J):
                        gi = S_['img'][j, S_['lut'][F0['rows'], F0['cols']]]
                        gi = gi[gi >= 0]
                        gr_, gc_ = S_['cells'][gi].T
                        ok = ~mask[gr_, gc_]
                        if not ok.any():
                            continue
                        a1 = heading_rates(Sh, ch, u, gr_[ok], gc_[ok], R)
                        k = S_['heading_shift'][j]
                        urows.append(extra_cols | dict(
                            field_frac=frac, threshold=tau, visit_set=vset, unit=u, n_fields=len(F),
                            image=j, twin_shift=k, dom_heading=th, n_image_cells=int(ok.sum()),
                            act_total=float(np.nansum(a1)),
                            **{f'act_d{d_}': float(a1[(th + k + d_) % 4]) for d_ in range(4)}))
                f0 = F0['rows'] * R + F0['cols']
                valid = rmask & ~mask
                valid[F0['rows'], F0['cols']] = False
                vr, vc = np.nonzero(valid)
                d_valid = np.full(len(vr), np.inf)
                for j in range(J):
                    if not np.isnan(im0[j, 0]):
                        dj = np.hypot(vr - im0[j, 0], vc - im0[j, 1])
                        d_valid = np.minimum(d_valid, dj)
                        n_tests += 1                          # can a field at g.x0 be seen here?
                        if not (np.hypot(vr_all - im0[j, 0], vc_all - im0[j, 1]) <= TOL).any():
                            n_lost_inv += 1
                        elif not (dj <= TOL).any():
                            n_lost_main += 1
                if len(F) < 2:
                    continue
                n_multi += 1
                cell_rate = float((d_valid <= TOL).mean()) if len(vr) else np.nan
                dil0 = dilate4(F0['rows'], F0['cols'], R)
                valid_place = rmask & ~mask & ~dil0
                im_all[u] = im0
                per_region = {}
                pool += [(u, f['centroid'], region_of(env, f['centroid'])) for f in F[1:]]
                for rank, f in enumerate(F[1:], 1):
                    n_extra += 1
                    rk = region_of(env, f['centroid'])
                    n_img_before = n['image']
                    hit_rate = placement_hit_rate(f, valid_place, im0, R)
                    shuffle.append(hit_rate)
                    shuffle_cell.append(cell_rate)
                    d = np.linalg.norm(im0 - f['centroid'][None], axis=1)
                    j = int(np.nanargmin(d)) if np.isfinite(d).any() else -1
                    sep = np.nan
                    if j >= 0 and d[j] <= TOL:
                        f1 = f['rows'] * R + f['cols']
                        sep = float((sb[f0, j].sum() + sb[f1, inv[j]].sum()) / (cnt[f0].sum() + cnt[f1].sum()))
                        n['image'] += 1
                        if vset == 'all':
                            cls = 'image'
                        else:
                            cls = 'forced' if sep < tau else 'overfolded'
                            n[cls] += 1
                    else:
                        cls = 'unexplained'
                        n[cls] += 1
                    hrow = {}
                    if hacc and cls in ('forced', 'overfolded'):
                        Sh, ch = hacc[(vset, tau)]
                        a0 = heading_rates(Sh, ch, u, F0['rows'], F0['cols'], R)
                        a1 = heading_rates(Sh, ch, u, f['rows'], f['cols'], R)
                        th, k = int(np.nanargmax(a0)), S_['heading_shift'][j]
                        fs = [a1[(th + s_) % 4] / np.nansum(a1) for s_ in range(4)]
                        hrow = dict(dom_heading=th, twin_shift=k, frac_twin=fs[k], act_total=float(np.nansum(a1)),
                                    **{f'frac_s{s_}': fs[s_] for s_ in range(4)},
                                    **{f'frac_d{d_}': fs[(k + d_) % 4] for d_ in range(4)},
                                    **{f'act_d{d_}': float(a1[(th + k + d_) % 4]) for d_ in range(4)})
                    frows.append(extra_cols | dict(
                        field_frac=frac, threshold=tau, visit_set=vset, unit=u, rank=rank,
                        peak_ratio=f['peak'] / F0['peak'], area=f['area'],
                        row=f['centroid'][0], col=f['centroid'][1],
                        main_row=F0['centroid'][0], main_col=F0['centroid'][1],
                        image=j, image_dist=float(d[j]) if j >= 0 else np.nan, sep=sep, cls=cls,
                        shuffle_hit_rate=hit_rate, shuffle_cell_rate=cell_rate) | hrow)
                    nx_, ni_ = per_region.get(rk, (0, 0))
                    per_region[rk] = (nx_ + 1, ni_ + n['image'] - n_img_before)
                recs.append((u, per_region, dil0))
            rates, n_slots, obs_slots = borrow_null(recs, pool, im_all, R)
            fr = (lambda k: n[k] / n_extra if n_extra else np.nan)
            split = vset != 'all'
            rows.append(extra_cols | dict(
                threshold=tau, visit_set=vset, field_frac=frac, n_steps=int(cnt.sum()),
                frac_invalid_bins=float(mask[rmask].mean()), n_main_fields=n_main,
                n_image_tests=n_tests,
                frac_image_tests_lost_invalid=n_lost_inv / n_tests if n_tests else np.nan,
                frac_image_tests_lost_main=n_lost_main / n_tests if n_tests else np.nan,
                n_units=U, n_place_units=len(place), n_multifield_units=n_multi,
                n_extra_fields=n_extra,
                n_forced=n['forced'] if split else np.nan,
                n_overfolded=n['overfolded'] if split else np.nan,
                n_unexplained=n['unexplained'], n_image=n['image'],
                frac_forced=fr('forced') if split else np.nan,
                frac_overfolded=fr('overfolded') if split else np.nan,
                frac_unexplained=fr('unexplained'), frac_image=fr('image'),
                shuffle_image_rate=float(np.nanmean(shuffle)) if shuffle else np.nan,
                shuffle_cell_rate=float(np.nanmean(shuffle_cell)) if shuffle_cell else np.nan,
                shuffle_borrow_rate=float(rates.mean()) if rates is not None else np.nan,
                shuffle_borrow_lo95=float(np.percentile(rates, 2.5)) if rates is not None else np.nan,
                shuffle_borrow_hi95=float(np.percentile(rates, 97.5)) if rates is not None else np.nan,
                n_borrow_slots=n_slots, frac_image_borrow_slots=obs_slots,
                p_image_vs_borrow=(float((1 + (rates >= obs_slots - 1e-12).sum()) / (1 + len(rates)))
                                   if rates is not None else np.nan)))
    return (rows, frows) if hd is None else (rows, frows, urows)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {path} ({len(rows)} rows)', flush=True)


# ---------------------------------------------------------------- real networks
def checkpoint(env, hd, seed):
    if env in ROOMS:
        return RUNS / 'j3_comp/compartment' / env / f'seed_{seed}' / 'ckpt_final.pt'
    return RUNS / 'j1_main' / env / hd / f'seed_{seed}' / 'ckpt_final.pt'


def run_networks(a):
    import torch
    import project5_symmetry.analysis.spectral_learning as SL
    from project5_symmetry.analysis.room_decoding_block import collect_with_ids
    from project5_symmetry.analysis.run_spectrum import collect, identify, model_from_checkpoint
    torch.set_num_threads(a.threads)
    env, hd = a.env, ('full' if a.env in ROOMS else a.hd)
    tag = env if env in ROOMS else f'{env}_{hd}'
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S_ = setup(env)
    ds = SL.LazyTrajectories(dataset_dir(env))
    # The model returns T - k hidden states per trajectory (k-step rollout); collect keeps that many
    # states per path, and the last path is cut at n_states. The observer runs on the full paths and
    # the same steps are kept: B at step t depends on steps <= t only, so the cut is exact.
    ck0 = torch.load(checkpoint(env, hd, a.seeds[0]), map_location='cpu', weights_only=False)
    obs0, act0, _, _ = ds[0]
    with torch.no_grad():
        L = model_from_checkpoint(ck0, torch.device('cpu'))(obs0.unsqueeze(0), act0.unsqueeze(0))[1].shape[1]
    T = act0.shape[0]
    del ck0
    n_traj = -(-a.n_states // L)
    paths = load_paths(ds, n_traj * T)
    rc, B = observer(S_, paths, hd)
    take = np.minimum(L, a.n_states - L * np.arange(n_traj))
    keep = (np.arange(T)[None, :] < take[:, None]).ravel()
    rc, B = rc[keep], B[keep]
    pos_ref = np.concatenate([p['pos'] for p in paths])[keep]
    heading = np.concatenate([p['heading'] for p in paths])[keep] if a.heading_check else None
    print(f'{tag}: {L} of {T} steps per path kept (model output length), {n_traj} paths', flush=True)
    sets = visit_sets(B)
    print(f'{tag}: {len(rc)} steps, J={S_["J"]}, heading shifts {S_["heading_shift"]}, '
          + ', '.join(f'{v}@{t}: {int(m.sum())}' for (v, t), m in sets.items()), flush=True)
    rows, frows, urows = [], [], []
    for seed in a.seeds:
        path = checkpoint(env, hd, seed)
        ck = torch.load(path, map_location='cpu', weights_only=False)
        torch.manual_seed(0)
        model = model_from_checkpoint(ck, torch.device('cpu'))
        if env in ROOMS:
            if ck['meta'].get('hd_mode', 'full') != 'full' or ck['meta'].get('mode') != env:
                raise AssertionError(f'{path}: unexpected meta {ck["meta"]}')
            H, pos, _ = collect_with_ids(model, ds, a.n_states, seed=0)
        else:
            cond, hd_ck, _ = identify(path, ck['meta'])
            if (cond, hd_ck) != (env, hd):
                raise AssertionError(f'{path}: meta says {cond}/{hd_ck}')
            H, pos = collect(model, ds, hd, a.n_states, torch.device('cpu'), seed=0)
        if not np.array_equal(pos, pos_ref):
            raise AssertionError('collected positions differ from the observer trajectories')
        ident = dict(network=f'{tag}_s{seed}', env=env, hd_mode=hd, seed=seed, step=str(ck['step']),
                     h_min=float(H.min()))
        res = analyse(H, rc, B, S_, ident, hd=heading)
        rows += res[0]
        frows += res[1]
        urows += res[2] if heading is not None else []
        r = res[0]
        del H, model, ck
        print(f'  {tag} seed {seed}: {time.time() - t0:.0f}s', flush=True)
        for x in r:
            if x['field_frac'] == 0.5:
                print(f'    {x["visit_set"]:>10s} tau={x["threshold"]}: place={x["n_place_units"]} '
                      f'multi={x["n_multifield_units"]} extra={x["n_extra_fields"]} '
                      f'forced={x["frac_forced"]:.3f} over={x["frac_overfolded"]:.3f} '
                      f'unexpl={x["frac_unexplained"]:.3f} shuffle={x["shuffle_image_rate"]:.3f} '
                      f'invalid_bins={x["frac_invalid_bins"]:.3f} '
                      f'lost_invalid={x["frac_image_tests_lost_invalid"]:.3f} '
                      f'lost_main={x["frac_image_tests_lost_main"]:.3f}',
                      flush=True)
    write_csv(out / f'field_class_{tag}.csv', rows)
    write_csv(out / f'field_class_{tag}_fields.csv', frows)
    if urows:
        write_csv(out / f'field_class_{tag}_unselected.csv', urows)
    print('NOTE:', UPPER_BOUND_NOTE, flush=True)


def summarize(a):
    import pandas as pd
    d = Path(a.out_dir)
    files = sorted(f for f in d.glob('field_class_*.csv')
                   if not f.name.endswith('_fields.csv') and f.name != 'field_class_summary.csv')
    out = []
    for f in files:
        x = pd.read_csv(f)
        for (vset, tau, frac), g in x.groupby(['visit_set', x['threshold'].fillna(-1), 'field_frac']):
            r = dict(file=f.name, visit_set=vset, threshold=tau if tau >= 0 else np.nan,
                     field_frac=frac, n_networks=len(g),
                     n_networks_with_extras=int((g['n_extra_fields'] > 0).sum()),
                     total_extra_fields=int(g['n_extra_fields'].sum()))
            for c in ('frac_invalid_bins', 'frac_image_tests_lost_invalid', 'frac_image_tests_lost_main',
                      'n_place_units', 'n_multifield_units',
                      'n_extra_fields', 'frac_forced',
                      'frac_overfolded', 'frac_unexplained', 'frac_image', 'shuffle_image_rate',
                      'shuffle_cell_rate', 'shuffle_borrow_rate', 'shuffle_borrow_lo95', 'shuffle_borrow_hi95',
                      'frac_image_borrow_slots', 'p_image_vs_borrow'):
                r[f'median_{c}'] = float(g[c].median())
                r[f'min_{c}'] = float(g[c].min())
                r[f'max_{c}'] = float(g[c].max())
            out.append(r)
    write_csv(d / 'field_class_summary.csv', out)
    print('NOTE:', UPPER_BOUND_NOTE, flush=True)


# ---------------------------------------------------------------- selftest
def synth_H(rc, specs, sigma, rng, noise=0.05):
    """specs[u] = [(row, col, amplitude), ...]; rate = sum of Gaussian bumps + N(0, noise)."""
    H = np.empty((len(rc), len(specs)), np.float32)
    r, c = rc[:, 0].astype(float), rc[:, 1].astype(float)
    for u, sp_u in enumerate(specs):
        h = np.zeros(len(rc))
        for (r0, c0, amp) in sp_u:
            h += amp * np.exp(-((r - r0) ** 2 + (c - c0) ** 2) / (2 * sigma ** 2))
        H[:, u] = h + rng.normal(0, noise, len(rc))
    return H


def random_centre(env, rng):
    r0, c0, h, w = regions(env)[rng.integers(len(regions(env)))]
    return np.array([r0 + rng.uniform(0, h - 1), c0 + rng.uniform(0, w - 1)])


def image_specs(env, U, amp, rng, min_sep=6.0):
    """Two-field units: x0 and its image g.x0 (g drawn from the elements), amplitude amp."""
    specs = []
    while len(specs) < U:
        x0 = random_centre(env, rng)
        im = image_points(env, x0[None])[0]
        j = rng.integers(len(im))
        if np.linalg.norm(im[j] - x0) < min_sep:
            continue
        specs.append([(x0[0], x0[1], 1.0), (im[j, 0], im[j, 1], amp)])
    return specs


def random_specs(env, U, rng, min_sep):
    """Main field at x0; second field centred on a uniformly drawn region cell >= 1 cell from the
    region edge (the field is not cut by a wall) and >= min_sep from x0 (it does not merge).
    Returns specs and the generator's own image hit rate (mean over units)."""
    interior = np.zeros_like(region_mask(env))
    for r0, c0, h, w in regions(env):
        interior[r0 + 1:r0 + h - 1, c0 + 1:c0 + w - 1] = True
    cr, cc = np.nonzero(interior)
    specs, expect = [], []
    while len(specs) < U:
        x0 = random_centre(env, rng)
        ok = np.nonzero(np.hypot(cr - x0[0], cc - x0[1]) >= min_sep)[0]
        im = image_points(env, x0[None])[0]
        d = np.full(len(ok), np.inf)
        for j in range(len(im)):
            if not np.isnan(im[j, 0]):
                d = np.minimum(d, np.hypot(cr[ok] - im[j, 0], cc[ok] - im[j, 1]))
        k = rng.choice(ok)
        specs.append([(x0[0], x0[1], 1.0), (cr[k], cc[k], 1.0)])
        expect.append(float((d <= TOL).mean()))
    return specs, float(np.mean(expect))


def pick(rows, vset, tau, frac):
    for r in rows:
        if r['visit_set'] == vset and r['field_frac'] == frac and (
                (np.isnan(tau) and np.isnan(r['threshold'])) or r['threshold'] == tau):
            return r
    raise KeyError((vset, tau, frac))


def selftest(a):
    import project5_symmetry.analysis.spectral_learning as SL
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    checks, sweep, all_rows = [], [], []

    def check(name, value, ok, crit):
        checks.append(dict(check=name, value=value, criterion=crit, passed=bool(ok)))
        print(('PASS ' if ok else 'FAIL ') + f'{name}: {value} ({crit})', flush=True)

    def run(tag, H, rc, B, S_):
        rows, frows = analyse(H, rc, B, S_, dict(scenario=tag))
        all_rows.extend(rows)
        return rows, frows

    obs = {}
    for env, modes in (('s2', ('const', 'full')), ('translation', ('full',)), ('rotation', ('full',))):
        S_ = setup(env)
        paths = load_paths(SL.LazyTrajectories(dataset_dir(env)), a.n_states)
        for hd in modes:
            rc, B = observer(S_, paths, hd)
            obs[(env, hd)] = (S_, rc, B)
            bm = np.nanmin(B, 1)
            print(f'{env}/{hd}: J={S_["J"]} shifts={S_["heading_shift"]} steps={len(B)} '
                  f'with image={int((~np.isnan(bm)).sum())}; share of those resolved: '
                  f'@0.99 {np.mean(bm[~np.isnan(bm)] >= .99):.3f}, @0.9 {np.mean(bm[~np.isnan(bm)] >= .9):.3f}',
                  flush=True)
    sig = {'s2': 1.0, 'translation': 0.8, 'rotation': 0.8}

    # 1, 2: pure forced (s2 const) and pure over-folded (s2 full): the same units
    U = 200
    specs = image_specs('s2', U, 1.0, rng)
    for hd, vset, cls in (('const', 'unresolved', 'forced'), ('full', 'resolved', 'overfolded')):
        S_, rc, B = obs[('s2', hd)]
        rows, _ = run(f's2_{hd}_image', synth_H(rc, specs, sig['s2'], rng), rc, B, S_)
        for frac in FIELD_FRACS:
            r = pick(rows, 'all', np.nan, frac)
            check(f's2/{hd} image units, all visits, frac {frac}: frac_image', round(r['frac_image'], 4),
                  r['frac_image'] > 0.95, '> 0.95')
            for tau in TAUS:
                r = pick(rows, vset, tau, frac)
                check(f's2/{hd} image units, {vset} tau {tau} frac {frac}: frac_{cls}',
                      round(r[f'frac_{cls}'], 4), r[f'frac_{cls}'] > 0.95, '> 0.95')
                check(f's2/{hd} image units, {vset} tau {tau} frac {frac}: multifield / U',
                      r['n_multifield_units'] / U, r['n_multifield_units'] / U >= 0.9, '>= 0.9')

    # 3: random second fields hit an image at the shuffle rate (all visits)
    for env, hd, min_sep in (('s2', 'const', 6.0), ('translation', 'full', 5.0)):
        S_, rc, B = obs[(env, hd)]
        U = 500
        specs3, q_gen = random_specs(env, U, rng, min_sep)
        rows, _ = run(f'{env}_random', synth_H(rc, specs3, sig[env], rng), rc, B, S_)
        for frac in FIELD_FRACS:
            r = pick(rows, 'all', np.nan, frac)
            n = r['n_extra_fields']
            for name, q in (('shuffle_image_rate', r['shuffle_image_rate']), ('generator rate', q_gen)):
                tol = 3 * np.sqrt(q * (1 - q) / n) + 0.01
                check(f'{env} random units, all visits, frac {frac}: frac_image vs {name} {q:.4f} (n={n}; '
                      f'shuffle_cell_rate {r["shuffle_cell_rate"]:.4f})',
                      round(r['frac_image'], 4), abs(r['frac_image'] - q) <= tol, f'|diff| <= {tol:.4f}')
            check(f'{env} random units, all visits, frac {frac}: multifield / U', r['n_multifield_units'] / U,
                  r['n_multifield_units'] / U >= 0.9, '>= 0.9')

    # 4: one field -> no extra fields on any map
    for env, hd in (('s2', 'const'), ('translation', 'full')):
        S_, rc, B = obs[(env, hd)]
        specs1 = [[(*random_centre(env, rng), 1.0)] for _ in range(200)]
        rows, _ = run(f'{env}_one_field', synth_H(rc, specs1, sig[env], rng), rc, B, S_)
        tot = sum(r['n_extra_fields'] for r in rows)
        check(f'{env} one-field units: extra fields over all maps', tot, tot == 0, '== 0')

    # 5: permuted separability table (s2). Blocks of 3 x 3 cells; a block pair {b, g.b} uses the
    # full-signal table if flagged and the const-signal table otherwise. Units sit at block centres.
    S_c, rc, Bc = obs[('s2', 'const')]
    _, _, Bf = obs[('s2', 'full')]
    blk = lambda r, c: ((np.asarray(r) - 1) // 3) * 6 + (np.asarray(c) - 1) // 3     # 36 blocks
    centres = [(2 + 3 * i, 2 + 3 * j) for i in range(6) for j in range(6)]
    pair = {}
    for (r, c) in centres:
        gr, gc = 19 - r, 19 - c
        pair[int(blk(r, c))] = min(int(blk(r, c)), int(blk(gr, gc)))
    pid = np.array([pair[b] for b in range(36)])
    pairs = np.unique(pid)                                               # 18 block pairs
    use = [(r, c) for (r, c) in centres if np.hypot(2 * r - 19, 2 * c - 19) >= 6]
    specs5 = [[(r, c, 1.0), (19 - r, 19 - c, 1.0)] for (r, c) in use for _ in range(2)]
    unit_pair = np.array([pair[int(blk(r, c))] for (r, c) in use for _ in range(2)])
    used_pairs = np.unique(unit_pair)
    flag = dict.fromkeys(pairs, False)
    for p_ in rng.choice(used_pairs, len(used_pairs) // 2, replace=False):
        flag[p_] = True
    step_pair = pid[blk(rc[:, 0], rc[:, 1])]
    H5 = synth_H(rc, specs5, 0.7, rng)
    frac5 = 0.5

    def split_diff(fl):
        """Over-folded share (resolved + unresolved maps) of units on truly flagged pairs minus
        that of units on unflagged pairs, per tau, when the observer table follows `fl`."""
        on = np.zeros(36, bool)
        on[[p_ for p_ in pairs if fl[p_]]] = True
        Bm = np.where(on[step_pair][:, None], Bf, Bc)
        _, frows = analyse(H5, rc, Bm, S_c, dict(scenario='s2_permutation'))
        out = {}
        for tau in TAUS:
            share = {}
            for truth in (True, False):
                fs = [f for f in frows if flag[unit_pair[f['unit']]] == truth and f['threshold'] == tau
                      and f['field_frac'] == frac5 and f['cls'] in ('forced', 'overfolded')]
                share[truth] = float(np.mean([f['cls'] == 'overfolded' for f in fs])) if fs else np.nan
            out[tau] = (share[True] - share[False], share)
        return out

    true_d = split_diff(flag)
    perm_d = []
    for k in range(20):
        perm = rng.permutation(used_pairs)
        fl = dict.fromkeys(pairs, False)
        fl.update({p_: flag[q_] for p_, q_ in zip(used_pairs, perm)})
        perm_d.append(split_diff(fl))
    for tau in TAUS:
        d0, sh0 = true_d[tau]
        check(f's2 permutation, tau {tau}: over-folded share flagged - unflagged, true table '
              f'({sh0[True]:.3f} - {sh0[False]:.3f})', round(d0, 4), d0 > 0.5, '> 0.5')
        m = float(np.mean([x[tau][0] for x in perm_d]))
        check(f's2 permutation, tau {tau}: mean difference over 20 permuted tables', round(m, 4),
              abs(m) < 0.15, '|mean| < 0.15')

    # 6: second-field amplitude sweep 0.3 .. 1.0 of the main peak
    for hd, vset, cls in (('const', 'unresolved', 'forced'), ('full', 'resolved', 'overfolded')):
        S_, rc, B = obs[('s2', hd)]
        for amp in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            U = 100
            sp6 = image_specs('s2', U, amp, rng)
            rows, _ = run(f's2_{hd}_amp{amp}', synth_H(rc, sp6, sig['s2'], rng), rc, B, S_)
            for frac in FIELD_FRACS:
                r = pick(rows, vset, 0.99, frac)
                det = r['n_multifield_units'] / U
                pur = r[f'frac_{cls}']
                sweep.append(dict(signal=hd, visit_set=vset, amplitude=amp, field_frac=frac, n_units=U,
                                  detected=det, n_extra=r['n_extra_fields'], purity=pur,
                                  frac_unexplained=r['frac_unexplained']))
                print(f'  sweep s2/{hd} amp {amp} frac {frac}: detected {det:.2f} '
                      f'n_extra {r["n_extra_fields"]} {cls} {pur:.3f}', flush=True)
                if r['n_extra_fields'] >= 20:
                    check(f'sweep s2/{hd} amp {amp} frac {frac}: frac_{cls}', round(pur, 4), pur > 0.95, '> 0.95')
                if amp == 1.0:
                    check(f'sweep s2/{hd} amp 1.0 frac {frac}: detected', det, det >= 0.9, '>= 0.9')
                if amp <= frac - 0.1 + 1e-9:
                    check(f'sweep s2/{hd} amp {amp} frac {frac}: detected below threshold', det, det <= 0.1,
                          '<= 0.1')

    # 7: two rooms, real per-visit tables
    for env in ROOMS:
        S_, rc, B = obs[(env, 'full')]
        U = 200
        rows, _ = run(f'{env}_image', synth_H(rc, image_specs(env, U, 1.0, rng), sig[env], rng), rc, B, S_)
        for frac in FIELD_FRACS:
            r = pick(rows, 'all', np.nan, frac)
            check(f'{env} image units, all visits, frac {frac}: frac_image', round(r['frac_image'], 4),
                  r['frac_image'] > 0.95, '> 0.95')
            for tau in TAUS:
                tests = [('resolved', 'overfolded')] + ([('unresolved', 'forced')] if env == 'translation' else [])
                for vset, cls in tests:
                    r = pick(rows, vset, tau, frac)
                    check(f'{env} image units, {vset} tau {tau} frac {frac}: frac_{cls}',
                          round(r[f'frac_{cls}'], 4), r[f'frac_{cls}'] > 0.95, '> 0.95')
                    need = 0.5 if env == 'translation' else 0.9
                    check(f'{env} image units, {vset} tau {tau} frac {frac}: multifield / U',
                          r['n_multifield_units'] / U, r['n_multifield_units'] / U >= need, f'>= {need}')

    write_csv(out / 'selftest_checks.csv', checks)
    write_csv(out / 'selftest_sweep.csv', sweep)
    write_csv(out / 'selftest_rows.csv', all_rows)
    n_fail = sum(not c['passed'] for c in checks)
    print(f'{len(checks) - n_fail} / {len(checks)} checks passed', flush=True)
    if n_fail:
        raise SystemExit('selftest failed')
    return checks


def pooled_d(df):
    """Activity-weighted fractions at offsets d = 0..3 from the twin heading (d = 0 is the twin)."""
    tot = np.nansum(df['act_total'])
    return [float(np.nansum(df[f'act_d{d_}']) / tot) if tot > 0 else np.nan for d_ in range(4)]


def heading_summary(a):
    """Per network and visit set (field_frac 0.5, tau 0.99), side by side:
      selected     forced / over-folded image fields: mean frac_d (unweighted) and pooled frac_d
                   (activity-weighted);
      unselected   heading rates on g.F0 for every main field, no detection at the image:
                   pooled frac_d over multi-field units (n_fields >= 2) and over all place units.
    d = offset from the twin heading; d = 0 is the twin; 0.25 = heading-untuned."""
    import pandas as pd
    d = Path(a.out_dir)
    out = []
    for f in sorted(d.glob('field_class_*_fields.csv')):
        x = pd.read_csv(f)
        uf = Path(str(f).replace('_fields.csv', '_unselected.csv'))
        if 'frac_twin' not in x or not uf.exists():
            continue
        y = pd.read_csv(uf)
        x = x[(x.field_frac == 0.5) & (x.threshold == 0.99) & x.cls.isin(['forced', 'overfolded'])]
        y = y[(y.field_frac == 0.5) & (y.threshold == 0.99)]
        for (net, vset), g in y.groupby(['network', 'visit_set']):
            sel = x[(x.network == net) & (x.visit_set == vset)]
            multi = g[g.n_fields >= 2]
            r = dict(network=net, visit_set=vset, twin_shifts=','.join(str(k) for k in sorted(g.twin_shift.unique())),
                     n_selected_fields=len(sel), n_unselected_tests_multi=len(multi), n_unselected_tests_place=len(g),
                     untuned_level=0.25)
            for d_ in range(4):
                r[f'sel_mean_frac_d{d_}'] = float(sel[f'frac_d{d_}'].mean()) if len(sel) else np.nan
            for name, df in (('sel_pooled', sel), ('unsel_multi_pooled', multi), ('unsel_place_pooled', g)):
                for d_, v in enumerate(pooled_d(df) if len(df) else [np.nan] * 4):
                    r[f'{name}_frac_d{d_}'] = v
            out.append(r)
    write_csv(d / 'heading_check_summary.csv', out)


def selftest_heading(a):
    """Known answers for the heading check on real trajectories and observer tables. Units fire at
    x0 only at heading th0 and at the image g.x0 only at heading th0 + s:
      twin       s = k (the element's heading shift)   -> frac at d = 0 ~ 1
      wrong      s = a non-twin shift                  -> frac at d = 0 ~ 0, at d = s - k ~ 1
      untuned    both fields at every heading          -> every frac ~ 0.25
    Two constructions, both kept:
      original   equal heading-tuned bumps. The walk keeps occupancy under the twin map but not under
                 a non-twin map (forward into a wall is a no-op), so a wrong unit's pooled image field
                 can fall below threshold. Its detection count is a RECORDED result (gate = False):
                 it measures the detection bias of the selected measure (first run: 3 of 28 checks
                 failed on it, heading_check/selftest_run1_failed).
      matched    the image bump is scaled by occ_share(x0, th0) / occ_share(g.x0, th0 + s) (heading
                 share of the steps on cells within 1.5 cells of each centre): equal pooled fields.
    Every other check gates, with the criteria of the first run. The unselected measure is checked
    on both constructions, over multi-field units and over all place units."""
    import project5_symmetry.analysis.spectral_learning as SL
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    checks = []

    def check(name, value, ok, crit, gate=True):
        checks.append(dict(check=name, value=value, criterion=crit, passed=bool(ok), gate=gate))
        print(('PASS ' if ok else 'FAIL ') + ('' if gate else '[recorded, not gated] ')
              + f'{name}: {value} ({crit})', flush=True)

    for env, wrong, vsets, sigma in (('s2', 0, ('resolved',), 1.0), ('s4', 0, ('resolved',), 1.0),
                                     ('translation', 2, ('resolved', 'unresolved'), 0.8)):
        S_ = setup(env)
        paths = load_paths(SL.LazyTrajectories(dataset_dir(env)), a.n_states)
        rc, B = observer(S_, paths, 'full')
        hd = np.concatenate([p['heading'] for p in paths])
        r, c = rc[:, 0].astype(float), rc[:, 1].astype(float)
        R = S_['R']
        occ = np.zeros((R * R, 4))
        np.add.at(occ, (rc[:, 0] * R + rc[:, 1], hd), 1)
        gr, gc = np.divmod(np.arange(R * R), R)

        def share(centre, h):
            near = np.hypot(gr - centre[0], gc - centre[1]) <= 1.5
            return occ[near, h].sum() / occ[near].sum()

        cols, labels = [], []
        for cons in ('original', 'matched'):
            for kind in ('twin', 'wrong', 'untuned'):
                for x0, im in ((sp_[0], sp_[1]) for sp_ in image_specs(env, 60, 1.0, rng)):
                    jj = int(np.argmin(np.linalg.norm(image_points(env, np.array(x0[:2])[None])[0]
                                                      - np.array(im[:2]), axis=1)))
                    th0 = int(rng.integers(4))
                    s_ = S_['heading_shift'][jj] if kind == 'twin' else wrong
                    on0 = np.ones(len(hd), bool) if kind == 'untuned' else hd == th0
                    on1 = np.ones(len(hd), bool) if kind == 'untuned' else hd == (th0 + s_) % 4
                    g0 = np.exp(-((r - x0[0]) ** 2 + (c - x0[1]) ** 2) / (2 * sigma ** 2))
                    g1 = np.exp(-((r - im[0]) ** 2 + (c - im[1]) ** 2) / (2 * sigma ** 2))
                    if cons == 'matched' and kind != 'untuned':
                        g1 = g1 * share(x0, th0) / share(im, (th0 + s_) % 4)
                    cols.append((g0 * on0 + g1 * on1 + rng.normal(0, 0.05, len(hd))).astype(np.float32))
                    labels.append((cons, kind))
        H = np.stack(cols, 1)
        del cols
        _, frows, urows = analyse(H, rc, B, S_, dict(scenario=f'{env}_heading'), hd=hd)
        for vset in vsets:
            for cons in ('original', 'matched'):
                for kind in ('twin', 'wrong', 'untuned'):
                    us = [u for u, lab in enumerate(labels) if lab == (cons, kind)]
                    keep = lambda f: (f['visit_set'] == vset and f['threshold'] == 0.99 and f['field_frac'] == 0.5
                                      and labels[f['unit']] == (cons, kind))
                    fs = [f for f in frows if keep(f) and 'frac_twin' in f]
                    ys = [y for y in urows if keep(y)]
                    tag = f'{env} {vset} {cons} {kind}'
                    check(f'{tag}: image fields / units', f'{len(fs)}/{len(us)}', len(fs) >= 0.9 * len(us), '>= 0.9',
                          gate=not (cons == 'original' and kind == 'wrong'))
                    # v: fractions at offsets d = 0..3 from the twin; w: fraction at the dominant-relative
                    # shift `wrong` (the wrong unit's image heading; its offset from the twin varies in s4)
                    meas = []
                    if fs:
                        meas.append(('selected mean', [float(np.mean([f[f'frac_d{d_}'] for f in fs])) for d_ in range(4)],
                                     float(np.mean([f[f'frac_s{wrong}'] for f in fs]))))
                    else:
                        meas.append(('selected mean', None, None))
                    for name, sub in (('unselected multi-field', [y for y in ys if y['n_fields'] >= 2]),
                                      ('unselected place', ys)):
                        if not sub:
                            meas.append((name, None, None))
                            continue
                        tot = np.nansum([y['act_total'] for y in sub])
                        v = [float(np.nansum([y[f'act_d{d_}'] for y in sub]) / tot) for d_ in range(4)]
                        w = float(np.nansum([y[f'act_d{(wrong - y["twin_shift"]) % 4}'] for y in sub]) / tot)
                        meas.append((f'{name} pooled (n={len(sub)})', v, w))
                    for name, v, w in meas:
                        if v is None:
                            check(f'{tag}: {name}: no tests', 0, False, '> 0 tests')
                            continue
                        vr = [round(x, 3) for x in v]
                        if kind == 'twin':
                            check(f'{tag}: {name} frac at d=0 {vr}', vr[0], v[0] > 0.9, '> 0.9')
                        elif kind == 'wrong':
                            check(f'{tag}: {name} frac at d=0 {vr}', vr[0], v[0] < 0.1, '< 0.1')
                            check(f'{tag}: {name} frac at the wrong heading (shift {wrong} from dominant)',
                                  round(w, 3), w > 0.9, '> 0.9')
                        else:
                            dev = max(abs(x - .25) for x in v)
                            check(f'{tag}: {name} {vr}', round(dev, 4), dev < 0.05, '|frac - 0.25| < 0.05 at every d')
    write_csv(out / 'heading_selftest_checks.csv', checks)
    gated = [c for c in checks if c['gate']]
    n_fail = sum(not c['passed'] for c in gated)
    print(f'{len(gated) - n_fail} / {len(gated)} gated checks passed; '
          f'{sum(c["passed"] for c in checks if not c["gate"])} / {sum(not c["gate"] for c in checks)} recorded checks passed',
          flush=True)
    if n_fail:
        raise SystemExit('heading selftest failed')
    return checks


def selftest_borrow(a):
    """Known answers for shuffle_borrow_rate on real trajectories and observer tables.
      clustered random   main fields near one hotspot A, extra fields near g.A, drawn independently per
                         unit (no unit-level pairing). The borrowed positions carry the same
                         population clustering, so the borrow rate must exceed the uniform rate
                         (shuffle_cell_rate) and the observed image share must not beat the borrow
                         null (p_image_vs_borrow > 0.01).
      real structure     main fields near A, each unit's extra field at its own g.x0: the observed
                         share must beat the borrow null (p < 0.01, observed > 97.5th percentile).
    Jitter N(0, 1 cell) per coordinate, kept inside the region; 300 units per case."""
    import project5_symmetry.analysis.spectral_learning as SL
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2)
    checks, rows_all = [], []

    def check(name, value, ok, crit):
        checks.append(dict(check=name, value=value, criterion=crit, passed=bool(ok)))
        print(('PASS ' if ok else 'FAIL ') + f'{name}: {value} ({crit})', flush=True)

    for env, hd_mode, A, sigma, vsets in (('s2', 'const', (5.0, 5.0), 1.0, (('all', np.nan), ('unresolved', 0.99))),
                                          ('translation', 'full', (ca.A0[0] + 1.5, ca.A0[1] + 1.5), 0.8,
                                           (('all', np.nan),))):
        S_ = setup(env)
        paths = load_paths(SL.LazyTrajectories(dataset_dir(env)), a.n_states)
        rc, B = observer(S_, paths, hd_mode)
        gA = image_points(env, np.array([A]))[0, 0]
        box = [b for b in regions(env)]

        def jitter(p):
            r0, c0, h, w = next(b for b in box if b[0] - 1 <= p[0] <= b[0] + b[2] and b[1] - 1 <= p[1] <= b[1] + b[3])
            q = np.array(p) + rng.normal(0, 1.0, 2)
            return np.clip(q, [r0, c0], [r0 + h - 1, c0 + w - 1])

        for case in ('clustered random', 'real structure'):
            specs = []
            for _ in range(300):
                x0 = jitter(A)
                e = jitter(gA) if case == 'clustered random' else image_points(env, x0[None])[0, 0]
                specs.append([(x0[0], x0[1], 1.0), (e[0], e[1], 1.0)])
            rows, _ = analyse(synth_H(rc, specs, sigma, rng), rc, B, S_, dict(scenario=f'{env} {case}'))
            rows_all += rows
            for vset, tau in vsets:
                for frac in FIELD_FRACS:
                    r = pick(rows, vset, tau, frac)
                    tag = f'{env} {case}, {vset} frac {frac}'
                    print(f'  {tag}: observed {r["frac_image_borrow_slots"]:.3f} borrow {r["shuffle_borrow_rate"]:.3f} '
                          f'[{r["shuffle_borrow_lo95"]:.3f}, {r["shuffle_borrow_hi95"]:.3f}] cell {r["shuffle_cell_rate"]:.3f} '
                          f'placement {r["shuffle_image_rate"]:.3f} slots {r["n_borrow_slots"]} p {r["p_image_vs_borrow"]:.4f}',
                          flush=True)
                    if case == 'clustered random':
                        check(f'{tag}: borrow rate vs uniform cell rate {r["shuffle_cell_rate"]:.4f}',
                              round(r['shuffle_borrow_rate'], 4), r['shuffle_borrow_rate'] > r['shuffle_cell_rate'],
                              '> uniform')
                        check(f'{tag}: p observed vs borrow', round(r['p_image_vs_borrow'], 4),
                              r['p_image_vs_borrow'] > 0.01, '> 0.01')
                    else:
                        check(f'{tag}: p observed vs borrow', round(r['p_image_vs_borrow'], 4),
                              r['p_image_vs_borrow'] < 0.01, '< 0.01')
                        check(f'{tag}: observed vs borrow 97.5th {r["shuffle_borrow_hi95"]:.4f}',
                              round(r['frac_image_borrow_slots'], 4),
                              r['frac_image_borrow_slots'] > r['shuffle_borrow_hi95'], '> 97.5th percentile')
    write_csv(out / 'borrow_selftest_checks.csv', checks)
    write_csv(out / 'borrow_selftest_rows.csv', rows_all)
    n_fail = sum(not c['passed'] for c in checks)
    print(f'{len(checks) - n_fail} / {len(checks)} checks passed', flush=True)
    if n_fail:
        raise SystemExit('borrow selftest failed')
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', choices=OPEN + ROOMS)
    ap.add_argument('--hd', default='full', choices=('full', 'axis', 'parity', 'const'))
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--n-states', type=int, default=N_STATES)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--heading-check', action='store_true', help='add heading fractions to image fields')
    ap.add_argument('--heading-selftest', action='store_true')
    ap.add_argument('--heading-summary', action='store_true')
    ap.add_argument('--borrow-selftest', action='store_true')
    a = ap.parse_args()
    (selftest if a.selftest else summarize if a.summarize else selftest_heading if a.heading_selftest
     else heading_summary if a.heading_summary else selftest_borrow if a.borrow_selftest else run_networks)(a)


if __name__ == '__main__':
    main()
