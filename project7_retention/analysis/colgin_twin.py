#!/usr/bin/env python3
"""Colgin et al. 2010 twin, test-time analysis: rate maps across the morph series, spatial and population-vector
correlation, the similarity-fraction curve and its stepness, and the per-field sigmoid test. Worlds:
project7_retention/pomdp/history_twins.py. Design source: CITATION_PROVENANCE.md, entry "History-dependent remapping
and acquired distinctions: source check (added 2026-11-21)", Colgin subsection (full-text details agent-verified only).
Nothing here has run on a network.

Input of every measure: per (unit, shape, session, local cell, heading) sums and counts of the hidden activity on
test paths in the morph world (`accumulate`); a session is one subset of a shape's paths (path index mod n_sessions),
the twin of one recording session in one enclosure. The first WARMUP steps of each path are dropped.

  rate maps     heading-balanced: the rate of a cell is the mean of its per-heading mean activations (the
                unit_battery.balanced rule), per shape and per session; NaN where unvisited. Units are ReLU, so rates
                are non-negative.
  common cells  cells present and visited in every shape (the disk's cells for the nested disk series).
  spatial r     per unit, Pearson r between the maps of two shapes over the cells visited in both; chance from
                N_CHANCE random unit pairings (Colgin: 1,000 random cell pairings).
  PV r          per common cell, Pearson r across units of the two shapes' rates; mean over cells.
  SF curve      twins.similarity_fraction on session vectors (rates on the common cells, concatenated over units):
                SF = cos(v, c_square) / (cos(v, c_circle) + cos(v, c_square)), a session left out of its own shape's
                centroid; the curve is the mean SF per shape in the series order (circle first, square last).
  stepness      twins.stepness of the SF curve: largest adjacent rise over the total rise (1: one step; 0.2: a line
                over six shapes); `jump_at` is the index i of the largest rise, between shape i and shape i + 1
                (2: the midpoint, between the third and the fourth shape; 0: the circle end).
  fields        per unit, the largest 4-connected region of common cells above FIELD_FRAC (0.2) of the peak of the
                unit's map averaged over shapes (Colgin, Methods, In-field rate analysis); in-field rate per shape and
                session = mean rate over the field cells. A field enters when its in-field rate reaches MIN_RATE x the
                95th percentile of unit peaks in at least one shape (Colgin: > 2 Hz; population-relative here, the
                rule v2 convention of twins.repetition_index).
  sigmoid test  per field, least squares on the (shape index, session in-field rate) points of three models:
                constant, line, sigmoid a + b / (1 + exp(-(x - x0) / w)), x0 in [0, 5], w in [W_MIN, W_MAX].
                'significant' (Colgin's criterion as recorded: fit P < 0.05): F test of sigmoid against constant,
                df (3, n - 4). 'abrupt' (ours): F test of sigmoid against line, df (2, n - 4), P < 0.05, because a
                ramp also beats a constant, AND step_frac >= STEP_FRAC (0.5), step_frac = the largest absolute
                change between neighbouring shapes' mean in-field rates over the range of those means (0.2 for a
                straight ramp over six shapes, 1 for a single step). The shape condition was added on 2026-11-22
                before any network: on the views as units (no network, session noise near zero) the F test alone
                called 144 of 147 fields abrupt, because without noise any curvature beats a line. slope = 1 / (4 w);
                transition point = x0. The rates of every criterion on planted steps, ramps and flat noise, and on
                the views, come from `calibrate` and are reported before any network.

Stages:
  calibrate  planted session values (step at the midpoint, step at the circle end, ramp, flat) at three noise
             levels, N_CAL fields each; the rates of 'significant' and 'abrupt'; also the full pipeline on a
             planted population over real morph-world paths. Writes <out>/calibration.json
  measure    one network checkpoint on the morph world: <out>/<tag>.json

Peak memory of `measure`: sums (U, shapes, sessions, cells per shape, 4 headings) = 500 x 6 x 8 x 144 x 4 x 8 B = 110 MB
twice (sums and counts share the index), plus one batch of hidden states BATCH x (T - k) x 500 x 4 B (50 x 795 x 500 x
4 = 80 MB) and torch (about 0.4 GB): under 1 GB.

    python -m project7_retention.analysis.colgin_twin calibrate --out DIR
    python -m project7_retention.analysis.colgin_twin measure --run RUN --step final --condition morph_disk --door 3 \\
        --out DIR --tag TAG
    python -m project7_retention.analysis.colgin_twin measure --views --condition morph_disk --door 3 --out DIR --tag TAG

--views (the input control, no network): the population is the view table itself (147 units, the vision channel's
mean at each state), on the same test paths; every measure as above. Peak memory: sums 147 x 6 x 8 x 144 x 4 x 8 B
(32 MB) and one batch of views 50 x 800 x 147 x 4 B (24 MB).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import numpy as np
from scipy import optimize, stats

from project7_retention.analysis import twins
from project7_retention.pomdp import history_twins as ht

WARMUP = 20
N_SESSIONS = 8
FIELD_FRAC = 0.2
MIN_RATE = 0.1
W_MIN, W_MAX = 0.05, 10.0
STEP_FRAC = 0.5
N_CHANCE = 1000
N_CAL = 500
BATCH = 50
ALPHA = 0.05


# ================================================================ accumulation and maps
def accumulate(H, states, world, n_sessions=N_SESSIONS, path_index=None, acc=None):
    """Add hidden states H (n, Tl, U) at states (n, Tl) to acc = dict(sum, count) of shape (U, K, S, side, side, 4)
    and (K, S, side, side, 4); K shapes, S sessions (path_index mod n_sessions). Steps before WARMUP and states
    outside the shapes are dropped."""
    side = int(world.params['side'])
    names = ht.CONDITIONS[world.params['condition']]
    K, U = len(names), H.shape[-1]
    if acc is None:
        acc = dict(sum=np.zeros((U, K, n_sessions, side, side, 4)), count=np.zeros((K, n_sessions, side, side, 4)))
    enc, row, col = ht.enclosure_table(world)
    n, Tl = states.shape
    pidx = np.arange(n) if path_index is None else np.asarray(path_index)
    sess = np.broadcast_to((pidx % n_sessions)[:, None], (n, Tl))[:, WARMUP:].ravel()
    s = states[:, WARMUP:].ravel()
    X = H[:, WARMUP:].reshape(-1, U)
    keep = enc[s] >= 0
    s, sess, X = s[keep], sess[keep], X[keep]
    key = np.ravel_multi_index((enc[s], sess, row[s], col[s], world.pose[s, 2]), (K, n_sessions, side, side, 4))
    acc['count'] += np.bincount(key, minlength=acc['count'].size).reshape(acc['count'].shape)
    flat = acc['sum'].reshape(U, -1)
    for u0 in range(0, U, 100):
        for u in range(u0, min(U, u0 + 100)):
            flat[u] += np.bincount(key, weights=X[:, u], minlength=flat.shape[1])
    return acc


def rate_maps(acc, pool_sessions=True):
    """Heading-balanced maps: (U, K, side, side) pooled over sessions, or (U, K, S, side, side) per session; NaN
    where a cell is unvisited."""
    S, C = acc['sum'], acc['count']
    if pool_sessions:
        S, C = S.sum(2), C.sum(1)
    import warnings
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        per_head = S / C[None]
        return np.nanmean(np.where(C[None] > 0, per_head, np.nan), -1)


def common_cells(maps):
    """(side, side) bool: finite in every shape (maps (U, K, side, side))."""
    return np.isfinite(maps).all((0, 1))


def spatial_r(maps, i, j, rng=None, n_chance=N_CHANCE):
    """Per unit Pearson r between shapes i and j over the cells finite in both; chance: random unit pairs."""
    ok = np.isfinite(maps[:, i]).all(0) & np.isfinite(maps[:, j]).all(0)
    a, b = maps[:, i][:, ok], maps[:, j][:, ok]
    r = twins.pearson_rows(a, b)
    rng = rng or np.random.default_rng(0)
    pa, pb = rng.integers(len(a), size=n_chance), rng.integers(len(a), size=n_chance)
    pb = np.where(pa == pb, (pb + 1) % len(a), pb)
    return r, twins.pearson_rows(a[pa], b[pb])


def pv_r(maps, i, j, units=None):
    """Mean over common cells of the Pearson r across units of the two shapes' rates."""
    m = maps if units is None else maps[units]
    ok = common_cells(m)
    a, b = m[:, i][:, ok].T, m[:, j][:, ok].T
    return float(np.nanmean(twins.pearson_rows(a, b)))


def sf_curve(acc, units=None):
    """(curve (K,), per-session SF (K, S)) of twins.similarity_fraction on session vectors over the common cells."""
    sess = rate_maps(acc, pool_sessions=False)                       # (U, K, S, side, side)
    if units is not None:
        sess = sess[units]
    ok = np.isfinite(sess).all((0, 1, 2))
    U, K, S = sess.shape[:3]
    V = sess[..., ok].transpose(1, 2, 0, 3).reshape(K * S, -1)
    shape = np.repeat(np.arange(K), S)
    sf = twins.similarity_fraction(V, shape, lo=0, hi=K - 1).reshape(K, S)
    return sf.mean(1), sf


def stepness(curve, sessions=None) -> dict:
    """Stepness and the location of the largest rise. With the per-session SF (K, S), also the total rise
    SF(square) - SF(circle), its SE over sessions, and `defined`: the rise exceeds 2 SE. Without a rise there is
    no distinction to change abruptly or gradually (the planted 'same' population gave stepness -0.32), so an
    undefined stepness is reported as such and never compared."""
    c = np.asarray(curve, float)
    out = dict(stepness=twins.stepness(c), jump_at=int(np.argmax(np.diff(c))), rise=float(c[-1] - c[0]))
    if sessions is not None:
        a, b = np.asarray(sessions)[0], np.asarray(sessions)[-1]
        se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        out.update(rise_se=se, defined=bool(out['rise'] > 2 * se))
    return out


# ================================================================ fields and the sigmoid test
def _largest_region(mask):
    from scipy.ndimage import label
    lab, n = label(mask)
    if n == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (1 + int(np.argmax(sizes)))


def fields(acc, min_rate=MIN_RATE):
    """(in-field rates (F, K, S), unit index (F,)) of the entered fields."""
    maps = rate_maps(acc)                                            # (U, K, side, side)
    sess = rate_maps(acc, pool_sessions=False)
    ok = common_cells(maps)
    mean = np.where(ok, np.nanmean(maps, 1), np.nan)                 # (U, side, side)
    peak = np.nanmax(mean.reshape(len(mean), -1), 1)
    ref = np.percentile(np.nanmax(maps.reshape(len(maps), -1), 1), 95)
    rates, units = [], []
    for u in range(len(mean)):
        if not peak[u] > 0:
            continue
        reg = _largest_region(np.nan_to_num(mean[u], nan=-np.inf) > FIELD_FRAC * peak[u])
        if not reg.any():
            continue
        r = np.nanmean(np.where(reg, sess[u], np.nan), (-2, -1))     # (K, S)
        if np.nanmax(np.nanmean(r, 1)) >= min_rate * ref:
            rates.append(r)
            units.append(u)
    return (np.array(rates) if rates else np.zeros((0,) + sess.shape[1:3])), np.array(units, int)


def _sig(x, a, b, x0, w):
    return a + b / (1 + np.exp(-(x - x0) / w))


def step_frac(x, y, K=6) -> float:
    """Largest absolute change between neighbouring shapes' mean y over the range of the means."""
    m = np.array([np.mean(np.asarray(y)[np.asarray(x) == k]) for k in range(K)])
    rng = m.max() - m.min()
    return float(np.max(np.abs(np.diff(m))) / rng) if rng > 0 else 0.0


def fit_field(x, y, K=6) -> dict:
    """Constant, line and sigmoid fits of in-field rates y at shape indices x; the two F tests; step_frac."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(y)
    rss0 = float(((y - y.mean()) ** 2).sum())
    A = np.stack([np.ones(n), x], 1)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    rss1 = float(((y - A @ coef) ** 2).sum())
    lo, hi = y.min(), y.max()
    amp = max(hi - lo, 1e-12)
    best = None
    for x0 in (0.5, 1.5, 2.5, 3.5, 4.5):
        for sgn in (1, -1):
            p0 = (lo if sgn > 0 else hi, sgn * amp, x0, 0.5)
            try:
                p, _ = optimize.curve_fit(_sig, x, y, p0=p0, bounds=([-np.inf, -np.inf, 0, W_MIN], [np.inf, np.inf, K - 1, W_MAX]),
                                          maxfev=4000)
            except (RuntimeError, ValueError):
                continue
            rss = float(((y - _sig(x, *p)) ** 2).sum())
            if best is None or rss < best[0]:
                best = (rss, p)
    rss2, p = best if best else (rss1, np.array([np.nan, np.nan, np.nan, np.nan]))
    rss2 = min(rss2, rss1)                                          # the sigmoid family holds the line as w grows
    df2 = n - 4

    def ftest(rss_small, k_small):
        num = (rss_small - rss2) / (4 - k_small)
        den = rss2 / df2 if rss2 > 0 else 1e-300
        return float(stats.f.sf(num / den, 4 - k_small, df2)) if num > 0 else 1.0
    sf = step_frac(x, y, K)
    p_line = ftest(rss1, 2)
    return dict(p_vs_constant=ftest(rss0, 1), p_vs_line=p_line, step_frac=sf,
                abrupt=bool(p_line < ALPHA and sf >= STEP_FRAC), x0=float(p[2]), w=float(p[3]),
                slope=float(1 / (4 * p[3])) if np.isfinite(p[3]) else float('nan'), amplitude=float(p[1]))


def field_tests(rates) -> dict:
    """Per field fits on (shape index, session rate) points; summary counts."""
    F, K, S = rates.shape
    out = []
    for f in range(F):
        y = rates[f].ravel()
        x = np.repeat(np.arange(K), S).astype(float)
        ok = np.isfinite(y)
        out.append(fit_field(x[ok], y[ok], K))
    sig = np.array([o['p_vs_constant'] < ALPHA for o in out])
    abr = np.array([o['abrupt'] for o in out])
    return dict(n_fields=F, n_significant=int(sig.sum()), n_abrupt=int(abr.sum()),
                frac_significant=float(sig.mean()) if F else float('nan'),
                frac_abrupt=float(abr.mean()) if F else float('nan'),
                median_slope_abrupt=float(np.median([o['slope'] for o, a in zip(out, abr) if a])) if abr.any() else float('nan'),
                median_x0_abrupt=float(np.median([o['x0'] for o, a in zip(out, abr) if a])) if abr.any() else float('nan'),
                per_field=out)


# ================================================================ planted data
PROFILES = ('step_mid', 'step_end', 'ramp', 'flat')


def profile(kind, K=6):
    x = np.arange(K, dtype=float)
    return {'step_mid': (x >= K / 2).astype(float), 'step_end': (x >= 1).astype(float),
            'ramp': x / (K - 1), 'flat': np.zeros(K)}[kind]


def planted_sessions(kind, rng, noise, K=6, S=N_SESSIONS, base=1.0, amp=1.0):
    return base + amp * profile(kind, K)[:, None] + noise * rng.standard_normal((K, S))


def planted_population(world, states, rng, kind, U=120, noise=0.05):
    """Hidden states (n, Tl, U) on morph-world states: unit u has a Gaussian field at a random common cell.
    kind 'remap_mid': shapes 0-2 share one field position and shapes 3-5 another (abrupt population change at the
    midpoint); 'morph_linear': the map of shape m is (1 - m / 5) x the circle map + (m / 5) x the square map
    (gradual); 'remap_end': the circle has its own field position, shapes 1-5 share another; 'same': one map."""
    side = int(world.params['side'])
    names = ht.CONDITIONS[world.params['condition']]
    K = len(names)
    common = np.array(sorted(set.intersection(*[set(ht.shape_cells(s, side)) for s in names])))
    ii, jj = np.meshgrid(np.arange(side), np.arange(side), indexing='ij')

    def field():
        c = common[rng.integers(len(common), size=U)]
        w = rng.uniform(1.5, 3.0, size=U)
        return np.exp(-((ii[None] - c[:, 0, None, None]) ** 2 + (jj[None] - c[:, 1, None, None]) ** 2) / (2 * w[:, None, None] ** 2))
    f0, f1 = field(), field()
    if kind == 'remap_mid':
        M = np.stack([f0 if m < K / 2 else f1 for m in range(K)], 1)
    elif kind == 'remap_end':
        M = np.stack([f0 if m == 0 else f1 for m in range(K)], 1)
    elif kind == 'morph_linear':
        M = np.stack([(1 - m / (K - 1)) * f0 + m / (K - 1) * f1 for m in range(K)], 1)
    elif kind == 'same':
        M = np.stack([f0] * K, 1)
    else:
        raise ValueError(kind)
    enc, row, col = ht.enclosure_table(world)
    e, r, c = enc[states], row[states], col[states]
    H = np.where((e >= 0)[..., None], M[:, np.maximum(e, 0), r, c].transpose(1, 2, 0), 0.0)
    return np.maximum(H + noise * rng.standard_normal(H.shape), 0).astype(np.float32)


def stage_calibrate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cal = {}
    for noise in (0.1, 0.2, 0.4):
        for kind in PROFILES:
            res = [fit_field(np.repeat(np.arange(6), N_SESSIONS).astype(float),
                             planted_sessions(kind, rng, noise).ravel()) for _ in range(N_CAL)]
            cal[f'{kind}_noise{noise}'] = dict(
                n=N_CAL, noise_over_amplitude=noise,
                frac_significant=float(np.mean([r['p_vs_constant'] < ALPHA for r in res])),
                frac_beats_line=float(np.mean([r['p_vs_line'] < ALPHA for r in res])),
                frac_abrupt=float(np.mean([r['abrupt'] for r in res])),
                median_x0=float(np.median([r['x0'] for r in res])))
            print(kind, noise, cal[f'{kind}_noise{noise}'], flush=True)
    from project7_retention.policies import RandomWalk
    w = ht.make_colgin(a.condition, door=a.door)
    st, _ = w.sample_paths(RandomWalk(), 240, 400, 0)
    pipe = {}
    for kind in ('remap_mid', 'remap_end', 'morph_linear', 'same'):
        H = planted_population(w, st, rng, kind)
        acc = accumulate(H, st, w)
        curve, sess = sf_curve(acc)
        maps = rate_maps(acc)
        r05, ch = spatial_r(maps, 0, 5, rng)
        pipe[kind] = dict(sf_curve=curve.tolist(), **stepness(curve, sess), pv_r_circle_square=pv_r(maps, 0, 5),
                          median_spatial_r_circle_square=float(np.median(r05)), chance_spatial_r=float(np.median(ch)))
        print(kind, {k: v for k, v in pipe[kind].items() if k != 'sf_curve'}, flush=True)
    views = {}
    for door in (1, 3):
        wv, accv = measure_views(a.condition, door, 480, 800)
        ft = field_tests(fields(accv)[0])
        views[f'door{door}'] = dict(n_fields=ft['n_fields'], n_abrupt=ft['n_abrupt'],
                                    n_beats_line=int(sum(o['p_vs_line'] < ALPHA for o in ft['per_field'])),
                                    n_significant=ft['n_significant'])
        print('views', door, views[f'door{door}'], flush=True)
    json.dump(dict(sessions=N_SESSIONS, alpha=ALPHA, step_frac=STEP_FRAC, field_level=cal, pipeline=pipe, views=views,
                   world=dict(params=w.params, spec_hash=w.spec_hash())), open(out / 'calibration.json', 'w'), indent=1)


# ================================================================ networks
def measure_network(run, step, condition, door, n_paths, T, seed=0):
    from project7_retention.analysis.audit import repchange as rc
    from project7_retention.policies import RandomWalk
    core, _, cfg = rc.load_core(Path(run), step)
    world = ht.make_colgin(condition, door=door)
    st, ac = world.sample_paths(RandomWalk(), n_paths, T, seed)
    acc = None
    for lo in range(0, n_paths, BATCH):
        H = rc.hidden_many([core], world, st[lo:lo + BATCH], ac[lo:lo + BATCH], 0)[0]
        acc = accumulate(H, st[lo:lo + BATCH, :H.shape[1]], world, path_index=np.arange(lo, lo + len(H)), acc=acc)
        del H
    return world, acc, cfg


def measure_views(condition, door, n_paths, T, seed=0):
    """The input control: the views (vision channel mean, 147 units) as the population, on the paths of
    measure_network with the same seed."""
    from project7_retention.policies import RandomWalk
    world = ht.make_colgin(condition, door=door)
    st, _ = world.sample_paths(RandomWalk(), n_paths, T, seed)
    V = world.channels['vision'].mean().astype(np.float32)
    acc = None
    for lo in range(0, n_paths, BATCH):
        s = st[lo:lo + BATCH]
        acc = accumulate(V[s], s, world, path_index=np.arange(lo, lo + len(s)), acc=acc)
    return world, acc


def summarize(world, acc) -> dict:
    maps = rate_maps(acc)
    names = ht.CONDITIONS[world.params['condition']]
    K = len(names)
    curve, sess = sf_curve(acc)
    rates, units = fields(acc)
    ft = field_tests(rates)
    ft.pop('per_field')
    r05, ch = spatial_r(maps, 0, K - 1)
    return dict(shapes=list(names), sf_curve=curve.tolist(), **stepness(curve, sess),
                pv_r_to_square=[pv_r(maps, m, K - 1) for m in range(K)],
                pv_r_to_circle=[pv_r(maps, m, 0) for m in range(K)],
                median_spatial_r_circle_square=float(np.median(r05)), chance_spatial_r=float(np.median(ch)),
                n_common_cells=int(common_cells(maps).sum()), **ft)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('calibrate')
    p.add_argument('--out', required=True)
    p.add_argument('--condition', default='morph_disk')
    p.add_argument('--door', type=int, default=3)
    p = sub.add_parser('measure')
    for k in ('--out', '--tag'):
        p.add_argument(k, required=True)
    p.add_argument('--run', default=None)
    p.add_argument('--views', action='store_true', help='the input control: views as units, no network')
    p.add_argument('--step', default='final')
    p.add_argument('--condition', default='morph_disk')
    p.add_argument('--door', type=int, default=3)
    p.add_argument('--n-paths', type=int, default=480)
    p.add_argument('--T', type=int, default=800)
    a = ap.parse_args(argv)
    if a.stage == 'calibrate':
        stage_calibrate(a)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'{a.tag}.json'
    if f.exists():
        raise SystemExit(f'{f} exists')
    t0 = time.time()
    step = a.step if a.step == 'final' else int(a.step)
    if a.views:
        world, acc = measure_views(a.condition, a.door, a.n_paths, a.T)
    elif a.run:
        world, acc, cfg = measure_network(a.run, step, a.condition, a.door, a.n_paths, a.T)
    else:
        raise SystemExit('measure needs --run or --views')
    json.dump(dict(run=a.run, step=a.step, world=dict(params=world.params, spec_hash=world.spec_hash()),
                   n_paths=a.n_paths, T=a.T, seconds=round(time.time() - t0, 1), **summarize(world, acc)),
              open(f, 'w'), indent=1)


if __name__ == '__main__':
    main()
