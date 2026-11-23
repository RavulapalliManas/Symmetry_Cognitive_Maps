"""Part 4 analyses: movement policies (N2), the foraging world (N4-N7), replay after a change of
state (P3). Every measure here is checked on a known answer before it is used (tests in
tests/project7_retention/test_rodent_forage.py, and `validate_port` against RatInABox itself).

    python -m project7_retention.analysis.forage_part4 port --out DIR        # rodent kernel vs RatInABox
    python -m project7_retention.analysis.forage_part4 movement --out DIR    # movement report, all policies
    python -m project7_retention.analysis.forage_part4 leak --out DIR        # no-leakage tests
    python -m project7_retention.analysis.forage_part4 oracle --out DIR      # N2 oracle delays per policy

Every command refuses to write into an existing file and writes a heartbeat file every minute of
work at most (heartbeat.json: time, stage, progress).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from project7_retention import rodent

POLICIES = ('random_walk', 'rodent', 'rodent_no_home', 'rodent_no_wall')
N2_WORLDS = {
    'arena_c4': ('layouts', dict(family='arena', symmetry='s4')),
    'rooms_translation': ('layouts', dict(family='rooms', mode='translation')),
    'compartments': ('compartments', dict(n=4)),
}
N2_LATENTS = {'arena_c4': 'quarter_turn', 'rooms_translation': 'side', 'compartments': 'compartment'}


def n2_world(name: str):
    from project7_retention.pomdp import layouts
    kind, p = N2_WORLDS[name]
    if kind == 'compartments':
        return layouts.make_compartments(**p)
    p = dict(p)
    return layouts.make(p.pop('family'), **p)


class Heartbeat:
    def __init__(self, out: Path, every: float = 60.0, name: str = ''):
        self.path, self.every, self.last = out / f'heartbeat{name}.json', every, 0.0

    def __call__(self, stage, progress, force=False):
        now = time.time()
        if force or now - self.last >= self.every:
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now)),
                                           stage=stage, progress=progress, pid=os.getpid())))
            tmp.replace(self.path)
            self.last = now


def _write(path: Path, obj):
    if path.exists():
        raise FileExistsError(f'{path} exists; results are never overwritten')
    path.write_text(json.dumps(obj, indent=1, default=float))


# ---------------------------------------------------------------- port check against RatInABox
def ratinabox_trace(seconds: float, size_m: float, seed: int):
    """Positions every 0.05 s of a default RatInABox Agent in a size_m x size_m box."""
    from ratinabox.Agent import Agent
    from ratinabox.Environment import Environment
    np.random.seed(seed)
    env = Environment(params={'scale': size_m, 'aspect': 1.0})
    ag = Agent(env)
    n = int(round(seconds / ag.dt))
    pos = np.empty((n + 1, 2))
    pos[0] = ag.pos
    for i in range(n):
        ag.update()
        pos[i + 1] = ag.pos
    return pos, dict(ag.params) if hasattr(ag, 'params') else {}


def kernel_trace(seconds: float, size_cells: int, seed: int, thigmotaxis: float = 0.5, hold_lag: int = 0):
    """The rodent kernel's continuous position every grid step (0.5 s), always progressing (no
    stops, no home base), in the open arena of `size_cells` (an 18 x 18 arena: 1.8 m)."""
    from project7_retention.pomdp import layouts
    w = layouts.make('arena', symmetry='s1')
    assert rodent.geometry(w).n == size_cells ** 2
    P = rodent.RodentParams(home_base=False, prog_mean_s=1e12, thigmotaxis=thigmotaxis, hold_lag=hold_lag)
    T = int(round(seconds / rodent.STEP_S))
    out = rodent.paths_full(w, 1, T, (seed, 0x9047), P)
    geo = rodent.geometry(w)
    lo = geo.cells.min(0)
    xy = np.stack([out['x'][0] - lo[0], out['y'][0] - lo[1]], 1) * rodent.CELL
    return xy


def path_stats(xy: np.ndarray, dt: float, size_m: float, wall_m: float = 0.1) -> dict:
    """Speed, turning and wall statistics of a positions trace sampled every dt seconds."""
    d = np.diff(xy, axis=0)
    v = np.hypot(d[:, 0], d[:, 1]) / dt
    th = np.arctan2(d[:, 1], d[:, 0])
    ok = v > 1e-4
    dth = np.angle(np.exp(1j * (th[1:] - th[:-1])))[ok[1:] & ok[:-1]]
    dwall = np.minimum(np.minimum(xy[:, 0], size_m - xy[:, 0]), np.minimum(xy[:, 1], size_m - xy[:, 1]))
    vc = v - v.mean()
    lag = max(1, int(round(0.7 / dt)))
    ac = float((vc[:-lag] * vc[lag:]).mean() / vc.var())
    return dict(dt=dt, n=len(v), speed_mean=float(v.mean()), speed_median=float(np.median(v)),
                speed_sd=float(v.std()), turn_sd_deg=float(np.rad2deg(dth.std())),
                speed_autocorr_0p7s=ac, near_wall_0p1m=float((dwall < wall_m).mean()),
                near_wall_area=float(1 - (1 - 2 * wall_m / size_m) ** 2),
                centre_0p45m=float((dwall > 0.45).mean()))


def validate_port(out: Path, seconds: float = 4000.0, seeds=(0, 1, 2)):
    """Compare the kernel with RatInABox at the 0.5 s grid step: both always moving, same box."""
    rows = []
    for s in seeds:
        ra, _ = ratinabox_trace(seconds, 1.8, s)
        rows.append(dict(source='ratinabox', seed=s, **path_stats(ra[::rodent.SUB], rodent.STEP_S, 1.8)))
        rows.append(dict(source='ratinabox_0p05s', seed=s, **path_stats(ra, 0.05, 1.8)))
        for th, hold in ((0.5, 0), (0.0, 0), (0.5, 2)):
            rows.append(dict(source=f'kernel_thig{th}_hold{hold}', seed=s,
                             **path_stats(kernel_trace(seconds, 18, s, th, hold), rodent.STEP_S, 1.8)))
    _write(out / 'port_check.json', dict(rows=rows, seconds=seconds, source=rodent.RATINABOX_SOURCE))
    return rows


# ---------------------------------------------------------------- movement report (N2)
def policy_out(world, policy, n, T, key, home=None):
    if policy == 'random_walk':
        return rodent.random_walk_full(world, n, T, key)
    if policy.startswith(rodent.STAY_PREFIX):
        st, ac = rodent.stay_paths(world, n, T, key, rodent.stay_of(policy))
        geo = rodent.geometry(world)
        xy = geo.cells[geo.cell_of[st]] + 0.5
        return dict(states=st, actions=ac, mode=np.full((n, T), rodent.TOUR, np.int8), x=xy[..., 0], y=xy[..., 1],
                    held=np.zeros((n, T), bool), moving=ac == rodent.FORWARD, home=geo.cell_of[st[:, 0]])
    return rodent.paths_full(world, n, T, key, policy, home=home)


MOVEMENT_POLICIES = POLICIES + ('rodent_home_corner', 'rodent_thig08', 'rodent_thig08_no_home')
N2C_POLICIES = ('rodent_thig08', 'rodent_thig08_no_home')


def speed_matched(movement_json: Path) -> dict:
    """world -> 'random_walk_stay<p>' with p = 1 - (moves per step of rodent) / (of random_walk), from a
    movement report (a stop leaves the state unchanged, so the walk's moves per step scale by 1 - p)."""
    rows = json.load(open(movement_json))['rows']
    mps = {(r['world'], r['policy']): r['moves_per_step'] for r in rows}
    return {w: f"{rodent.STAY_PREFIX}{1.0 - mps[(w, 'rodent')] / mps[(w, 'random_walk')]:.3f}" for w in N2_WORLDS}


def movement_report(out: Path, n: int = 1000, T: int = 200, hb=None, policies=None, extra=None):
    """rodent.movement_stats per N2 world and policy; also keeps 6 sample paths per cell of the
    figure. n paths of T steps, key (world index, policy index). Peak memory: n x (T + 1) x 8 bytes
    x 6 arrays (n = 1,000, T = 200: 10 MB)."""
    rows, samples = [], {}
    for wi, wname in enumerate(N2_WORLDS):
        w = n2_world(wname)
        pols = list(policies or MOVEMENT_POLICIES) + list((extra or {}).get(wname, []))
        for pi, pol in enumerate(pols):
            o = policy_out(w, pol, n, T, (0x2D2, wi, pi))
            st = rodent.movement_stats(w, o)
            rows.append(dict(world=wname, policy=pol, **st))
            samples[f'{wname}|{pol}'] = dict(x=o['x'][:6].tolist(), y=o['y'][:6].tolist(),
                                            mode=o['mode'][:6].tolist(), cells=o['states'][:6].tolist())
            if hb:
                hb('movement', f'{wname} {pol}')
    _write(out / 'movement.json', dict(rows=rows, n=n, T=T, describe=rodent.describe()))
    _write(out / 'movement_samples.json', samples)
    return rows


def leak_report(out: Path, n_pairs: int = 200, n_paths: int = 300, T: int = 200, hb=None):
    """No-leakage tests (master spec 4.5). (1) twin_test per N2 world, symmetry latent and rodent
    variant, and the positive control (a fixed home cell: the return reads the absolute position).
    (2) oracle_leak, I(a; latent | exact posterior), per world, latent and policy, with the paper's
    random walk as the negative control and the fixed home as the positive control; under the
    world's head-direction signal and under hd = 'const' (more uncertainty about the latent)."""
    from project7_retention.pomdp import layouts
    twins, mi = [], []
    for wi, wname in enumerate(N2_WORLDS):
        w = n2_world(wname)
        lat = N2_LATENTS[wname]
        geo = rodent.geometry(w)
        corner = tuple(int(v) for v in geo.cells[0])           # a fixed cell: the positive control
        if hb:
            hb('leak', f'twins {wname}')
        kind, p = N2_WORLDS[wname]
        variants = [('world_hd', w)]
        if kind == 'layouts':
            q = dict(p)
            variants.append(('hd_const', layouts.make(q.pop('family'), **{**q, 'hd': 'const'})))
        else:
            variants.append(('hd_const', layouts.make_compartments(**{**p, 'hd': 'const'})))
        for vname, wv in variants:
            for pol in ('rodent', 'rodent_no_home', 'rodent_no_wall', 'rodent_home_corner'):
                twins.append(dict(world=wname, hd=vname, policy=pol, **rodent.twin_test(wv, lat, n_pairs, T, 0, pol)))
            twins.append(dict(world=wname, hd=vname, policy='rodent_fixed_home(control)',
                              **rodent.twin_test(wv, lat, n_pairs, T, 0, 'rodent', home=corner)))
            for pi, pol in enumerate(POLICIES + ('rodent_home_corner', 'rodent_fixed_home(control)')):
                if pol == 'rodent_fixed_home(control)':
                    o = rodent.paths_full(wv, n_paths, T, (0x1EA, wi, pi), 'rodent', home=corner)
                else:
                    o = policy_out(wv, pol, n_paths, T, (0x1EA, wi, pi))
                r = rodent.oracle_leak(wv, lat, o['states'], o['actions'], seed=wi)
                mi.append(dict(world=wname, hd=vname, policy=pol, latent=lat, **r))
                if hb:
                    hb('leak', f'mi {wname} {vname} {pol}')
    _write(out / 'leak.json', dict(twin=twins, mi=mi, n_pairs=n_pairs, n_paths=n_paths, T=T))
    return twins, mi


def oracle_delays(out: Path, n: int = 500, T: int = 200, hb=None, extra=None):
    """N2: per world and policy, the bound and the delay of the world's latent, from the exact
    filter with the full action identity observed (exact for every policy that reads only the
    history, as in rodent.oracle_leak). Payoff onsets on value[1]: the 1-step value uses the action
    taken, so it does not depend on the policy model; a k > 1 value would propagate a uniform
    policy and is not reported. Delays under both lags (oracle.delay_table)."""
    from dataclasses import replace as dc_replace
    from project7_retention.pomdp import oracle, senses
    rows = []
    for wi, wname in enumerate(N2_WORLDS):
        w0 = n2_world(wname)
        w = dc_replace(w0, action_channels={'self_motion': senses.self_motion(w0.A, 0.0)})
        lat = N2_LATENTS[wname]
        geo = rodent.geometry(w0)
        for pi, pol in enumerate(list(POLICIES) + list((extra or {}).get(wname, []))):
            o = policy_out(w0, pol, n, T, (0x0DE, wi, pi))
            obs = w.observe(o['states'], o['actions'].astype(np.int64), seed=wi)
            res = oracle.run(w, np.full(w.A, 1.0 / w.A), o['states'], obs, latents=[lat], ks=(1,), chunk=250)
            first = oracle.first_payoff_after(res, lat, res[lat]['kl'] > oracle.KL_EPS[0])
            cells_moved = delays_in_cells(res[lat], geo.cell_of[o['states']])
            rows.append(dict(world=wname, policy=pol, latent=lat, n_paths=n, T=T,
                             moves_per_step=float((np.diff(geo.cell_of[o['states']], axis=1) != 0).mean()),
                             bound_mean=float(res[lat]['bound'].mean()),
                             delay=oracle.delay_table(res, lat, payoff_k=1), delay_cells=cells_moved,
                             first_payoff_wait_median=float(np.median(first['waits'])) if first['waits'].size else None,
                             first_payoff_n=int(first['waits'].size)))
            del res, obs
            if hb:
                hb('oracle', f'{wname} {pol}')
    _write(out / 'oracle_delays.json', dict(rows=rows))
    return rows


def delays_in_cells(r: dict, cells: np.ndarray) -> dict:
    """The delays of oracle.delays (payoff onsets on the 1-step value) counted in cells moved instead
    of steps: for an onset at step u with lag L, the number of cell changes between steps u - L and u.
    Per lag ('discriminating' and the primary 'moved'): median, mean, p90, n."""
    from project7_retention.pomdp import oracle
    onset = oracle._onsets(r, 1, 1e-12)
    moves = np.concatenate([np.zeros((len(cells), 1), int), np.cumsum(np.diff(cells, axis=1) != 0, axis=1)], 1)
    i, u = np.nonzero(onset)
    out = {}
    for key, which in (('discriminating', 'discriminating'), ('moved', 'moved')):
        lag = oracle._lag(r, which, None)[i, u]
        ok = lag >= 0
        x = (moves[i[ok], u[ok]] - moves[i[ok], u[ok] - lag[ok]]).astype(float)
        out[key] = dict(median=float(np.median(x)) if x.size else float('nan'), mean=float(x.mean()) if x.size else float('nan'),
                        p90=float(np.percentile(x, 90)) if x.size else float('nan'), n=int(x.size))
    return out


def movement_figure(out_png: Path, movement_json: Path, samples_json: Path):
    """reports/figures/worlds/rodent_policies.png: two sample paths per world and policy, and the
    speed, turning, near-wall and coverage descriptors."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = json.load(open(movement_json))['rows']
    samples = json.load(open(samples_json))
    worlds, pols = list(N2_WORLDS), list(MOVEMENT_POLICIES)
    fig, ax = plt.subplots(len(worlds) + 1, len(pols), figsize=(3.2 * len(pols), 3.2 * (len(worlds) + 1)))
    for i, wname in enumerate(worlds):
        geo = rodent.geometry(n2_world(wname))
        for j, pol in enumerate(pols):
            a = ax[i, j]
            a.imshow(~geo.passable, cmap='Greys', origin='upper', extent=(-0.5, geo.passable.shape[1] - 0.5,
                                                                     geo.passable.shape[0] - 0.5, -0.5))
            smp = samples[f'{wname}|{pol}']
            for k, col in zip(range(2), ('C0', 'C3')):
                a.plot(np.array(smp['x'][k]) - 0.5, np.array(smp['y'][k]) - 0.5, lw=0.8, color=col)
                a.plot(smp['x'][k][0] - 0.5, smp['y'][k][0] - 0.5, 'o', ms=4, color=col)
            r = next(r for r in rows if r['world'] == wname and r['policy'] == pol)
            lab = '\n(non-default thigmotaxis chosen to produce\nwall running; RatInABox default 0.5 gives none)' \
                if pol in N2C_POLICIES else ''
            a.set_title(f'{wname}\n{pol}: {r["moves_per_step"]:.2f} moves/step{lab}', fontsize=7)
            a.set_xticks([]); a.set_yticks([])
    for j, (key, lab) in enumerate((('speed_moving_mean_ms', 'speed while moving (m/s)'),
                                    ('near_wall_outside_home', 'time near walls outside home dwell\n(dashes: random placement)'),
                                    ('stops_per_min', 'stops per min'), ('coverage', 'coverage'))):
        a = ax[-1, j]
        for i, wname in enumerate(worlds):
            vals = [next(r for r in rows if r['world'] == wname and r['policy'] == p)[key] for p in pols]
            if key == 'coverage':
                for p, v in zip(pols, vals):
                    if wname == 'arena_c4':
                        a.plot(np.arange(len(v)), v, label=p)
                a.set_xlabel('step (arena_c4)')
            else:
                a.bar(np.arange(len(pols)) + 0.25 * i, vals, width=0.25, label=wname)
                if key == 'near_wall_outside_home':
                    rnd = next(r for r in rows if r['world'] == wname)['near_wall_fraction_cells']
                    a.axhline(rnd, ls='--', lw=0.8, color=f'C{i}')
                a.set_xticks(np.arange(len(pols)) + 0.25)
                a.set_xticklabels([p.replace('rodent_', 'r_') for p in pols], fontsize=7, rotation=20)
        a.set_title(lab, fontsize=9)
        a.legend(fontsize=6)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.text(0.01, 0.005, 'rodent_thig08, rodent_thig08_no_home: ' + rodent.THIG08_LABEL
             + '. rodent against rodent_no_wall at 0.5: no preference against wall avoidance.', fontsize=8)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- measures on hidden states (N4-N7)
# Every measure takes arrays: H (n, T, units) hidden states, per-step labels, and the path index as
# the group for path-held-out cross-validation. Known-answer tests: test_rodent_forage.py.
def probe_true_prob(H, y, groups, folds=5, C=1.0, seed=0):
    """Path-held-out multinomial logistic probe of y from H: (n,) probability of the true class on
    held-out paths (the retention of a distinction), with chance = 1 / number of classes."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X = H.reshape(-1, H.shape[-1]) if H.ndim == 3 else H
    y, g = np.ravel(y), np.ravel(groups)
    out = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, g):
        clf = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
        P = clf.predict_proba(X[te])
        col = {c: k for k, c in enumerate(clf.classes_)}
        out[te] = [P[i, col[c]] if c in col else 0.0 for i, c in enumerate(y[te])]
    return out


def decode_r2(H, y, groups, folds=5, alpha=1.0):
    """Path-held-out ridge regression of a continuous variable (thirst): cross-validated R^2."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    X = H.reshape(-1, H.shape[-1]) if H.ndim == 3 else H
    y, g = np.ravel(y).astype(float), np.ravel(groups)
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, g):
        pred[te] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[te])
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def rate_maps(H, cell, n_cells):
    """(units, n_cells) mean activity per cell and (n_cells,) occupancy counts."""
    X = H.reshape(-1, H.shape[-1])
    c = np.ravel(cell)
    occ = np.bincount(c, minlength=n_cells).astype(float)
    sums = np.zeros((n_cells, X.shape[1]))
    np.add.at(sums, c, X)
    with np.errstate(invalid='ignore', divide='ignore'):
        maps = (sums / occ[:, None]).T
    return maps, occ


def field_density(maps, occ, min_occ=20, z=2.0):
    """Field centres and occupancy-matched density (master spec 3.4). A unit has a field when its
    peak cell (among cells with at least min_occ visits) exceeds its mean over those cells by z
    standard deviations; its centre is that cell. rho(x): fields centred at x; the density expected
    from occupancy alone puts the fields in proportion to occupancy: n_fields occ(x) / sum occ;
    rho_tilde = rho / expected (nan where occupancy is below min_occ)."""
    ok = occ >= min_occ
    M = maps[:, ok]
    mu, sd = M.mean(1), M.std(1)
    peak = M.argmax(1)
    has = M[np.arange(len(M)), peak] > mu + z * np.maximum(sd, 1e-12)
    cells = np.flatnonzero(ok)
    rho = np.bincount(cells[peak[has]], minlength=len(occ)).astype(float)
    expected = has.sum() * np.where(ok, occ, 0) / occ[ok].sum()
    with np.errstate(invalid='ignore', divide='ignore'):
        rt = np.where(ok, rho / expected, np.nan)
    return dict(n_units=len(M), n_fields=int(has.sum()), rho=rho, expected=expected, rho_tilde=rt)


def region_density(fd, region_cells):
    """Occupancy-matched density of a region: fields centred in it / fields expected there."""
    r = np.asarray(region_cells)
    e = fd['expected'][r].sum()
    return float(fd['rho'][r].sum() / e) if e > 0 else float('nan')


def remap_index(H, cell, cond, n_cells, min_occ=10, seed=0):
    """Per cell: 1 - r between the mean population vectors under cond 1 and cond 0, minus the same
    for two random halves of the cond-0 visits (the noise floor). nan where a condition has fewer
    than min_occ visits. Returns (n_cells,) remapping and the two raw terms."""
    X = H.reshape(-1, H.shape[-1])
    c, k = np.ravel(cell), np.ravel(cond).astype(bool)
    rng = np.random.default_rng(seed)
    half = rng.random(len(c)) < 0.5
    out = np.full(n_cells, np.nan)
    between, within = out.copy(), out.copy()
    for x in range(n_cells):
        a, b = (c == x) & k, (c == x) & ~k
        if a.sum() < min_occ or b.sum() < 2 * min_occ:
            continue
        va, vb = X[a].mean(0), X[b].mean(0)
        v1, v2 = X[b & half].mean(0), X[b & ~half].mean(0)
        between[x] = 1 - np.corrcoef(va, vb)[0, 1]
        within[x] = 1 - np.corrcoef(v1, v2)[0, 1]
        out[x] = between[x] - within[x]
    return dict(remap=out, between=between, within=within)


def half_life(lag, value, chance, max_lag=None):
    """Fit value - chance = A exp(-lag / tau) by least squares on log of the binned mean excess
    (bins: each integer lag with at least 20 samples and positive excess). Returns tau, A, n_bins."""
    lag, value = np.ravel(lag), np.ravel(value)
    keep = lag >= 0 if max_lag is None else (lag >= 0) & (lag <= max_lag)
    xs, ys = [], []
    for L in np.unique(lag[keep]):
        m = keep & (lag == L)
        e = value[m].mean() - chance
        if m.sum() >= 20 and e > 0:
            xs.append(L); ys.append(np.log(e))
    if len(xs) < 3:
        return dict(tau=float('nan'), A=float('nan'), n_bins=len(xs))
    b, a = np.polyfit(xs, ys, 1)
    return dict(tau=float(-1 / b) if b < 0 else float('inf'), A=float(np.exp(a)), n_bins=len(xs))


# ---------------------------------------------------------------- the foraging world (N0) picture
def forage_figure(out_png: Path, params=None, T: int = 3000, seed: int = 0):
    """reports/figures/worlds/forage.png: the layout with its declared features, one episode's
    trajectory coloured by the forager's mode, view frames with the dynamic content, the touch,
    odour and interoceptive channels over time, and the hidden water and predator variables."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from project7_retention import forage
    fw = forage.ForageWorld(params or dict(predator=True, water_mode='shift', water_mean=800.0))
    rec = forage.simulate(fw, T, [seed, 0xF16])
    geo = fw.geo
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 6)
    ax = fig.add_subplot(gs[0:2, 0:2])
    img = np.ones((*geo.passable.shape, 3)) * 0.15
    img[geo.passable] = 0.85
    for rc, colr in fw.tiles.items():
        img[rc[0], rc[1]] = np.clip(np.array(colr) * 1.8, 0, 1)
    for c in fw.pred_cells:
        img[geo.cells[c, 1], geo.cells[c, 0]] = (1.0, 0.75, 0.75)
    ax.imshow(img, origin='upper')
    seg = slice(0, 800)
    xs, ys = [], []
    for s_ in rec['s'][seg].astype(int):
        xs.append(fw.pose[s_, 0]); ys.append(fw.pose[s_, 1])
    cols = plt.cm.tab10(rec['mode'][seg] % 10)
    ax.scatter(xs, ys, c=cols, s=6)
    ax.plot(xs, ys, color='k', lw=0.3, alpha=0.5)
    for k, nm in enumerate(forage.MODES):
        ax.scatter([], [], color=plt.cm.tab10(k), label=nm, s=10)
    ax.legend(fontsize=7, loc='lower right')
    ax.set_title('layout (yellow home, green patches, blue spouts, red landmarks, pink predator cells)\n'
                 'steps 0-800 coloured by forager mode', fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    v = forage.views(fw, rec)
    picks = [int(np.flatnonzero(rec['mode'] == m)[len(np.flatnonzero(rec['mode'] == m)) // 2])
             if (rec['mode'] == m).any() else 0 for m in (forage.EXPLORE, forage.GOTO, forage.CONSUME, forage.REST)]
    pvis = np.array([bool(p_ >= 0 and fw.visible(int(s_))[2][p_])
                     for s_, p_ in zip(rec['s'].astype(int), rec['pred'].astype(int))])
    pv = np.flatnonzero(pvis)
    if len(pv):
        picks[-1] = int(pv[0])
    for j, t in enumerate(picks):
        a = fig.add_subplot(gs[0, 2 + j])
        a.imshow(v[t].reshape(7, 7, 3), interpolation='nearest')
        tch = fw.touch_table[int(rec['s'][t])]
        a.set_title(f't={t} {forage.MODES[rec["mode"][t]]}\ntouch a/l/r {tch.astype(int).tolist()}', fontsize=7)
        a.set_xticks([]); a.set_yticks([])
    tt = np.arange(T + 1)
    a = fig.add_subplot(gs[1, 2:6])
    for k, nm in enumerate(('hunger', 'thirst', 'fatigue')):
        a.plot(tt, rec['needs'][:, k], label=nm, lw=0.8)
    a.plot(tt, forage.odour(fw, rec)[:, 0], label='food odour', lw=0.6, color='k', alpha=0.6)
    a.set_title('interoception (noise-free) and food odour', fontsize=8)
    a.legend(fontsize=7, ncol=4)
    a = fig.add_subplot(gs[2, 0:3])
    for k in range(fw.n_patch):
        a.plot(tt, rec['levels'][:, k] + 0.05 * k, lw=0.8, label=f'patch {k} level')
    a.plot(tt, rec['water'] * 3.5, lw=1.0, color='b', label='water in alcove 1 (x3.5)')
    a.plot(tt, (rec['pred'] >= 0) * 3.8, lw=1.0, color='r', label='predator present (x3.8)')
    a.legend(fontsize=7, ncol=3)
    a.set_title('hidden variables', fontsize=8)
    a = fig.add_subplot(gs[2, 3:6])
    wc = forage.water_ceiling(fw, rec[None])[0]
    a.plot(tt, np.where(rec['water'] == 1, wc, 1 - wc), lw=0.8)
    a.set_title('empirical ceiling (pose given): posterior on the true water alcove', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    m = rec['mode'][:-1]
    return dict(mode_fraction={nm: float((m == i).mean()) for i, nm in enumerate(forage.MODES)},
                needs_mean=rec['needs'].mean(0).tolist(), needs_max=rec['needs'].max(0).tolist(),
                home_fraction=float(np.isin(geo.cell_of[rec['s'].astype(int)], fw.home_cells).mean()),
                alcove_fraction=float((fw.alcove_of[geo.cell_of[rec['s'].astype(int)]] >= 0).mean()),
                moves_per_step=float((np.diff(geo.cell_of[rec['s'].astype(int)]) != 0).mean()))


# ---------------------------------------------------------------- prediction files (light rule)
TRAIN = dict(hidden=500, k=5, n_steps=80_000, log_ckpts=20, init='seed', source='online')
SEEDS = [0, 1, 2, 3, 4]


def _layout_document(tag, wname):
    w = n2_world(wname)
    return dict(params=dict(w.params), spec_hash=w.spec_hash(), tag=tag)


def n2_entries() -> dict:
    out = {}
    for wname in N2_WORLDS:
        for pol in POLICIES:
            tag = f'N2_{wname}_{pol}'
            out[tag] = dict(document=_layout_document(tag, wname), training=dict(TRAIN, seeds=SEEDS, policy=pol))
    return out


FORAGE_STORES = {      # store name -> ForageParams overrides (2,000 episodes x 5,000 steps each)
    'base': dict(),
    'not_driven': dict(thirst_driven=False),
    'predator': dict(predator=True),
}
N7_TAU = (200.0, 600.0, 1800.0)
N7_SHIFT_PER_TAU = 2.5          # water_mean = 2.5 x tau_thirst: about the same chance of a shift per drinking cycle
for _tau in N7_TAU:
    FORAGE_STORES[f'shift_tau{int(_tau)}'] = dict(water_mode='shift', tau_thirst=_tau,
                                                 water_mean=N7_SHIFT_PER_TAU * _tau)


def forage_entries(experiment: str) -> dict:
    from project7_retention import forage
    arms = {
        'N4': [('full', 'base', ('vision', 'touch'), False), ('yoked_invisible', 'base', ('vision', 'touch'), True)],
        'N5': [(f'{store}_{inp}', store, ('vision', 'touch', 'odour', 'intero') if inp == 'state' else
                ('vision', 'touch', 'odour'), False) for store in ('base', 'not_driven') for inp in ('state', 'no_state')],
        'N6': [('predator', 'predator', forage.DEFAULT_CHANNELS, False), ('no_predator', 'base', forage.DEFAULT_CHANNELS, False)],
        'N7': [(f'tau{int(t)}', f'shift_tau{int(t)}', forage.DEFAULT_CHANNELS, False) for t in N7_TAU],
    }[experiment]
    out = {}
    for name, store, ch, inv in arms:
        tag = f'{experiment}_{name}'
        doc = forage.entry_document(tag, FORAGE_STORES[store], store, ch, inv)
        out[tag] = dict(document=doc, training=dict(TRAIN, seeds=SEEDS, source='forage_store'))
    return out


def write_prediction(path: Path, body: dict):
    if path.exists():
        raise FileExistsError(f'{path}: prediction files are never edited')
    body = dict(body, written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    path.write_text(json.dumps(body, indent=1, default=float))
    os.chmod(path, 0o444)


def forage_delays(out: Path, taus=(150.0, 200.0, 300.0, 600.0, 1200.0, 1800.0), n=20, T=6000, hb=None,
                  shift_per_tau=None, name='forage_delays.json'):
    """N7 design check: per thirst time constant, the delay between water evidence (a spout seen)
    and the next payoff (a spout seen again), the ceiling's mean posterior on the true alcove, and
    the forager's time in the alcoves; 'shift' water, mean 1,500 steps between shifts. n episodes of
    T steps, the first 500 dropped."""
    from project7_retention import forage
    rows = []
    for tau in taus:
        fw = forage.ForageWorld(dict(water_mode='shift', tau_thirst=tau,
                                     **({} if shift_per_tau is None else dict(water_mean=shift_per_tau * tau))))
        recs = np.stack([forage.simulate(fw, T, [0xD7, int(tau), j])[500:] for j in range(n)])
        ep = forage.evidence_payoff(fw, recs)
        vd = forage.visit_delays(fw, recs)['delays']
        post = forage.water_ceiling(fw, recs)
        true = np.where(recs['water'] == 1, post, 1 - post)
        cell = fw.geo.cell_of[recs['s'].astype(int)]
        drink = (recs['mode'] == forage.CONSUME) & (recs['target'] == forage.WATER)
        rows.append(dict(tau_thirst=tau, n_episodes=n, steps=int(recs.shape[1]),
                         delay_median=float(np.median(ep['delays'])), delay_mean=float(ep['delays'].mean()),
                         delay_p90=float(np.percentile(ep['delays'], 90)), n_onsets=ep['n_onsets'],
                         ceiling_mean=float(true.mean()), alcove_fraction=float((fw.alcove_of[cell] >= 0).mean()),
                         drink_fraction=float(drink.mean()), thirst_mean=float(recs['needs'][..., 1].mean()),
                         visit_delay_median=float(np.median(vd)), visit_delay_mean=float(vd.mean()),
                         visit_delay_p90=float(np.percentile(vd, 90)), n_visit_delays=int(vd.size),
                         water_mean=float(fw.P.water_mean)))
        if hb:
            hb('forage_delays', f'tau {tau}')
    _write(out / name, dict(rows=rows))
    return rows


def make_store(out: Path, name: str, part: int, n_episodes: int = 1000, steps: int = 5000, hb=None):
    """Part `part` of store `name` (FORAGE_STORES): episodes part x n_episodes .. + n_episodes - 1."""
    from project7_retention import forage
    fw = forage.ForageWorld(FORAGE_STORES[name])
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    meta = d / f'meta_{part:02d}.json'
    if meta.exists():
        raise FileExistsError(meta)
    t0 = time.time()
    f = forage.generate_store(fw, d, n_episodes, steps, store_seed=0, first=part * n_episodes,
                              heartbeat=(lambda st, pr: hb(f'store {name} {part}', pr)) if hb else None)
    _write(meta, dict(name=name, part=part, params=fw.params, spec_hash=fw.spec_hash(), episodes=n_episodes,
                      steps=steps, first=part * n_episodes, store_seed=0, file=f.name, seconds=time.time() - t0,
                      bytes=f.stat().st_size))


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['port', 'movement', 'leak', 'oracle', 'forage_figure', 'forage_delays',
                                        'store'])
    ap.add_argument('--name')
    ap.add_argument('--movement', help='movement.json of a movement run: sets the speed-matched walk per world')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=4000.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    job = a.command + (f'_{a.name}_{a.part}' if a.command == 'store' else '')
    hb = Heartbeat(out, name='' if a.command != 'store' else f'_{job}')
    hb(a.command, 'start', force=True)
    if a.command == 'port':
        rows = validate_port(out, a.seconds)
        for r in rows:
            print(r)
    elif a.command == 'movement':
        sm = speed_matched(Path(a.movement)) if a.movement else {}
        movement_report(out, hb=hb, extra={w: [p] for w, p in sm.items()})
        movement_figure(out / 'rodent_policies.png', out / 'movement.json', out / 'movement_samples.json')
    elif a.command == 'leak':
        leak_report(out, hb=hb)
    elif a.command == 'oracle':
        sm = speed_matched(Path(a.movement)) if a.movement else {}
        oracle_delays(out, hb=hb, extra={w: [p, *N2C_POLICIES] for w, p in sm.items()} if sm
                      else {w: list(N2C_POLICIES) for w in N2_WORLDS})
    elif a.command == 'forage_delays':
        forage_delays(out, taus=N7_TAU, hb=hb, shift_per_tau=N7_SHIFT_PER_TAU, name='forage_delays_n7.json')
    elif a.command == 'store':
        make_store(out, a.name, a.part, hb=hb)
    elif a.command == 'forage_figure':
        _write(out / 'forage_episode.json', forage_figure(out / 'forage.png'))
    hb(a.command, 'done', force=True)
    (out / f'DONE_{job}').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


if __name__ == '__main__':
    main()
