#!/usr/bin/env python3
"""Region-wise measures on a W-track session: splitter fraction on the shared stem, repetition between the mirror
outer arms, and trial-type decoding on the stem. The same functions run on synthetic sessions with a planted answer
(`synth_session`), on the DANDI 000447 sessions (dandi447.py output) and, later, on network units whose rates are
given per state of the twin world (pomdp/wtrack.py).

Track and trials (Tang, Shin, Jadhav 2023, Cell Rep 42:112246, STAR Methods). Wells 1 centre, 2 left, 3 right.
Outbound trials run from the centre well to an outer well (OUT_L, OUT_R); inbound trials from an outer well to the
centre (IN_L, IN_R). Trials from an outer well to the other outer well enter no measure.

Linearization (`geometry`, `linearize`; our implementation of the paper's projection "onto pre-defined idealized
paths"). The well positions are the median positions at trial ends (and starts) per well. The arms run along the
axis `a` perpendicular to the left-right well line; each arm ends at the depth below its well where 98% of the
samples near that arm lie; all three arms take the median of the three depths (one arm length), and each arm
lies on the median lateral position of its samples. The skeleton has five segments: stem (centre well to its junction), connector left and
right (centre junction to the outer junctions), arm left and right (outer junction to the outer well). Each sample
goes to the nearest segment; samples farther than OFF_TRACK cm from every segment are dropped.

Rate maps: BIN = 2 cm bins (the paper's), samples with speed > 5 cm/s (the paper's), occupancy > 20 ms per bin
(the paper's), spike counts and occupancy smoothed separately with a Gaussian of SIGMA_BINS bins (our choice; the
paper's 1D kernel width is not legible in the PMC text). Stem bins within EDGE cm of the well or of the junction are
excluded (our choice: turning and reward behaviour).

Measures (per region and run epoch):
  splitter   Tang et al. 2023 selectivity index SI = (FR_L - FR_R) / (FR_L + FR_R), here on the stem bins only
             (the shared segment of Wood et al. 2000 and Frank et al. 2000; the paper computes SI over the whole
             trajectory), for outbound (OUT_L vs OUT_R) and inbound (IN_L vs IN_R) separately. Eligible units: peak
             rate >= 3 Hz on the stem in either trajectory (the paper's field rule) and >= MIN_TRIALS trials of each
             type. A unit splits when |SI| exceeds the trial-label shuffle at p < 0.05 (N_SHUFFLE permutations of the
             L/R labels among that direction's trials; our choice). Null rate: 5% of eligible units.
  repetition twins.repetition_index (unchanged, rule v2, threshold 0.1) of maps (U, 2, B): compartment 0 the left
             arm, 1 the right arm, bins aligned by distance from the arm's junction, B = outbound bins then inbound
             bins. Units: >= MIN_SPIKES spikes in the epoch (the paper's 100-spike rule). The index's own unit
             derangement gives `shuffled`.
  decoding   L vs R trial type from per-trial rates in DEC_BINS equal stem bins (units x bins features),
             standardized, L2 logistic regression (C = 1), leave-one-out; balanced accuracy, and its permutation
             p-value against N_PERM label permutations. Region comparison at equal unit count: the mean over
             N_DRAWS draws of `n_units` units. Behaviour baseline: the same decoder on per-trial lateral offset and
             speed in the same bins; if behaviour decodes the trial type, neural decoding may follow behaviour.

A table from another source (the twin world: analysis/regions/twin.py) may set `bin_cm`, `sigma_bins` and `peak_hz`
in place of BIN, SIGMA_BINS and PEAK_HZ; `junction_edge_cm` replaces EDGE at the junction end of the stem (the
control that keeps only the well half of the stem sets it to half the stem length).

Peak memory: per epoch, counts (U, n_trials, n_seg, n_bin) float64: 150 x 60 x 5 x 60 x 8 = 22 MB; the shuffle
holds 2 copies. Position arrays: 80,000 samples x 10 float64 = 6 MB. Under 0.2 GB per session.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from project7_retention.analysis.twins import repetition_index

BIN, SIGMA_BINS, MIN_SPEED, MIN_OCC = 2.0, 2.0, 5.0, 0.020
EDGE, OFF_TRACK, NEAR_ARM = 10.0, 15.0, 12.0
PEAK_HZ, MIN_TRIALS, MIN_SPIKES = 3.0, 5, 100
N_SHUFFLE, DEC_BINS, N_PERM, N_DRAWS = 500, 4, 200, 20
SEGS = ('stem', 'conn_L', 'conn_R', 'arm_L', 'arm_R')
TYPES = {(1, 2): 'OUT_L', (1, 3): 'OUT_R', (2, 1): 'IN_L', (3, 1): 'IN_R'}


# ---------------------------------------------------------------- geometry
def _nearest_xy(t, pos_t, pos_xy):
    i = np.clip(np.searchsorted(pos_t, t), 1, len(pos_t) - 1)
    i -= (t - pos_t[i - 1]) < (pos_t[i] - t)
    return pos_xy[i]


def geometry(pos_t, pos_xy, trials, mask=None) -> dict:
    """Skeleton points of one W-track from the positions at trial starts and ends (trials: dict of arrays)."""
    m = np.ones(len(pos_t), bool) if mask is None else mask
    xy = pos_xy[m]
    wells = {}
    for w in (1, 2, 3):
        pts = [_nearest_xy(trials['stop'][trials['end'] == w], pos_t, pos_xy),
               _nearest_xy(trials['start'][trials['begin'] == w], pos_t, pos_xy)]
        wells[w] = np.median(np.vstack(pts), 0)
    C = wells[1]
    u = (wells[3] - wells[2]) / np.linalg.norm(wells[3] - wells[2])
    a = np.array([-u[1], u[0]])
    y = (xy - C) @ a
    if np.percentile(y, 98) < -np.percentile(y, 2):       # the arms run away from the wells
        a, y = -a, -y
    x = (xy - C) @ u
    pts, depth, xs = {}, {}, {}
    for w in (1, 2, 3):
        xw, yw = (wells[w] - C) @ u, (wells[w] - C) @ a
        near = np.abs(x - xw) < NEAR_ARM
        depth[w] = float(np.percentile(y[near] - yw, 98))
        mid = near & (y > yw + 0.2 * depth[w]) & (y < yw + 0.8 * depth[w])
        xs[w] = float(np.median(x[mid])) if mid.sum() > 10 else xw     # the arm's own line, not the well's offset
    d = float(np.median(list(depth.values())))                          # the three arms have one length
    for w in (1, 2, 3):
        yw = (wells[w] - C) @ a
        pts[w] = (C + xs[w] * u + yw * a, C + xs[w] * u + (yw + d) * a)
    return dict(C=pts[1][0], L=pts[2][0], R=pts[3][0], JC=pts[1][1], JL=pts[2][1], JR=pts[3][1], a=a, u=u,
                depth=depth, wells_raw={w: wells[w] for w in (1, 2, 3)})


def _segments(g):
    return [(g['C'], g['JC']), (g['JC'], g['JL']), (g['JC'], g['JR']), (g['JL'], g['L']), (g['JR'], g['R'])]


def linearize(pos_xy, g) -> tuple:
    """(segment index (-1 off track), distance from the segment start in cm, signed lateral offset in cm)."""
    best = np.full(len(pos_xy), np.inf)
    seg = np.full(len(pos_xy), -1)
    dist = np.zeros(len(pos_xy))
    off = np.zeros(len(pos_xy))
    for k, (p, q) in enumerate(_segments(g)):
        v = q - p
        ln = np.linalg.norm(v)
        s = np.clip((pos_xy - p) @ v / ln, 0, ln)
        foot = p + s[:, None] * v / ln
        d = np.linalg.norm(pos_xy - foot, axis=1)
        better = d < best
        best = np.where(better, d, best)
        seg = np.where(better, k, seg)
        dist = np.where(better, s, dist)
        n = np.array([-v[1], v[0]]) / ln
        off = np.where(better, (pos_xy - foot) @ n, off)
    seg = np.where(best <= OFF_TRACK, seg, -1)
    return seg, dist, off


# ---------------------------------------------------------------- binned counts
def epoch_tables(sess: dict, k: int) -> dict:
    """Per-trial occupancy and spike counts on the linearized track for run epoch k.

    sess keys: pos_t, pos_xy, pos_speed, spike_times (list of arrays), epoch_start, epoch_stop, trial_start,
    trial_stop, trial_start_well, trial_end_well. Returns occ (n_tr, 5, nb), counts (U, n_tr, 5, nb), lateral
    offset, speed and movement-direction (sine to the segment axis) sums per (n_tr, 5, nb), trial type names, the geometry, and n_spikes per unit in the epoch."""
    t0, t1 = sess['epoch_start'][k], sess['epoch_stop'][k]
    pt = sess['pos_t']
    inep = (pt >= t0) & (pt <= t1)
    tm = (sess['trial_start'] >= t0) & (sess['trial_stop'] <= t1 + 1e-6)
    tr = dict(start=sess['trial_start'][tm], stop=sess['trial_stop'][tm],
              begin=sess['trial_start_well'][tm], end=sess['trial_end_well'][tm])
    g = geometry(pt, sess['pos_xy'], tr, inep)
    names = np.array([TYPES.get((int(b), int(e)), '') for b, e in zip(tr['begin'], tr['end'])])
    keep = names != ''
    tr = {key: v[keep] for key, v in tr.items()}
    names = names[keep]
    seg, dist, off = linearize(sess['pos_xy'], g)
    lens = [np.linalg.norm(q - p) for p, q in _segments(g)]
    nb = int(np.ceil(max(lens) / BIN))
    b = np.minimum((dist / BIN).astype(int), nb - 1)
    tid = np.full(len(pt), -1)
    for j, (s, e) in enumerate(zip(tr['start'], tr['stop'])):
        tid[(pt >= s) & (pt <= e)] = j
    dt = np.gradient(pt)
    ok = inep & (tid >= 0) & (seg >= 0) & (sess['pos_speed'] > MIN_SPEED)
    n_tr = len(names)
    flat = (tid * len(SEGS) + seg) * nb + b
    size = n_tr * len(SEGS) * nb
    shape = (n_tr, len(SEGS), nb)
    occ = np.bincount(flat[ok], dt[ok], size).reshape(shape)
    nsamp = np.bincount(flat[ok], None, size).reshape(shape)
    offs = np.bincount(flat[ok], off[ok], size).reshape(shape)
    spd = np.bincount(flat[ok], sess['pos_speed'][ok], size).reshape(shape)
    # movement direction: sine of the angle between the movement (positions 3 samples back and ahead) and the
    # sample's segment axis, signed by the segment normal (the head direction is not in the files)
    xy, k3 = sess['pos_xy'], 3
    vel = np.zeros_like(xy)
    vel[k3:-k3] = (xy[2 * k3:] - xy[:-2 * k3]) / np.maximum(pt[2 * k3:] - pt[:-2 * k3], 1e-6)[:, None]
    nrm = np.array([np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p) for p, q in _segments(g)])
    sinth = np.where(seg >= 0, (vel * nrm[np.maximum(seg, 0)]).sum(1) / (np.linalg.norm(vel, axis=1) + 1e-9), 0.0)
    mdir = np.bincount(flat[ok], sinth[ok], size).reshape(shape)
    U = len(sess['spike_times'])
    counts = np.zeros((U, n_tr, len(SEGS), nb))
    nspk = np.zeros(U, np.int64)
    for i, st in enumerate(sess['spike_times']):
        st = st[(st >= t0) & (st <= t1)]
        nspk[i] = len(st)
        j = np.clip(np.searchsorted(pt, st), 1, len(pt) - 1)
        j -= (st - pt[j - 1]) < (pt[j] - st)
        j = j[ok[j]]
        counts[i] = np.bincount(flat[j], None, size).reshape(shape)
    return dict(occ=occ, nsamp=nsamp, off=offs, speed=spd, mdir=mdir, counts=counts, names=names, geometry=g,
                seg_len=lens, nb=nb, n_spikes=nspk, n_samples_on_track=int(ok.sum()))


def _rate(counts, occ, sigma=SIGMA_BINS):
    """Smoothed rate over the last axis (sigma in bins; 0 = none); NaN where the raw occupancy is below MIN_OCC."""
    c = gaussian_filter1d(counts, sigma, axis=-1, mode='nearest') if sigma else counts
    o = gaussian_filter1d(occ, sigma, axis=-1, mode='nearest') if sigma else occ
    return np.where(occ >= MIN_OCC, c / np.where(o > 0, o, 1), np.nan)


def _stem_bins(tab) -> np.ndarray:
    L, b = tab['seg_len'][0], tab.get('bin_cm', BIN)
    centre = (np.arange(tab['nb']) + 0.5) * b
    return (centre >= EDGE) & (centre <= L - tab.get('junction_edge_cm', EDGE))


# ---------------------------------------------------------------- measures
def splitter(tab, units, direction, n_shuffle=N_SHUFFLE, seed=0) -> dict:
    """SI and shuffle p per unit on the stem. direction 'OUT' or 'IN'."""
    names = tab['names']
    iL, iR = np.flatnonzero(names == f'{direction}_L'), np.flatnonzero(names == f'{direction}_R')
    out = dict(direction=direction, n_L=len(iL), n_R=len(iR), units=[], eligible=0, splitters=0)
    if min(len(iL), len(iR)) < MIN_TRIALS:
        out['fraction'] = float('nan')
        return out
    sb = _stem_bins(tab)
    idx = np.concatenate([iL, iR])
    occ = tab['occ'][idx][:, 0][:, sb]                       # (n, nbs)
    cnt = tab['counts'][units][:, idx][:, :, 0][:, :, sb]    # (U, n, nbs)
    rng = np.random.default_rng(seed)

    sig = tab.get('sigma_bins', SIGMA_BINS)

    def si(lab):
        rl = _rate(cnt[:, lab].sum(1), occ[lab].sum(0), sig)
        rr = _rate(cnt[:, ~lab].sum(1), occ[~lab].sum(0), sig)
        both = np.isfinite(rl[0]) & np.isfinite(rr[0])
        ml, mr = rl[:, both].mean(1), rr[:, both].mean(1)
        pk = np.maximum(np.nanmax(rl, 1), np.nanmax(rr, 1))
        return np.where(ml + mr > 0, (ml - mr) / np.where(ml + mr > 0, ml + mr, 1), 0.0), pk

    lab0 = np.r_[np.ones(len(iL), bool), np.zeros(len(iR), bool)]
    s0, peak = si(lab0)
    exceed = np.zeros(len(units))
    for _ in range(n_shuffle):
        exceed += np.abs(si(rng.permutation(lab0))[0]) >= np.abs(s0) - 1e-12
    p = (1 + exceed) / (1 + n_shuffle)
    elig = peak >= tab.get('peak_hz', PEAK_HZ)
    split = elig & (p < 0.05)
    out.update(si=s0.tolist(), p=p.tolist(), peak=peak.tolist(), eligible_mask=elig.tolist(),
               split_mask=split.tolist(), eligible=int(elig.sum()), splitters=int(split.sum()),
               fraction=float(split.sum() / elig.sum()) if elig.any() else float('nan'))
    return out


def arm_maps(tab, units) -> np.ndarray:
    """(U, 2, B) maps: left arm (OUT_L, then IN_L bins), right arm (OUT_R, then IN_R), aligned from the junction."""
    nb = int(min(tab['seg_len'][3], tab['seg_len'][4]) // tab.get('bin_cm', BIN))
    maps = np.zeros((len(units), 2, 2 * nb))
    for k, (arm, side) in enumerate(((3, 'L'), (4, 'R'))):
        for h, d in enumerate(('OUT', 'IN')):
            i = tab['names'] == f'{d}_{side}'
            r = _rate(tab['counts'][units][:, i][:, :, arm, :nb].sum(1), tab['occ'][i][:, arm, :nb].sum(0),
                      tab.get('sigma_bins', SIGMA_BINS))
            maps[:, k, h * nb:(h + 1) * nb] = np.nan_to_num(r)
    return maps


def repetition(tab, units) -> dict:
    out = repetition_index(arm_maps(tab, units))
    out['n_units_input'] = len(units)
    return out


def repetition_null(tab, units, n_perm=200, seed=0) -> dict:
    """Permutation null of the repetition index: the right-arm maps are reassigned to random other units
    (twins.repetition_index unchanged, applied to the permuted maps). p = share of permutations >= the observed."""
    maps = arm_maps(tab, units)
    obs = repetition_index(maps)['ordered']
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        m = maps.copy()
        m[:, 1] = maps[rng.permutation(len(units)), 1]
        null.append(repetition_index(m)['ordered'])
    null = np.array(null, float)
    null = null[np.isfinite(null)]
    return dict(ordered=obs, null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)),
                p=float((1 + (null >= obs).sum()) / (1 + len(null))), n_perm=int(len(null)))


def _loo_balanced(X, y, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    pred = np.empty(len(y), int)
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[i] = m.predict(sc.transform(X[i:i + 1]))[0]
    return float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)]))


def _trial_features(tab, idx, units):
    sb = np.flatnonzero(_stem_bins(tab))
    groups = np.array_split(sb, DEC_BINS)
    occ = tab['occ'][idx][:, 0]
    feats, beh = [], []
    for gi in groups:
        o = occ[:, gi].sum(1)
        n = tab['nsamp'][idx][:, 0][:, gi].sum(1)
        c = tab['counts'][units][:, idx][:, :, 0][:, :, gi].sum(2)          # (U, n)
        feats.append((c / np.where(o > 0, o, np.inf)).T)
        beh.append(np.c_[tab['off'][idx][:, 0][:, gi].sum(1) / np.maximum(n, 1),
                         tab['speed'][idx][:, 0][:, gi].sum(1) / np.maximum(n, 1)])
    return np.hstack(feats), np.hstack(beh)


def decoding(tab, units, direction, n_units=None, n_draws=N_DRAWS, n_perm=N_PERM, seed=0) -> dict:
    names = tab['names']
    iL, iR = np.flatnonzero(names == f'{direction}_L'), np.flatnonzero(names == f'{direction}_R')
    out = dict(direction=direction, n_L=len(iL), n_R=len(iR), n_units_pool=len(units))
    if min(len(iL), len(iR)) < MIN_TRIALS or len(units) == 0:
        return out
    idx = np.concatenate([iL, iR])
    y = np.r_[np.ones(len(iL), int), np.zeros(len(iR), int)]
    rng = np.random.default_rng(seed)
    X, B = _trial_features(tab, idx, np.asarray(units))
    acc = _loo_balanced(X, y)
    null = np.array([_loo_balanced(X, rng.permutation(y)) for _ in range(n_perm)])
    out.update(acc=acc, p_perm=float((1 + (null >= acc).sum()) / (1 + n_perm)), null_mean=float(null.mean()),
               n_perm=n_perm, behaviour_acc=_loo_balanced(B, y))
    if n_units is not None and 0 < n_units <= len(units):
        draws = []
        for _ in range(n_draws):
            sub = np.sort(rng.choice(len(units), n_units, replace=False))
            draws.append(_loo_balanced(X.reshape(len(y), DEC_BINS, len(units))[:, :, sub].reshape(len(y), -1), y))
        out.update(acc_equal_units=float(np.mean(draws)), acc_equal_units_sd=float(np.std(draws)),
                   n_units_equal=int(n_units), n_draws=n_draws)
    return out


# ---------------------------------------------------------------- synthetic ground truth
def synth_session(seed=0, n_units=60, n_trials=80, splitter_frac=0.0, splitter_gain=0.6, repeat_frac=0.0,
                  arm=70.0, spacing=35.0, speed=25.0, fs=30.0, pause=3.0, error_rate=0.1, base_hz=0.3, peak_hz=10.0,
                  field_sd=6.0, jitter=1.5) -> dict:
    """A W-track session in the dandi447 format, with a planted answer in `truth`.

    Wells C (0, 0), L (-spacing, 0), R (spacing, 0); arms of length `arm` along -y; the connector at y = -arm. The
    rat alternates (C, L, C, R, ...); with probability `error_rate` an outbound run repeats the previous side.
    Every unit has one Gaussian field (peak `peak_hz`, SD `field_sd` cm) at a random place on the stem, the
    connector or an arm, plus `base_hz`. Planted splitters (first splitter_frac of units): a field on the stem whose
    rate is x (1 + gain) on L trials and x (1 - gain) on R trials. Planted repeaters (the next repeat_frac): fields
    on both arms at the same distance from the junction. Other units with an arm field have it on one arm."""
    rng = np.random.default_rng(seed)
    C, L, R = np.array([0., 0.]), np.array([-spacing, 0.]), np.array([spacing, 0.])
    JC, JL, JR = C + [0, -arm], L + [0, -arm], R + [0, -arm]
    route = {'OUT_L': [C, JC, JL, L], 'OUT_R': [C, JC, JR, R], 'IN_L': [L, JL, JC, C], 'IN_R': [R, JR, JC, C]}
    dt = 1 / fs
    t, ts, xs, sp, trials, last = 0.0, [], [], [], [], 'R'
    for k in range(n_trials):
        if k % 2 == 0:
            side = last if rng.random() < error_rate else ('L' if last == 'R' else 'R')
            name, last = f'OUT_{side}', side
        else:
            name = f'IN_{last}'
        pts = route[name]
        npause = int(pause * fs)
        for _ in range(npause):
            ts.append(t); xs.append(pts[0] + rng.normal(0, 0.5, 2)); sp.append(0.0); t += dt
        t_start = t
        for p, q in zip(pts[:-1], pts[1:]):
            n = max(int(np.linalg.norm(q - p) / speed * fs), 1)
            nv = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p)
            for s in np.linspace(0, 1, n, endpoint=False):
                ts.append(t); xs.append(p + s * (q - p) + rng.normal(0, jitter) * nv); sp.append(speed); t += dt
        trials.append((t_start, t - dt, name))
    ts, xs, sp = np.array(ts), np.array(xs), np.array(sp)
    tr_begin = np.array([{'IN_L': 2, 'IN_R': 3}.get(n, 1) for *_, n in trials])
    tr_end = np.array([{'OUT_L': 2, 'OUT_R': 3}.get(n, 1) for *_, n in trials])
    tr_name = np.array([n for *_, n in trials])
    tid = np.full(len(ts), -1)
    for j, (s, e, *_r) in enumerate(trials):
        tid[(ts >= s) & (ts <= e)] = j
    g = dict(C=C, L=L, R=R, JC=JC, JL=JL, JR=JR)
    seg, dist, _ = linearize(xs, g)
    n_split, n_rep = int(round(splitter_frac * n_units)), int(round(repeat_frac * n_units))
    kind = np.array(['split'] * n_split + ['repeat'] * n_rep + ['other'] * (n_units - n_split - n_rep))
    lens = [np.linalg.norm(q - p) for p, q in _segments(g)]
    spikes, fseg, fpos = [], [], []
    for u in range(n_units):
        if kind[u] == 'split':
            s_, d_ = 0, rng.uniform(EDGE + 5, lens[0] - EDGE - 5)
        elif kind[u] == 'repeat':
            s_, d_ = 3, rng.uniform(5, lens[3] - 5)
        else:
            s_ = int(rng.integers(5))
            d_ = rng.uniform(5, lens[s_] - 5)
        fseg.append(s_); fpos.append(d_)
        lam = np.full(len(ts), base_hz)
        hit = seg == s_
        if kind[u] == 'repeat':
            hit = (seg == 3) | (seg == 4)
        f = peak_hz * np.exp(-0.5 * ((dist - d_) / field_sd) ** 2)
        gain = np.ones(len(ts))
        if kind[u] == 'split':
            sideL = np.array([tr_name[j].endswith('L') if j >= 0 else False for j in tid])
            gain = np.where(tid >= 0, np.where(sideL, 1 + splitter_gain, 1 - splitter_gain), 1.0)
        lam = lam + np.where(hit, f * gain, 0.0)
        n = rng.poisson(lam * dt)
        st = np.repeat(ts, n) + rng.uniform(0, dt, n.sum()) - dt / 2
        spikes.append(np.sort(st))
    return dict(pos_t=ts, pos_xy=xs, pos_speed=sp, spike_times=spikes,
                unit_region=np.array(['SYN'] * n_units), epoch_start=np.array([ts[0]]),
                epoch_stop=np.array([ts[-1]]), trial_start=np.array([s for s, *_ in trials]),
                trial_stop=np.array([e for _, e, *_r in trials]), trial_start_well=tr_begin,
                trial_end_well=tr_end, truth=dict(kind=kind, field_seg=np.array(fseg), field_pos=np.array(fpos),
                                                  seg=seg, dist=dist))


def shuffle_trial_labels(sess, seed=0) -> dict:
    """A copy of `sess` with the outer well of each direction's trials permuted (destroys trajectory dependence
    and keeps the spikes, positions and trial counts)."""
    rng = np.random.default_rng(seed)
    s = dict(sess)
    b, e = sess['trial_start_well'].copy(), sess['trial_end_well'].copy()
    out = np.flatnonzero((b == 1) & (e > 1))
    inn = np.flatnonzero((e == 1) & (b > 1))
    e[out] = rng.permutation(e[out])
    b[inn] = rng.permutation(b[inn])
    s['trial_start_well'], s['trial_end_well'] = b, e
    return s
