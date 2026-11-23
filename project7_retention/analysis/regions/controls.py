#!/usr/bin/env python3
"""Behaviour controls for the region measures, as fixed by the reading rule registered 2026-11-21T19:16:43Z
(cpu-angad:~/symm/results/project7/regions_20261122/reading_rule.json, text sha256 16b50390...).

    controlled_splitter(tab, units, direction)   Poisson GLM per unit on (trial, 10-cm stem bin) spike counts with
                                                 log occupancy as offset. Reduced: stem bin + natural splines (3 df)
                                                 of lateral offset, speed and movement direction. Full: + trajectory
                                                 type. Statistic: deviance reduction. Null: N_PERM permutations of the
                                                 trajectory labels among the direction's trials, one permutation for all
                                                 units. Kinsky et al. 2020 (PMC7229120), following Wood et al. 2000.
    paired_decoding(tab, units, direction)       leave-one-out decoders (measures._loo_balanced settings) on neural
                                                 and on behaviour features of the same trials; balanced accuracy
                                                 difference with a stratified bootstrap over trials (N_BOOT draws).
    repetition_removal(tab, units)               5-fold (by trial) cross-validated Poisson log-likelihood on the three
                                                 arms: model S (splines of speed and of distance to the well, apart for
                                                 approach and leave) against model P (S + arm x bin x mode maps); units
                                                 P does not improve are removed; repetition before and after.
    geometric_baseline(tab, units)               repetition outer-outer against outer-centre, aligned by distance to the
                                                 well and approach or leave (descriptive).
    synth_behaviour_session(...)                 the gate sessions: a W-track rat with a lateral and a speed bias
                                                 between trial types on the stem, and planted cell kinds.

Choices the rule did not fix (ours, fixed before the gates ran): ridge 1e-3 on the splitter GLM and 1.0 on the CV
models (standardized columns, intercept not penalized); spline knots at the 5, 35, 65 and 95% quantiles of the rows;
rows need occupancy >= 20 ms; the synthetic rat's per-trial lateral SD 2 cm and speed SD 10% (so that behaviour alone
decodes the trial type at about the animals' level), its slowing to 50% speed at a well, and the cell tunings below.

Peak memory: rows x columns float64 per fit (about 200 x 60 at most), permutations 500 x n_trials int; under 50 MB.
"""
from __future__ import annotations

import numpy as np

from project7_retention.analysis.twins import repetition_index
from project7_retention.analysis.regions import measures as M

N_PERM, N_BOOT, GROUP_BINS, RIDGE_GLM, RIDGE_CV = 500, 2000, 5, 1e-3, 1.0


# ---------------------------------------------------------------- Poisson GLM
def poisson_fit(X, y, off, beta0=None, ridge=RIDGE_GLM, iters=50, tol=1e-8):
    """Penalized IRLS; returns (beta, deviance)."""
    p = X.shape[1]
    R = ridge * np.eye(p)
    R[0, 0] = 1e-8          # numerical guard: a CV fold with no spikes drives the intercept to -inf (added 19:31Z)
    b = np.zeros(p) if beta0 is None else beta0.copy()
    if beta0 is None:
        b[0] = np.log(max(y.sum(), 1e-3) / np.exp(off).sum())
    def objective(bb):
        mu_ = np.exp(np.clip(X @ bb + off, -30, 30))
        d_ = 2.0 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu_), 0.0) - (y - mu_))
        return d_ + bb @ R @ bb, d_

    obj, _ = objective(b)
    for _ in range(iters):
        eta = np.clip(X @ b + off, -30, 30)
        mu = np.exp(eta)
        z = eta - off + (y - mu) / mu
        H = X.T @ (mu[:, None] * X) + R
        try:
            bn = np.linalg.solve(H, X.T @ (mu * z))
        except np.linalg.LinAlgError:
            bn = np.linalg.lstsq(H, X.T @ (mu * z), rcond=None)[0]
        # step halving (added 19:45Z): a sparse unit can make the plain IRLS step diverge to non-finite values
        step, new = 1.0, objective(bn)[0] if np.all(np.isfinite(bn)) else np.inf
        while not (np.isfinite(new) and new <= obj + 1e-9) and step > 1e-6:
            step /= 2
            cand = b + step * (bn - b)
            new = objective(cand)[0] if np.all(np.isfinite(cand)) else np.inf
        if step < 1.0:
            bn = b + step * (bn - b)
        done = np.max(np.abs(bn - b)) < tol or step <= 1e-6
        b, obj = bn, min(obj, new)
        if done:
            break
    return b, float(objective(b)[1])


def ns_basis(x, knots):
    """Truncated-power natural cubic spline basis without intercept: len(knots) - 1 columns, linear beyond the
    boundary knots (tested)."""
    k = np.asarray(knots, float)
    K = len(k)

    def d(i):
        return (np.maximum(x - k[i], 0) ** 3 - np.maximum(x - k[-1], 0) ** 3) / (k[-1] - k[i])
    return np.column_stack([x] + [d(i) - d(K - 2) for i in range(K - 2)])


def _spline(x):
    if np.ptp(x) < 1e-9:
        return np.zeros((len(x), 0))
    knots = np.unique(np.percentile(x, (5, 35, 65, 95)))
    return ns_basis(x, knots) if len(knots) >= 3 else x[:, None]


def _standardize(Z):
    if Z.shape[1] == 0:
        return Z
    sd = Z.std(0)
    keep = sd > 1e-9
    return (Z[:, keep] - Z[:, keep].mean(0)) / sd[keep]


def _onehot(v, drop_first=True):
    lv = np.unique(v)
    cols = [(v == a).astype(float) for a in (lv[1:] if drop_first else lv)]
    return np.column_stack(cols) if cols else np.zeros((len(v), 0))


# ---------------------------------------------------------------- rows
def stem_rows(tab, idx, units):
    """Rows (trial, 10-cm stem group) on the stem core: trial position in idx, group, lateral offset, speed, movement
    direction (means), occupancy, counts (U, rows)."""
    sb = np.flatnonzero(M._stem_bins(tab))
    groups = [sb[i:i + GROUP_BINS] for i in range(0, len(sb), GROUP_BINS)]
    T, G = [], []
    lat, spd, mdr, occ, cnt = [], [], [], [], []
    for gi, gb in enumerate(groups):
        o = tab['occ'][idx][:, 0][:, gb].sum(1)
        n = tab['nsamp'][idx][:, 0][:, gb].sum(1)
        ok = (o >= M.MIN_OCC) & (n > 0)
        T.append(np.flatnonzero(ok)); G.append(np.full(ok.sum(), gi))
        lat.append(tab['off'][idx][:, 0][:, gb].sum(1)[ok] / n[ok])
        spd.append(tab['speed'][idx][:, 0][:, gb].sum(1)[ok] / n[ok])
        mdr.append(tab['mdir'][idx][:, 0][:, gb].sum(1)[ok] / n[ok])
        occ.append(o[ok])
        cnt.append(tab['counts'][units][:, idx][:, :, 0][:, :, gb].sum(2)[:, ok])
    cat = np.concatenate
    return dict(trial=cat(T), group=cat(G), lat=cat(lat), speed=cat(spd), mdir=cat(mdr), occ=cat(occ),
                counts=np.concatenate(cnt, axis=1))


def _dir_trials(tab, direction):
    names = tab['names']
    iL, iR = np.flatnonzero(names == f'{direction}_L'), np.flatnonzero(names == f'{direction}_R')
    return iL, iR


# ---------------------------------------------------------------- control 1
def controlled_splitter(tab, units, direction, n_perm=N_PERM, seed=0) -> dict:
    iL, iR = _dir_trials(tab, direction)
    units = np.asarray(units)
    out = dict(direction=direction, n_L=len(iL), n_R=len(iR), n_units=len(units))
    if min(len(iL), len(iR)) < M.MIN_TRIALS or len(units) == 0:
        out['fraction'] = None
        return out
    idx = np.concatenate([iL, iR])
    lab = np.r_[np.ones(len(iL)), np.zeros(len(iR))]
    elig = np.array(M.splitter(tab, units, direction, n_shuffle=0)['eligible_mask'], bool)
    r = stem_rows(tab, idx, units)
    off = np.log(r['occ'])
    Xred = np.column_stack([np.ones(len(off)), _onehot(r['group']),
                            _standardize(np.column_stack([_spline(r['lat']), _spline(r['speed']), _spline(r['mdir'])]))])
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(lab) for _ in range(n_perm)])
    D = np.zeros(len(units))
    Db = np.zeros((n_perm, len(units)))
    for u in range(len(units)):
        y = r['counts'][u]
        if y.sum() == 0:
            continue
        b0, dev0 = poisson_fit(Xred, y, off)
        start = np.r_[b0, 0.0]
        _, dev1 = poisson_fit(np.column_stack([Xred, lab[r['trial']]]), y, off, start)
        D[u] = dev0 - dev1
        for k in range(n_perm):
            _, devk = poisson_fit(np.column_stack([Xred, perms[k][r['trial']]]), y, off, start)
            Db[k, u] = dev0 - devk
    p = (1 + (Db >= D - 1e-9).sum(0)) / (1 + n_perm)
    ctrl = elig & (p < 0.05)
    # fraction null: permutation k scored against the other n_perm - 1
    pk = (1 + (Db[None, :, :] >= Db[:, None, :] - 1e-9).sum(1) - 1) / n_perm     # (n_perm, U), self excluded
    sigk = (pk < 0.05) & elig[None, :]
    null = sigk.sum(1) / max(elig.sum(), 1)
    out.update(eligible=int(elig.sum()), controlled=int(ctrl.sum()),
               fraction=float(ctrl.sum() / elig.sum()) if elig.any() else None,
               null_p95=float(np.percentile(null, 95)), null_mean=float(null.mean()),
               n_sig_null=sigk.sum(1).tolist(), D=D.tolist(), p=p.tolist(), eligible_mask=elig.tolist(),
               controlled_mask=ctrl.tolist(), n_rows=int(len(off)), n_perm=n_perm)
    return out


# ---------------------------------------------------------------- control 2
def behaviour_features(tab, idx):
    sb = np.flatnonzero(M._stem_bins(tab))
    feats = []
    for gi in np.array_split(sb, M.DEC_BINS):
        n = np.maximum(tab['nsamp'][idx][:, 0][:, gi].sum(1), 1)
        feats.append(np.c_[tab['off'][idx][:, 0][:, gi].sum(1) / n, tab['speed'][idx][:, 0][:, gi].sum(1) / n,
                           tab['mdir'][idx][:, 0][:, gi].sum(1) / n])
    return np.hstack(feats)


def _loo_pred(X, y, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    pred = np.empty(len(y), int)
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        sc = StandardScaler().fit(X[tr])
        pred[i] = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[i:i + 1]))[0]
    return pred


def _bal(correct, y, w=None):
    return float(np.mean([correct[y == c].mean() for c in (0, 1)]))


def paired_decoding(tab, units, direction, n_boot=N_BOOT, seed=0) -> dict:
    iL, iR = _dir_trials(tab, direction)
    out = dict(direction=direction, n_L=len(iL), n_R=len(iR), n_units=len(units))
    if min(len(iL), len(iR)) < M.MIN_TRIALS or len(units) == 0:
        return out
    idx = np.concatenate([iL, iR])
    y = np.r_[np.ones(len(iL), int), np.zeros(len(iR), int)]
    Xn, _ = M._trial_features(tab, idx, np.asarray(units))
    Xb = behaviour_features(tab, idx)
    cn, cb = _loo_pred(Xn, y) == y, _loo_pred(Xb, y) == y
    rng = np.random.default_rng(seed)
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        s1, s0 = rng.choice(i1, len(i1)), rng.choice(i0, len(i0))
        boot[k] = 0.5 * (cn[s1].mean() + cn[s0].mean()) - 0.5 * (cb[s1].mean() + cb[s0].mean())
    out.update(acc_neural=_bal(cn, y), acc_behaviour=_bal(cb, y), diff=_bal(cn, y) - _bal(cb, y),
               ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], boot=boot.tolist())
    return out


# ---------------------------------------------------------------- control 3
ARMS = ((0, 'C'), (3, 'L'), (4, 'R'))


def arm_rows(tab, units):
    """Rows (trial, arm, 10-cm group) on the centre arm (the stem) and the outer arms, with mode (1 approach, 0 leave
    the arm's well), distance to the well (cm, group centre), speed (mean), occupancy and counts (U, rows)."""
    L = min(tab['seg_len'][0], tab['seg_len'][3], tab['seg_len'][4])
    b = tab.get('bin_cm', M.BIN)
    nb = int(L // b)
    groups = [np.arange(i, min(i + GROUP_BINS, nb)) for i in range(0, nb, GROUP_BINS)]
    names = tab['names']
    rows = dict(trial=[], arm=[], group=[], mode=[], dist=[], speed=[], occ=[])
    cnt = []
    for seg, side in ARMS:
        for j, nm in enumerate(names):
            if side == 'C':
                mode = 1 if nm.startswith('IN') else 0
            elif nm.endswith(side):
                mode = 1 if nm.startswith('OUT') else 0
            else:
                continue
            for gi, gb in enumerate(groups):
                o = tab['occ'][j, seg, gb].sum()
                n = tab['nsamp'][j, seg, gb].sum()
                if o < M.MIN_OCC or n == 0:
                    continue
                centre = (gb.mean() + 0.5) * b                    # from the segment start
                dist = centre if seg == 0 else tab['seg_len'][seg] - centre
                for key, v in (('trial', j), ('arm', seg), ('group', gi), ('mode', mode), ('dist', dist),
                               ('speed', tab['speed'][j, seg, gb].sum() / n), ('occ', o)):
                    rows[key].append(v)
                cnt.append(tab['counts'][units][:, j, seg, gb].sum(1))
    out = {k: np.asarray(v) for k, v in rows.items()}
    out['counts'] = np.array(cnt).T if cnt else np.zeros((len(units), 0))
    return out


def _cv_ll(X, y, off, folds, ridge):
    ll = 0.0
    for f in np.unique(folds):
        tr = folds != f
        b, _ = poisson_fit(X[tr], y[tr], off[tr], ridge=ridge)
        mu = np.exp(np.clip(X[~tr] @ b + off[~tr], -30, 30))
        ll += float(np.sum(y[~tr] * np.log(mu) - mu))
    return ll


def repetition_removal(tab, units, n_perm=200, seed=0) -> dict:
    units = np.asarray(units)
    r = arm_rows(tab, units)
    off = np.log(r['occ'])
    sd = _standardize(np.column_stack([_spline(r['dist']) * r['mode'][:, None], _spline(r['dist']) * (1 - r['mode'])[:, None],
                                       _spline(r['speed'])]))
    XS = np.column_stack([np.ones(len(off)), r['mode'], sd])
    cell = (r['arm'] * 100 + r['group'] * 2 + r['mode'])
    XP = np.column_stack([XS, _onehot(cell)])
    trials = np.unique(r['trial'])
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(trials), np.arange(len(trials)) % 5))
    folds = np.array([fold_of[t] for t in r['trial']])
    llS, llP = np.zeros(len(units)), np.zeros(len(units))
    for u in range(len(units)):
        y = r['counts'][u]
        if y.sum() == 0:
            llS[u] = llP[u] = 0.0
            continue
        llS[u] = _cv_ll(XS, y, off, folds, RIDGE_CV)
        llP[u] = _cv_ll(XP, y, off, folds, RIDGE_CV)
    kept = llP > llS
    before = M.repetition_null(tab, units, n_perm=n_perm, seed=seed)
    after = M.repetition_null(tab, units[kept], n_perm=n_perm, seed=seed) if kept.sum() >= 2 else None
    return dict(n_units=len(units), n_kept=int(kept.sum()), kept_mask=kept.tolist(), llS=llS.tolist(), llP=llP.tolist(),
                before=before, after=after, n_rows=int(len(off)))


def _aligned_maps(tab, units):
    """(U, 3, 2 nb) maps: centre, left, right arm; bins = distance to the well ascending, approach then leave."""
    b = tab.get('bin_cm', M.BIN)
    nb = int(min(tab['seg_len'][0], tab['seg_len'][3], tab['seg_len'][4]) // b)
    names = tab['names']
    maps = np.zeros((len(units), 3, 2 * nb))
    for k, (seg, side) in enumerate(ARMS):
        for h, approach in enumerate((True, False)):
            if side == 'C':
                i = np.array([nm.startswith('IN') == approach for nm in names])
            else:
                i = np.array([nm.endswith(side) and nm.startswith('OUT') == approach for nm in names])
            if not i.any():
                continue
            if seg == 0:
                sl = slice(0, nb)
                rr = M._rate(tab['counts'][units][:, i][:, :, seg, sl].sum(1), tab['occ'][i][:, seg, sl].sum(0),
                             tab.get('sigma_bins', M.SIGMA_BINS))
            else:
                n0 = int(tab['seg_len'][seg] // b)
                sl = slice(n0 - nb, n0)
                rr = M._rate(tab['counts'][units][:, i][:, :, seg, sl].sum(1), tab['occ'][i][:, seg, sl].sum(0),
                             tab.get('sigma_bins', M.SIGMA_BINS))[:, ::-1]
            maps[:, k, h * nb:(h + 1) * nb] = np.nan_to_num(rr)
    return maps


def geometric_baseline(tab, units) -> dict:
    m = _aligned_maps(tab, np.asarray(units))
    if len(units) < 2:
        return {}
    rep = lambda a, b: repetition_index(m[:, [a, b]])['ordered']
    return dict(outer_outer=rep(1, 2), outer_centre=float(np.nanmean([rep(1, 0), rep(2, 0)])), n_units=len(units))


# ---------------------------------------------------------------- synthetic gate sessions
def synth_behaviour_session(seed=0, kinds=None, n_trials=80, lateral_bias=3.0, speed_bias=0.15, lat_trial_sd=2.0,
                            speed_trial_sd=0.10, slow_at_well=0.5, arm=70.0, spacing=35.0, speed=25.0, fs=30.0,
                            pause=3.0, error_rate=0.1, base_hz=0.3, peak_hz=10.0, field_sd=6.0, jitter=1.5,
                            memory_gain=0.6) -> dict:
    """A W-track session in the dandi447 format with behaviour that differs between trial types on the stem.

    Behaviour. Per trial, the stem run is shifted sideways by +lateral_bias / 2 (left trials) or -lateral_bias / 2
    (right trials) plus N(0, lat_trial_sd) cm, and its speed is x (1 +- speed_bias / 2) x (1 + N(0, speed_trial_sd)).
    On every arm the speed falls linearly to slow_at_well x speed at the well (approach and leave alike).
    Cell kinds (counts in `kinds`):
      memory    stem field x (1 + memory_gain) on left trials, x (1 - memory_gain) on right trials
      lat       stem field x exp(-(offset - 3)^2 / (2 x 2^2)), offset = signed lateral offset (cm, left positive)
      speed     stem field x (v / speed)^3
      approach  10 x exp(-distance to well / 15) while approaching any well (all three arms alike)
      armspeed  5 x (v / speed)^3 on any arm
      repeat    the same field on both outer arms (same distance from the junction), none on the centre arm
      other     one field anywhere
    """
    kinds = kinds or dict(memory=15, lat=15, speed=15, other=15)
    rng = np.random.default_rng(seed)
    C, L, R = np.array([0., 0.]), np.array([-spacing, 0.]), np.array([spacing, 0.])
    JC, JL, JR = C + [0, -arm], L + [0, -arm], R + [0, -arm]
    wells = [tuple(C), tuple(L), tuple(R)]
    route = {'OUT_L': [C, JC, JL, L], 'OUT_R': [C, JC, JR, R], 'IN_L': [L, JL, JC, C], 'IN_R': [R, JR, JC, C]}
    dt = 1 / fs
    t, ts, xs, sp, trials, last = 0.0, [], [], [], [], 'R'
    for k in range(n_trials):
        if k % 2 == 0:
            side = last if rng.random() < error_rate else ('L' if last == 'R' else 'R')
            name, last = f'OUT_{side}', side
        else:
            name = f'IN_{last}'
        sgn = 1.0 if name.endswith('L') else -1.0
        shift = sgn * lateral_bias / 2 + rng.normal(0, lat_trial_sd)
        vstem = speed * (1 + sgn * speed_bias / 2) * (1 + rng.normal(0, speed_trial_sd))
        pts = route[name]
        for _ in range(int(pause * fs)):
            ts.append(t); xs.append(pts[0] + rng.normal(0, 0.5, 2)); sp.append(0.0); t += dt
        t_start = t
        for p, q in zip(pts[:-1], pts[1:]):
            ln = np.linalg.norm(q - p)
            u = (q - p) / ln
            stem = abs(p[0]) < 1e-9 and abs(q[0]) < 1e-9
            near_well = tuple(p) in wells or tuple(q) in wells
            s = 0.0
            while s < ln:
                if near_well:
                    dw = s if tuple(p) in wells else ln - s
                    v = (vstem if stem else speed) * (slow_at_well + (1 - slow_at_well) * min(dw / arm, 1.0))
                else:
                    v = speed
                pos = p + s * u
                lat = rng.normal(0, jitter) + (shift if stem else 0.0)
                pos = pos + np.array([-lat, 0.0]) if stem else pos + rng.normal(0, jitter) * np.array([-u[1], u[0]])
                ts.append(t); xs.append(pos); sp.append(v); t += dt
                s += v * dt
        trials.append((t_start, t - dt, name))
    ts, xs, sp = np.array(ts), np.array(xs), np.array(sp)
    tr_name = np.array([n for *_, n in trials])
    tid = np.full(len(ts), -1)
    for j, (s0, e0, _n) in enumerate(trials):
        tid[(ts >= s0) & (ts <= e0)] = j
    g = dict(C=C, L=L, R=R, JC=JC, JL=JL, JR=JR)
    seg, dist, _ = M.linearize(xs, g)
    lens = [np.linalg.norm(q - p) for p, q in M._segments(g)]
    left_off = -(xs[:, 0])                                    # stem: positive toward the left arm
    sideL = np.where(tid >= 0, np.char.endswith(tr_name[np.maximum(tid, 0)], 'L'), False)
    approach = np.where(tid >= 0, np.array([(n.startswith('OUT') ^ (sg == 0)) for n, sg in
                                            zip(tr_name[np.maximum(tid, 0)], seg)]), False)
    dwell = np.where(seg == 0, dist, np.where(np.isin(seg, (3, 4)), arm - dist, np.inf))
    kind = np.concatenate([[k] * n for k, n in kinds.items()])
    spikes, fpos = [], []
    for kd in kind:
        lam = np.full(len(ts), base_hz)
        if kd in ('memory', 'lat', 'speed'):
            d0 = rng.uniform(M.EDGE + 8, lens[0] - M.EDGE - 8)
            f = peak_hz * np.exp(-0.5 * ((dist - d0) / field_sd) ** 2) * (seg == 0)
            if kd == 'memory':
                f = f * np.where(sideL, 1 + memory_gain, 1 - memory_gain)
            elif kd == 'lat':
                f = f * np.exp(-0.5 * ((left_off - 3.0) / 2.0) ** 2) * 2.5
            else:
                f = f * (sp / speed) ** 3
        elif kd == 'approach':
            d0 = np.nan
            f = 10.0 * np.exp(-dwell / 15.0) * approach * np.isin(seg, (0, 3, 4))
        elif kd == 'armspeed':
            d0 = np.nan
            f = 5.0 * (sp / speed) ** 3 * np.isin(seg, (0, 3, 4))
        elif kd == 'repeat':
            d0 = rng.uniform(5, lens[3] - 5)
            f = peak_hz * np.exp(-0.5 * ((dist - d0) / field_sd) ** 2) * np.isin(seg, (3, 4))
        else:
            s_ = int(rng.integers(5))
            d0 = rng.uniform(5, lens[s_] - 5)
            f = peak_hz * np.exp(-0.5 * ((dist - d0) / field_sd) ** 2) * (seg == s_)
        fpos.append(d0)
        lam = lam + f
        n = rng.poisson(lam * dt)
        spikes.append(np.sort(np.repeat(ts, n) + rng.uniform(0, dt, n.sum()) - dt / 2))
    return dict(pos_t=ts, pos_xy=xs, pos_speed=sp, spike_times=spikes, unit_region=np.array(['SYN'] * len(kind)),
                epoch_start=np.array([ts[0]]), epoch_stop=np.array([ts[-1]]),
                trial_start=np.array([s0 for s0, *_ in trials]), trial_stop=np.array([e0 for _, e0, _n in trials]),
                trial_start_well=np.array([{'IN_L': 2, 'IN_R': 3}.get(n, 1) for n in tr_name]),
                trial_end_well=np.array([{'OUT_L': 2, 'OUT_R': 3}.get(n, 1) for n in tr_name]),
                truth=dict(kind=kind, field_pos=np.array(fpos)))


# ---------------------------------------------------------------- drivers
G12_KINDS = dict(memory=15, lat=15, speed=15, other=15)
G3_NULL_KINDS = dict(lat=20, speed=20, other=20)
G4_KINDS = dict(approach=10, armspeed=10, repeat=15, other=25)
SEEDS = (0, 1, 2, 3, 4)


def gates(n_perm=N_PERM) -> dict:
    """G1-G4 of the reading rule on synthetic sessions. Thresholds are the rule's."""
    pool = {k: [0, 0, 0] for k in ('lat', 'speed', 'memory')}        # eligible, uncontrolled flagged, controlled
    g3 = dict(null={}, memory={})
    per_seed = {}
    for seed in SEEDS:
        s = synth_behaviour_session(seed, G12_KINDS)
        tab = M.epoch_tables(s, 0)
        kind = s['truth']['kind']
        units = np.arange(len(kind))
        per_seed[seed] = {}
        for d in ('OUT', 'IN'):
            unc = M.splitter(tab, units, d, seed=seed)
            ctl = controlled_splitter(tab, units, d, n_perm=n_perm, seed=seed)
            el, uf, cf = np.array(unc['eligible_mask']), np.array(unc['split_mask']), np.array(ctl['controlled_mask'])
            for k in pool:
                m = (kind == k) & el
                pool[k][0] += int(m.sum()); pool[k][1] += int(uf[m].sum()); pool[k][2] += int(cf[m].sum())
            per_seed[seed][d] = {k: dict(eligible=int(((kind == k) & el).sum()), uncontrolled=int(uf[(kind == k) & el].sum()),
                                         controlled=int(cf[(kind == k) & el].sum())) for k in pool}
            g3['memory'].setdefault(d, []).append({k: v for k, v in paired_decoding(tab, units, d, seed=seed).items() if k != 'boot'})
        s0 = synth_behaviour_session(seed, G3_NULL_KINDS)
        tab0 = M.epoch_tables(s0, 0)
        for d in ('OUT', 'IN'):
            g3['null'].setdefault(d, []).append({k: v for k, v in paired_decoding(tab0, np.arange(len(s0['truth']['kind'])), d, seed=seed).items() if k != 'boot'})
    mv = [pool['lat'][i] + pool['speed'][i] for i in range(3)]
    G1 = dict(eligible=mv[0], uncontrolled_frac=mv[1] / mv[0], controlled_frac=mv[2] / mv[0],
              lat=dict(zip(('eligible', 'uncontrolled', 'controlled'), pool['lat'])),
              speed=dict(zip(('eligible', 'uncontrolled', 'controlled'), pool['speed'])))
    G1['pass'] = bool(G1['uncontrolled_frac'] >= 0.5 and G1['controlled_frac'] <= 0.10)
    G2 = dict(eligible=pool['memory'][0], controlled_frac=pool['memory'][2] / pool['memory'][0],
              uncontrolled_frac=pool['memory'][1] / pool['memory'][0])
    G2['pass'] = bool(G2['controlled_frac'] >= 0.8)
    G3 = {}
    for d in ('OUT', 'IN'):
        n_null_ok = sum(r['ci'][0] <= 0 for r in g3['null'][d])
        n_mem_ok = sum(r['ci'][0] > 0 for r in g3['memory'][d])
        G3[d] = dict(null_not_above=n_null_ok, memory_above=n_mem_ok,
                     null=[(r['acc_neural'], r['acc_behaviour'], r['ci']) for r in g3['null'][d]],
                     memory=[(r['acc_neural'], r['acc_behaviour'], r['ci']) for r in g3['memory'][d]])
    G3['pass'] = bool(all(G3[d]['null_not_above'] >= 4 and G3[d]['memory_above'] >= 4 for d in ('OUT', 'IN')))
    G4 = dict(seeds=[])
    rem = [0, 0]; keep = [0, 0]
    for seed in SEEDS:
        s = synth_behaviour_session(seed, G4_KINDS)
        tab = M.epoch_tables(s, 0)
        kind = s['truth']['kind']
        rr = repetition_removal(tab, np.arange(len(kind)), seed=seed)
        kept = np.array(rr['kept_mask'])
        beh = np.isin(kind, ('approach', 'armspeed'))
        rem[0] += int(beh.sum()); rem[1] += int((~kept[beh]).sum())
        keep[0] += int((kind == 'repeat').sum()); keep[1] += int(kept[kind == 'repeat'].sum())
        G4['seeds'].append(dict(seed=seed, removed_behaviour=int((~kept[beh]).sum()), n_behaviour=int(beh.sum()),
                                kept_repeat=int(kept[kind == 'repeat'].sum()), n_repeat=int((kind == 'repeat').sum()),
                                before=rr['before'], after=rr['after'],
                                geometric=geometric_baseline(tab, np.arange(len(kind)))))
    G4.update(removed_frac=rem[1] / rem[0], kept_frac=keep[1] / keep[0],
              after_above_null=sum(sd['after'] is not None and sd['after']['p'] < 0.05 for sd in G4['seeds']))
    G4['pass'] = bool(G4['removed_frac'] >= 0.8 and G4['kept_frac'] >= 0.8 and G4['after_above_null'] == len(SEEDS))
    return dict(G1=G1, G2=G2, G3=G3, G4=G4, per_seed=per_seed, all_pass=bool(G1['pass'] and G2['pass'] and G3['pass'] and G4['pass']),
                choices=dict(seeds=SEEDS, n_perm=n_perm, G12_kinds=G12_KINDS, G3_null_kinds=G3_NULL_KINDS, G4_kinds=G4_KINDS,
                             G3_rule='both directions; null: lower bound <= 0; memory: lower bound > 0',
                             G4_rule='after-removal repetition p < 0.05 in all 5 seeds'))


def animal(npz, n_perm=N_PERM) -> dict:
    from project7_retention.analysis.regions.run import load, EPOCH_NAMES, REGIONS
    sess = load(npz)
    out = {}
    for k in range(len(sess['epoch_start'])):
        tab = M.epoch_tables(sess, k)
        ep = out.setdefault(EPOCH_NAMES[k], {})
        for reg in REGIONS:
            units = np.flatnonzero((sess['unit_region'] == reg) & (tab['n_spikes'] >= M.MIN_SPIKES))
            r = ep.setdefault(reg, dict(n_units=int(len(units))))
            for d in ('OUT', 'IN'):
                r[f'splitter_{d}'] = controlled_splitter(tab, units, d, n_perm=n_perm, seed=k)
                r[f'decoding_{d}'] = paired_decoding(tab, units, d, seed=k)
            rr = repetition_removal(tab, units, seed=k)
            rr['geometric_before'] = geometric_baseline(tab, units)
            rr['geometric_after'] = geometric_baseline(tab, units[np.array(rr['kept_mask'], bool)]) if rr['n_kept'] >= 2 else {}
            r['repetition'] = rr
            print(npz.stem, EPOCH_NAMES[k], reg, len(units), flush=True)
    return out


def apply_rule(res: dict) -> dict:
    """The registered reading rule over {rat: animal()}."""
    verdict = {}
    for reg in ('CA1', 'PFC'):
        for d in ('OUT', 'IN'):
            rats = {}
            for rat, eps in res.items():
                sps = [e[reg][f'splitter_{d}'] for e in eps.values() if e[reg][f'splitter_{d}'].get('fraction') is not None]
                decs = [e[reg][f'decoding_{d}'] for e in eps.values() if 'boot' in e[reg][f'decoding_{d}']]
                if not sps:
                    continue
                el = sum(s['eligible'] for s in sps)
                frac = sum(s['controlled'] for s in sps) / el if el else None
                null = np.sum([s['n_sig_null'] for s in sps], 0) / el if el else None
                r1 = bool(el and frac > np.percentile(null, 95))
                diffs = np.mean([np.array(x['boot']) for x in decs], 0) if decs else None
                point = float(np.mean([x['diff'] for x in decs])) if decs else None
                ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if decs else None
                r2 = bool(decs and ci[0] > 0)
                rats[rat] = dict(epochs=len(sps), eligible=el, fraction=frac,
                                 null_p95=float(np.percentile(null, 95)) if el else None, R1=r1,
                                 diff=point, ci=ci, R2=r2)
            n = len(rats)
            p1, p2 = sum(v['R1'] for v in rats.values()), sum(v['R2'] for v in rats.values())
            if n < 3:
                v = 'not enough rats'
            elif p1 >= 3 and p2 >= 3:
                v = 'trajectory coding beyond the measured behaviour'
            elif p1 >= 3 or p2 >= 3:
                v = 'not established (mixed)'
            else:
                v = 'no evidence beyond the measured behaviour'
            verdict[f'{reg}_{d}'] = dict(rats=rats, n_rats=n, R1_pass=p1, R2_pass=p2, verdict=v)
        rats = {}
        for rat, eps in res.items():
            ok = [e[reg]['repetition']['after']['p'] < 0.05 for e in eps.values() if e[reg]['repetition'].get('after')]
            if ok:
                rats[rat] = dict(epochs=len(ok), passed=int(sum(ok)), pass_=bool(sum(ok) >= len(ok) / 2))
        n_pass = sum(v['pass_'] for v in rats.values())
        verdict[f'{reg}_repetition'] = dict(rats=rats, n_pass=n_pass,
                                            verdict='repetition beyond speed and reward approach' if n_pass >= 3 else 'not established')
    return verdict


def main(argv=None):
    import argparse, json, os, time
    from pathlib import Path
    from project7_retention.analysis.regions.run import _json
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('gates', 'animals', 'rule'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='~/symm/data/dandi_000447/processed')
    ap.add_argument('--rats', nargs='*', default=None)
    ap.add_argument('--tag', default='')
    a = ap.parse_args(argv)
    out = Path(os.path.expanduser(a.out)); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.cmd == 'gates':
        g = gates()
        (out / 'gates.json').write_text(json.dumps(_json(g), indent=1))
        print(json.dumps(_json({k: g[k] for k in ('G1', 'G2', 'G4')}))[:3000], g['all_pass'])
    elif a.cmd == 'animals':
        g = json.loads((out / 'gates.json').read_text())
        if not g['all_pass']:
            raise SystemExit('a gate failed: the rule forbids reporting animal numbers as controlled')
        res = {}
        for npz in sorted(Path(os.path.expanduser(a.data)).glob('*.npz')):
            if a.rats and npz.stem not in a.rats:
                continue
            res[npz.stem] = animal(npz)
            (out / f'animals{a.tag}.json').write_text(json.dumps(_json(res)))
    else:
        res = {}
        for f in sorted(out.glob('animals*.json')):
            res.update(json.loads(f.read_text()))
        v = apply_rule(res)
        (out / 'verdict.json').write_text(json.dumps(_json(v), indent=1))
        print(json.dumps(_json({k: (x['verdict'], x.get('R1_pass'), x.get('R2_pass'), x.get('n_rats', x.get('n_pass'))) for k, x in v.items()})))
    (out / f'{a.cmd}{a.tag}.done').write_text(f'{time.time() - t0:.1f} s\n')


if __name__ == '__main__':
    main()
