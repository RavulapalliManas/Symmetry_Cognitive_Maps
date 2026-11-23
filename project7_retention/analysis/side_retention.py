#!/usr/bin/env python3
"""Retention of `side` in the paper's translated-room networks. No training.

The paper's estimator (stage2_retention.retention, called through analysis/retention.paper_retention)
is run unchanged; only its label changes from `room` to `side`, the latent of the exact oracle
(pomdp/layouts: A or B on room, door, corridor arm and junction cell; 'neither' on the rest of the
link). stage2_retention reads the label and the twin-paired cell of a step from its module function
`label_rooms` and the constant `SIZE`; `side_geometry` replaces both in this process, as
analysis/retention.use_side does for other room sides.

Same as the paper: the 8 networks, the training store, the path order (torch.randperm seeded by the
network seed, first --max-paths paths), 195 hidden states per path from one batched forward of 100
paths, at most --bin-quota eligible states per lag bin, path-held-out logistic regression
(GroupKFold(5) by path, training states balanced between A and B per twin-paired cell), the
memoryless floor F = mean(mem_logit, path_logit), rho = (R - F) / (B - F), the half-life
half_lag_net_logit (first lag where rho falls below 0.5; NaN when the first scored bin is below
0.5, inf when rho never falls below 0.5), R20 and R30 (rho on lags >= 20 and >= 31).

Changed, and fixed before the analysis:
  label     `side` (A = 0, B = 1) from world.latents['side']; the twin-paired cell is the cell's
            offset from the top-left room cell of its copy, (row - row0, col - col0), so a room cell
            keeps the paper's local cell and door, arm and junction cells get their own.
  eligible  a step on a `side` cell (room, door, arm, junction cell) whose current view equals the
            view of its twin state (for these cells this is stage2's "not informative"; checked),
            with oracle bound on `side` >= 0.99 (posterior probability of the true value) and
            lag >= 0 on the clock in use.
  B         max(P(A), P(B)) / (P(A) + P(B)) of the oracle posterior on `side`, the paper's formula.
  clock     the lag is read from the oracle result by key: `lag_discriminating` (secondary; steps
            since the last observation that tells twin states apart) and `lag_moved` (primary; KL
            rule at the oracle's first kl_eps). `lag_moved` is used only when the result holds
            `lag_moved_eps`.
  cells     'all' (every side cell; the definition above) and 'room' (room cells only: the paper's
            cells with the new bound and clock; an added decomposition, not the headline).

Checks run inside every network job, written to the per-network row:
  room_old              the paper's path, literally: stage2_retention.collect + paper_retention.
  collect_matches_old   this file's collector, given the paper's rule (room, stage2's informative
                        table and lags, batch_ceiling), returns stage2_retention.collect's eligible
                        set array for array (hidden states included).
  oracle_roomB_maxdiff  the oracle's room ceiling against batch_ceiling on the same steps.

Two splits, added 2026-11-18 after the first record. The rules and the reading of each outcome were
written here before the networks were scored. Both splits score held-out predictions (every state is
predicted by a decoder that did not see its path) with stage2_retention.score, so a bin is balanced
between A and B per cell, and F and B come from the same scored states.
  Count rule. A bin of one network is reported only with at least MIN_SPLIT = 200 scored states. A bin
    under the rule keeps its counts, has no rho, and does not enter the half-life interpolation. A
    median over networks is reported only when at least 6 of the 8 networks report the bin.
  Cell-type split (secondary clock, the set of all side cells). Question: why is the half-life
    longer on all side cells than on room cells? Decoder 'all' is the record's decoder (trained on
    every side cell); decoder 'room' uses the same folds and is trained on the room-cell states only.
    Each is scored against lag for room, door and arm steps apart.
      location  under decoder 'all', rho on door or arm steps exceeds rho on room steps by 0.1 or
                more in both lag bins 11-15 and 16-20 (median over networks), and the room-step
                half-life is within 1.0 step of the room-only record (median paired difference).
      decoder   the room-step half-life under decoder 'all' exceeds the room-only record by more than
                1.0 step. Both can hold; if neither holds the difference is not explained by them.
    Decoder 'room' on door and arm steps says whether the code of `side` read on room cells is the
    code on the door and arm: retention near decoder 'all' means one code, retention near 0 at
    short lags means a code specific to the cell type.
  Two-clock split (the primary-clock set of all side cells, the record's decoder). Question: is the
    long half-life on `lag_moved` produced by steps with a recent distinguishing view? rho in a
    two-way table, `lag_moved` bins (rows) by `lag_discriminating` bins (columns), TWO_BINS for both.
      row effect     per `lag_moved` row with 2 or more reported cells: rho at the smallest
                     `lag_discriminating` bin minus rho at the largest.
      column effect  per `lag_discriminating` column below lag 11 (the columns 1-5 and 6-10): rho
                     at the smallest `lag_moved` bin minus rho at the largest. `lag_moved` is never
                     below `lag_discriminating`, so a column at a long lag starts decayed under
                     either reading and shows no contrast. The first version took every column and
                     returned 'mixed' for a synthetic code that decays with `lag_moved` alone
                     (median column effect 0.144); it was changed on that test, before any network
                     was scored by the split.
      refresh effect       median row effect >= 0.2 and |median column effect| < 0.1: retention
                           follows the time since the last distinguishing view.
      not a refresh effect median column effect >= 0.2 and |median row effect| < 0.1.
      mixed                anything else.
    Two half-lives from the same predictions: against `lag_moved` on the steps where
    `lag_discriminating` equals `lag_moved` (no later distinguishing view), and against
    `lag_discriminating` on the other steps. A refresh effect predicts values near the
    secondary-clock half-life (16.7 steps); no refresh effect predicts the first near the
    primary-clock half-life (32.6 steps). The midpoint is 24.6 steps.

Stages (usage: side_retention.py STAGE --out DIR ...; no stage overwrites a file):
  paths      oracle on every path of the store -> DIR/oracle_store_paths.npz and .json
  network    one checkpoint -> DIR/parts/s<seed>_{summary,curves,celltype,twoclock}.csv and
             _provenance.json
  aggregate  DIR/side_retention_{per_network,curves,celltype_split,twoclock_split}.csv, DIR/manifest.json
  all        paths, then one `network` process per checkpoint in turn, then aggregate

Peak memory, stated before the run. One checkpoint per process, 4 threads.
  hidden states of one forward batch: 100 paths x 200 steps x 500 units x 4 B = 40 MB.
  eligible sets: at most 17 bins x 3,000 states x (500 + 152) x 4 B = 133 MB per set; 4 side sets
    and the regression set are alive together: 665 MB if every bin fills (the paper's set holds
    about 21,500 states, 56 MB).
  one retention call: null codes 51,000 x (152 + 5 x 168) x 4 B = 202 MB; two StandardScaler
    float64 copies of a fold, 2 x 40,800 x 500 x 8 B = 326 MB; torch and sklearn baseline 340 MB.
  oracle record of the store: 10,000 x 195 x (8 + 16 + 8 + 2 x 2 + 2) B = 74 MB.
  `paths` stage: views of one chunk 500 x 195 x 147 x 8 B = 115 MB, beliefs 500 x 400 x 8 B x 12.
  the splits add predictions (8 int arrays of 51,000) and, for decoder 'room', the null codes and
    scaler copies of one retention call again; they run after that call has freed its own.
  Bound: 1.75 GB if every bin of every set fills; the measured peak is written per network
    (1.35 to 1.57 GB in the first record).
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project5_symmetry.analysis import stage2_retention as s2  # noqa: E402
from project7_retention import provenance, worlds  # noqa: E402
from project7_retention.analysis.retention import paper_retention  # noqa: E402
from project7_retention.policies import RandomWalk  # noqa: E402
from project7_retention.pomdp import layouts, oracle  # noqa: E402

MODE, SIDE = 'translation', 6
WIDTH = SIDE + 1 + worlds.ARM              # columns of one copy: room, door, arm with the junction cell
CLOCKS = ('lag_discriminating', 'lag_moved')   # secondary, primary; read from the oracle result by key
CELLS = ('all', 'room')
CELL_TYPES = ('room', 'door', 'arm', 'junction')
BOUND_MIN = 0.99
LOWS = np.array([lo for lo, _ in s2.BINS])
FIELDS = ('H', 'x', 'pos', 'lag', 'tid', 'B', 'step', 'ctype', 'bound', 'event_side')
MIN_SPLIT = 200                            # scored states a bin needs before a split reports its rho
TWO_BINS = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100), (101, 10 ** 6))
MIN_NETWORKS = 6                           # networks that must report a bin before a median is reported
EFFECT_MIN, EFFECT_FLAT = 0.2, 0.1         # thresholds of the two-clock verdict
COLUMN_BELOW = 11                          # the column effect uses lag_discriminating columns below this lag


# ---------------------------------------------------------------- the label
def make_world():
    return layouts.make('rooms', mode=MODE, side=SIDE)


def side_tables(world) -> dict:
    """Per Markov state of the oracle world: label (0 = A, 1 = B, -1 = neither), twin (the state of
    the same `base` class, -1 for a singleton), silent (the view equals the twin's view), ctype
    (index in CELL_TYPES, -1 off the side cells), loc (row and column offset inside the copy).
    Per cell (col, row): the same label and loc, and sid[col, row, heading], the state index."""
    lat = world.latents['side']
    if tuple(lat.values) != ('A', 'B', 'neither'):
        raise ValueError(f'unexpected values of side: {lat.values}')
    N = world.N
    col, row, hdg = (world.pose[:, i].astype(int) for i in range(3))
    label = np.where(lat.label < 2, lat.label, -1).astype(int)
    twin = np.full(N, -1)
    order = np.argsort(lat.base, kind='stable')
    for g in np.split(order, np.flatnonzero(np.diff(lat.base[order])) + 1):
        if len(g) == 2:
            twin[g[0]], twin[g[1]] = g[1], g[0]
        elif len(g) != 1:
            raise ValueError('a class of side holds more than two states')
    on = label >= 0
    if not np.array_equal(twin >= 0, on) or not np.array_equal(label[twin[on]], 1 - label[on]):
        raise ValueError('side: the labelled states are not exactly the twin pairs')
    mean = world.channels['vision'].mean()
    silent = on & (mean == mean[np.where(on, twin, 0)]).all(1)
    g = worlds.geometry(world.params['side'])
    room = world.latents['room'].label < 2
    ctype = np.full(N, -1)
    ctype[on & room] = 0
    ctype[on & ~room & (col == g['door_a'][1])] = 1
    ctype[on & (col > g['door_a'][1]) & (col < g['junction'])] = 2
    ctype[on & (col == g['junction'])] = 3
    if (ctype[on] < 0).any() or (ctype[on & room] != 0).any():
        raise ValueError('a side cell has no cell type')
    loc = np.stack([row - np.where(label == 1, g['b0'][0], g['a0'][0]), col - g['a0'][1]], 1)
    loc[~on] = -1
    if on.any() and (loc[on].min() < 0 or loc[on, 1].max() >= WIDTH
                     or not np.array_equal(loc[on], loc[twin[on]])):
        raise ValueError('twin states do not share a local cell')
    shape = (col.max() + 1, row.max() + 1)
    sid = np.full(shape + (4,), -1)
    sid[col, row, hdg] = np.arange(N)
    cell_label, cell_loc = np.full(shape, -1), np.full(shape + (2,), -1)
    cell_label[col, row], cell_loc[col, row] = label, loc
    return dict(label=label, twin=twin, silent=silent, ctype=ctype, loc=loc, sid=sid,
                cell_label=cell_label, cell_loc=cell_loc)


def label_fn(tab):
    """stage2's label_rooms contract, pos = (col, row): (label in {-1, 0, 1}, local (i, j))."""
    def label_rooms(pos, mode=MODE):
        p = np.asarray(pos).astype(int)
        return tab['cell_label'][p[:, 0], p[:, 1]], tab['cell_loc'][p[:, 0], p[:, 1]]
    return label_rooms


@contextmanager
def side_geometry(tab):
    """stage2_retention with `side` as its label: label_rooms and SIZE replaced, then restored."""
    saved = s2.label_rooms, s2.SIZE, s2.TAIL
    s2.label_rooms, s2.SIZE = label_fn(tab), WIDTH
    try:
        yield
    finally:
        s2.label_rooms, s2.SIZE, s2.TAIL = saved


# ---------------------------------------------------------------- eligibility and the estimator
def eligible(tab, S, bound, lag, cells='all'):
    """Steps on a side cell, silent, knowable (bound >= 0.99), with an event behind them (lag >= 0)."""
    m = (tab['label'][S] >= 0) & tab['silent'][S] & (bound >= BOUND_MIN) & (lag >= 0)
    return m & (tab['ctype'][S] == 0) if cells == 'room' else m


def take(mask, lag, filled, quota):
    """Steps of one path that enter the set: in step order, until the lag bin holds `quota`
    (stage2_retention.collect's rule). `filled` is updated in place."""
    keep = []
    for i in np.flatnonzero(mask):
        b = np.searchsorted(LOWS, lag[i], side='right') - 1
        if filled[b] < quota:
            filled[b] += 1
            keep.append(i)
    return np.asarray(keep, int)


def ceiling(post):
    """The paper's B from a posterior over (A, B, neither): max(P(A), P(B)) / (P(A) + P(B))."""
    ab = post[..., 0] + post[..., 1]
    return np.where(ab > 0, np.maximum(post[..., 0], post[..., 1]) / np.where(ab > 0, ab, 1), np.nan)


def path_fields(tab, S, pose, bound, B, lag, keep, tid, lags=None):
    """Everything but the hidden state and the input for the kept steps of one path. event_side
    is the side label at the step of the clock's last event (-1: on the rest of the link).
    lags (clock name -> lag per step) adds every clock's lag under its own name."""
    lab = tab['label'][S]
    f = dict(pos=pose[S[keep], :2].astype(int), lag=lag[keep], tid=np.full(len(keep), tid),
             B=B[keep], step=keep, ctype=tab['ctype'][S[keep]], bound=bound[keep],
             event_side=lab[keep - lag[keep]])
    return f | {c: v[keep] for c, v in (lags or {}).items()}


def side_retention(e, tab, seed, codes, cache=None):
    """rows, summ of the paper's estimator on the set `e` with `side` as the label, R30 added as
    analysis/retention.main adds it, and the eligible counts by cell type per bin and in total."""
    with side_geometry(tab):
        rows, summ = paper_retention(e, seed, codes, cache)
        s2.TAIL = 31
        _, s31 = paper_retention(e, seed, codes, cache)
    for name in codes:
        summ[f'rho_tail31_{name}'] = s31.get(f'rho_tail_{name}', np.nan)
    lab = tab['cell_label'][e['pos'][:, 0], e['pos'][:, 1]]
    summ |= dict(n_tail31=s31.get('n_tail', 0), n_elig_A=int((lab == 0).sum()), n_elig_B=int((lab == 1).sum()),
                 n_elig_lag_ge20=int((e['lag'] >= 20).sum()), n_elig_lag_gt30=int((e['lag'] > 30).sum()))
    for k, name in enumerate(CELL_TYPES):
        summ[f'n_elig_{name}'] = int((e['ctype'] == k).sum())
    for r in rows:
        sel = (e['lag'] >= r['lo']) & (e['lag'] <= r['hi'])
        r['n_elig'] = int(sel.sum())
        for k, name in enumerate(CELL_TYPES):
            r[f'n_elig_{name}'] = int((sel & (e['ctype'] == k)).sum())
    return rows, summ


# ---------------------------------------------------------------- the two splits
def predictions_trained_on(codes, room, cells, tid, eligible, train, seed):
    """stage2_retention.path_predictions with one change: a fold trains on its training states
    where `train` is set, and still predicts every state of its held-out paths. With `train` all
    True it returns stage2's predictions exactly (tested)."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    ix = np.flatnonzero(eligible)
    pred = {name: np.full(len(room), -1) for name in codes}
    for tr, te in GroupKFold(n_splits=5).split(ix, groups=tid[ix]):
        tr, te = ix[tr], ix[te]
        tr = tr[train[tr]]
        tr = tr[s2.balanced(room[tr], cells[tr], rng)]
        for name, (X, make) in codes.items():
            sc = StandardScaler().fit(X[tr])
            pred[name][te] = make().fit(sc.transform(X[tr]), room[tr]).predict(sc.transform(X[te]))
        del sc
    return pred


def held_out_predictions(e, tab, seed, X, cache=None, train=None):
    """(pred, label, cells) for the set `e`: path-held-out predictions of the logistic decoder on
    the code X ('net_logit') and of the null codes. train None is the estimator's own call,
    stage2_retention.predict (same folds, same balanced draws, null codes from `cache` when the
    retention call wrote them). train (bool per state) restricts the training states of each fold."""
    label, loc = label_fn(tab)(e['pos'])
    cells = loc[:, 0] * WIDTH + loc[:, 1]
    code = {'net_logit': (X, s2.logit)}
    if train is None:
        pred = s2.predict(lambda: s2.null_codes(e, seed), code, label, cells, e['tid'], label >= 0, seed,
                          f'{cache}_elig.npz' if cache else None)
    else:
        pred = predictions_trained_on(code | s2.null_codes(e, seed), label, cells, e['tid'], label >= 0, train, seed)
    return pred, label, cells


def split_curve(pred, e, label, cells, subset, lag, bins, rng):
    """rho against `lag` on the states of `subset`, one row per bin: stage2_retention.score on the
    bin (accuracy on a subset balanced between A and B per cell), F and B from the scored states.
    rho is NaN under the count rule (n_scored < MIN_SPLIT); the counts are kept."""
    rows = []
    for lo, hi in bins:
        sel = subset & (lag >= lo) & (lag <= hi)
        acc, n, ix = s2.score(pred, label, cells, sel, rng)
        row = dict(lo=lo, hi=hi, n_elig=int(sel.sum()), n_scored=int(n), reported=bool(n >= MIN_SPLIT),
                   lag_mean=np.nan, R=np.nan, F=np.nan, B=np.nan, rho=np.nan)
        if n:
            acc = s2.merge_path(acc)
            F, B = 0.5 * (acc['mem_logit'] + acc['path_logit']), float(np.mean(e['B'][ix]))
            row |= dict(lag_mean=float(lag[ix].mean()), R=acc['net_logit'], F=F, B=B)
            if row['reported'] and B > F:
                row['rho'] = (acc['net_logit'] - F) / (B - F)
        rows.append(row)
    return rows


def split_half(rows):
    """(half-life, largest reported lag) of a split curve: stage2_retention.half_lag on the reported
    bins. inf with a small largest lag means the curve ends before it falls below 0.5."""
    r = [x for x in rows if x['reported'] and np.isfinite(x['rho'])]
    return s2.half_lag([x['lag_mean'] for x in r], [x['rho'] for x in r]), max((x['lag_mean'] for x in r), default=np.nan)


def pooled_matches(pred, e, label, cells, rows, seed):
    """True when `pred`, scored as stage2_retention.retention scores (same generator, same bin
    order), gives the accuracy and the count of every row of the retention call: the split scores
    the predictions behind the record."""
    rng = np.random.default_rng(seed + 11)
    for r in rows:
        acc, n, _ = s2.score(pred, label, cells, (e['lag'] >= r['lo']) & (e['lag'] <= r['hi']), rng)
        if n != r['n_scored'] or (n and acc['net_logit'] != r['net_logit']):
            return False
    return True


def celltype_split(e, tab, seed, X, cache=None):
    """Rows of the cell-type split on the set `e` (all side cells), and decoder 'all''s predictions
    with the label and the cells (for pooled_matches). Decoder 'all' is the record's; decoder
    'room' is trained on the room-cell states of the same folds."""
    pred_all, label, cells = held_out_predictions(e, tab, seed, X, cache)
    pred_room, _, _ = held_out_predictions(e, tab, seed, X, train=e['ctype'] == 0)
    rows = []
    for decoder, pred in (('all', pred_all), ('room', pred_room)):
        for k, ct in enumerate(CELL_TYPES[:3]):      # no junction-cell state is silent
            rng = np.random.default_rng(seed + 19)
            rows += [dict(decoder=decoder, ctype=ct) | r
                     for r in split_curve(pred, e, label, cells, e['ctype'] == k, e['lag'], s2.BINS, rng)]
    return rows, (pred_all, label, cells)


def twoclock_split(e, tab, seed, X, cache=None):
    """Rows of the two-clock split on the primary-clock set `e` (it holds both lags), and the
    predictions. kind 'table': one row per (`lag_moved` bin, `lag_discriminating` bin), lm_lo and
    lm_hi the row, lo and hi the column. kind 'no_later_view': rho against `lag_moved` where the two
    lags are equal. kind 'later_view': rho against `lag_discriminating` where they differ."""
    pred, label, cells = held_out_predictions(e, tab, seed, X, cache)
    lm, ld = e['lag_moved'], e['lag_discriminating']
    rows, rng = [], np.random.default_rng(seed + 23)
    for mlo, mhi in TWO_BINS:
        rows += [dict(kind='table', lm_lo=mlo, lm_hi=mhi) | r
                 for r in split_curve(pred, e, label, cells, (lm >= mlo) & (lm <= mhi), ld, TWO_BINS, rng)]
    blank = dict(lm_lo=np.nan, lm_hi=np.nan)
    rows += [dict(kind='no_later_view') | blank | r
             for r in split_curve(pred, e, label, cells, ld == lm, lm, s2.BINS, np.random.default_rng(seed + 29))]
    rows += [dict(kind='later_view') | blank | r
             for r in split_curve(pred, e, label, cells, ld != lm, ld, s2.BINS, np.random.default_rng(seed + 31))]
    return rows, (pred, label, cells)


def clock_verdict(table, min_networks=MIN_NETWORKS):
    """The pre-stated reading of the two-way table (module docstring). table: DataFrame of the
    'table' rows of one or more networks with seed, lm_lo, lo, rho. Returns the median rho per
    cell (cells reported by at least `min_networks` networks), the row and column effects, their
    medians and the verdict."""
    t = table[np.isfinite(table['rho'])]
    g = t.groupby(['lm_lo', 'lo'])['rho'].agg(['median', 'count']).reset_index()
    g = g[g['count'] >= min_networks]
    med = g.pivot(index='lm_lo', columns='lo', values='median')
    rows = {int(i): float(r.dropna().iloc[0] - r.dropna().iloc[-1]) for i, r in med.iterrows() if r.notna().sum() >= 2}
    cols = {int(j): float(c.dropna().iloc[0] - c.dropna().iloc[-1]) for j, c in med.items()
            if c.notna().sum() >= 2 and j < COLUMN_BELOW}
    a_d = float(np.median(list(rows.values()))) if rows else np.nan
    a_m = float(np.median(list(cols.values()))) if cols else np.nan
    if a_d >= EFFECT_MIN and abs(a_m) < EFFECT_FLAT:
        verdict = 'refresh effect: retention follows lag_discriminating'
    elif a_m >= EFFECT_MIN and abs(a_d) < EFFECT_FLAT:
        verdict = 'not a refresh effect: retention follows lag_moved'
    else:
        verdict = 'mixed'
    return dict(median=med, row_effects=rows, column_effects=cols, median_row_effect=a_d,
                median_column_effect=a_m, verdict=verdict)


# ---------------------------------------------------------------- stage: oracle on the store
def store_path(ds, j, tab, T):
    """State index per step (T,), the stored views (T, D) and the speed bits (T - 1,) of path j."""
    obs, act, pos, hd = ds[int(j)]
    p, h = pos.numpy().astype(int)[:T], hd.numpy().astype(int)[:T]
    S = tab['sid'][p[:, 0], p[:, 1], h]
    if (S < 0).any():
        raise SystemExit(f'path {j}: a stored pose is not a state of the oracle world')
    return S, obs.numpy()[:T], act.numpy()[:T - 1, 0].astype(np.int64)


def stage_paths(a):
    """Oracle record of every store path: steps 0..T-1 with T = (number of actions) - 5, the steps
    stage2_retention.collect reads. The observations are the oracle world's own table rows at the
    stored states (the stored views are checked against them), the heading symbol and the stored
    speed bit."""
    out = Path(a.out)
    npz, meta_file = out / 'oracle_store_paths.npz', out / 'oracle_store_paths.json'
    for f in (npz, meta_file):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    out.mkdir(parents=True, exist_ok=True)
    world = make_world()
    tab = side_tables(world)
    vis, hd = world.channels['vision'], world.channels['hd']
    if vis.sigma != 0 or not np.all((hd.P == 0) | (hd.P == 1)):
        raise ValueError('the paper world has noise-free vision and heading')
    mean, view32, symbol = vis.mean(), vis.mean().astype(np.float32), hd.P.argmax(1)
    ds = s2.LazyTrajectoryDataset(a.store)
    n, T = len(ds), ds[0][1].shape[0] - 5
    probs = RandomWalk().p[:world.A]
    rec = dict(state=np.empty((n, T), np.int16), bound=np.empty((n, T)), post_ab=np.empty((n, T, 2)),
               room_B=np.empty((n, T)))
    clocks, t0 = None, time.time()
    for lo in range(0, n, a.chunk):
        ids = range(lo, min(lo + a.chunk, n))
        S, speed = [], []
        for j in ids:
            s, views, sp = store_path(ds, j, tab, T)
            if not np.array_equal(views, view32[s]):
                raise SystemExit(f'path {j}: stored views differ from the oracle world table')
            S.append(s); speed.append(sp)
        S = np.array(S)
        res = oracle.run(world, probs, S, dict(vision=mean[S], hd=symbol[S], speed=np.array(speed)),
                         latents=['side', 'room'], ks=(1,), chunk=a.chunk)
        r = res['side']
        if clocks is None:
            clocks = [c for c in CLOCKS if c in r and (c != 'lag_moved' or 'lag_moved_eps' in r)]
            kl_eps = [float(x) for x in r['kl_eps']] if 'kl_eps' in r else None
            rec |= {c: np.empty((n, T), np.int16) for c in clocks}
        sl = slice(lo, lo + len(S))
        rec['state'][sl], rec['bound'][sl], rec['post_ab'][sl] = S, r['bound'], r['post'][..., :2]
        rec['room_B'][sl] = ceiling(res['room']['post'])
        for c in clocks:
            rec[c][sl] = r[c]
        del res, r, S
    with open(npz, 'xb') as f:
        np.savez_compressed(f, **rec)
    meta = dict(store=str(a.store), n_paths=n, steps=T, clocks=clocks, clocks_wanted=list(CLOCKS),
                kl_eps=kl_eps, world=world.name, spec_hash=world.spec_hash(), params=world.params,
                policy_probs=probs.tolist(), seconds=round(time.time() - t0, 1),
                sha256=hashlib.sha256(npz.read_bytes()).hexdigest(), manifest=provenance.manifest(vars(a)))
    with open(meta_file, 'x') as f:
        json.dump(meta, f, indent=1, default=str)
    print(f'oracle record: {n} paths x {T} steps, clocks {clocks}, kl_eps {kl_eps}, {meta["seconds"]} s', flush=True)


# ---------------------------------------------------------------- stage: one network
def collect_side(model, ds, seed, max_paths, quota, tab, pose, rec, clocks, old):
    """One pass over the paths in stage2_retention.collect's order and batches (so the hidden
    states are the same numbers), filling every eligible set. `old` = (world tables, room labels,
    informative table) adds the set 'room_old' under the paper's own rule, for the regression check.
    Returns sets, n_cand (eligible steps before the quota, by set and cell type), n_no_event
    (side, silent, knowable steps with lag < 0, by set), roomB_maxdiff."""
    import torch
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(ds), generator=g)[:max_paths]
    Ta = ds[0][1].shape[0]
    T = Ta - model.k
    names = [f'{c}:{cells}' for c in clocks for cells in CELLS]
    sets = {name: {k: [] for k in FIELDS + tuple(clocks)} for name in names}
    sets['room_old'] = {k: [] for k in FIELDS}
    filled = {name: np.zeros(len(s2.BINS), int) for name in sets}
    n_cand = {name: np.zeros(len(CELL_TYPES), int) for name in names}
    n_no_event = dict.fromkeys(names, 0)
    world_old, yroom, informative = old
    Bold, maxdiff = {}, 0.0
    with torch.no_grad():
        for pos_i in range(0, len(order), 100):
            ids = [int(j) for j in order[pos_i:pos_i + 100]]
            items = [ds[j] for j in ids]
            O = torch.stack([it[0][:Ta] for it in items]); A = torch.stack([it[1] for it in items])
            H = model._forward_main_trajectory(O, A)[:, :Ta - model.k].numpy()
            if pos_i % 500 == 0:
                Bold = s2.batch_ceiling(world_old, yroom, ds, order[pos_i:pos_i + 500], T)
            for (obs, act, pos, hd), h, j in zip(items, H, ids):
                p, hdn = pos.numpy().astype(int), hd.numpy().astype(int)
                S = tab['sid'][p[:T, 0], p[:T, 1], hdn[:T]]
                if not np.array_equal(S, rec['state'][j]):
                    raise SystemExit(f'path {j}: states differ from the oracle record')
                x = np.concatenate([obs.numpy()[:T], act.numpy()[:T]], 1)
                bound, B = rec['bound'][j], ceiling(rec['post_ab'][j])
                lags = {c: rec[c][j].astype(int) for c in clocks}
                for name in names:
                    c, cells = name.split(':')
                    lag = lags[c]
                    m = eligible(tab, S, bound, lag, cells)
                    n_cand[name] += np.bincount(tab['ctype'][S[m]], minlength=len(CELL_TYPES))
                    n_no_event[name] += int((eligible(tab, S, bound, np.zeros(T, int), cells) & (lag < 0)).sum())
                    keep = take(m, lag, filled[name], quota)
                    f = path_fields(tab, S, pose, bound, B, lag, keep, j, lags) | dict(H=h[keep], x=x[keep])
                    for k in sets[name]:
                        sets[name][k].append(f[k])
                # the paper's rule, as stage2_retention.collect writes it
                inf = np.array([informative[(int(rc[1]), int(rc[0]), int(hh))] for rc, hh in zip(p, hdn)])
                lg = s2.lags(inf)[:T]
                room, _ = s2.label_rooms(p[:T], MODE)
                Bp = Bold[j][:T]
                inroom = room >= 0
                maxdiff = max(maxdiff, float(np.abs(rec['room_B'][j][inroom] - Bp[inroom]).max(initial=0.0)))
                keep = take(inroom & ~inf[:T] & (lg >= 0) & (Bp >= BOUND_MIN), lg, filled['room_old'], quota)
                f = dict(H=h[keep], x=x[keep], pos=p[:T][keep], lag=lg[keep], tid=np.full(len(keep), j),
                         B=Bp[keep], step=keep, ctype=np.zeros(len(keep), int), bound=Bp[keep],
                         event_side=room[keep])
                for k in FIELDS:
                    sets['room_old'][k].append(f[k])
    sets = {name: {k: np.concatenate(v, 0) for k, v in d.items()} for name, d in sets.items()}
    return sets, n_cand, n_no_event, maxdiff


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def stage_network(a):
    import sklearn
    import torch
    from project5_symmetry.analysis import ceiling_exact as ce
    torch.set_num_threads(min(4, a.threads))
    sklearn.set_config(working_memory=256)
    out = Path(a.out)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    meta = ck['meta']
    assert meta['mode'] == MODE and float(meta.get('tint', 0.0)) == 0.0, meta
    seed = int(meta['seed'])
    files = {k: out / 'parts' / f's{seed}_{k}'
             for k in ('summary.csv', 'curves.csv', 'celltype.csv', 'twoclock.csv', 'provenance.json')}
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    (out / 'parts' / 'cache').mkdir(parents=True, exist_ok=True)
    cache = str(out / 'parts' / 'cache' / f's{seed}')
    rec_meta = json.loads((out / 'oracle_store_paths.json').read_text())
    rec = dict(np.load(out / 'oracle_store_paths.npz'))
    clocks = rec_meta['clocks']
    world = make_world()
    if world.spec_hash() != rec_meta['spec_hash']:
        raise SystemExit('the oracle world changed since the oracle record was written')
    tab = side_tables(world)
    world_old = ce.build_world(ce.make_world_env(MODE))
    yroom = ce.room_label(world_old)
    views, informative = s2.render_table(MODE, 0.0)
    old_inf = np.array([informative[(int(r), int(c), int(h))] for c, r, h in world.pose])
    on = tab['label'] >= 0
    if not np.array_equal(old_inf[on], ~tab['silent'][on]):
        raise SystemExit("on the side cells, stage2's informative table is not 'the view differs from the twin view'")
    ds = s2.LazyTrajectoryDataset(a.store)
    model = s2.model_from_checkpoint(ck, torch.device('cpu'))

    # 1. the paper's path, unchanged
    e_old = s2.collect(model, ds, 1, a.bin_quota, a.max_paths, seed, MODE, views, informative, 0.0,
                       (world_old, yroom))['elig']
    code = lambda e: {'net_logit': (e['H'], s2.logit)}  # noqa: E731
    rows, summ = paper_retention(e_old, seed, code(e_old), cache + '_room_old')
    s2.TAIL = 31
    _, s31 = paper_retention(e_old, seed, code(e_old), cache + '_room_old')
    s2.TAIL = 20
    ident = dict(seed=seed, checkpoint=str(a.checkpoint), step=ck['step'])
    celltype, twoclock = [], []        # stay empty when the oracle record holds one clock only
    curves = [ident | dict(label='room', clock='stage2_lags', cells='room', path='old') | r for r in rows]
    row = ident | dict(half_room_old=summ['half_lag_net_logit'], rho20_room_old=summ['rho_tail_net_logit'],
                       rho31_room_old=s31.get('rho_tail_net_logit', np.nan), n_elig_room_old=summ['n_elig'],
                       n_tail20_room_old=summ['n_tail'], n_tail31_room_old=s31.get('n_tail', 0),
                       min_lag_room_old=summ['min_room_lag'], n_paths_room_old=summ['n_elig_paths'])

    # 2. side
    sets, n_cand, n_no_event, maxdiff = collect_side(model, ds, seed, a.max_paths, a.bin_quota, tab, world.pose,
                                                    rec, clocks, (world_old, yroom, informative))
    del model
    reg = sets.pop('room_old')
    row |= dict(collect_matches_old=bool(all(np.array_equal(reg[k], e_old[k]) for k in ('H', 'x', 'pos', 'lag', 'tid', 'B'))),
                oracle_roomB_maxdiff=maxdiff, clocks=';'.join(clocks), kl_eps=rec_meta['kl_eps'][0] if rec_meta['kl_eps'] else '')
    del reg, e_old, rec
    for name in list(sets):
        e = sets.pop(name)
        clock, cells = name.split(':')
        tag = f'{clock.removeprefix("lag_")}_{"roomonly" if cells == "room" else cells}'
        rows, summ = side_retention(e, tab, seed, code(e), f'{cache}_{tag}')
        curves += [ident | dict(label='side', clock=clock, cells=cells, path='new') | r for r in rows]
        ev = e['event_side']
        lab = tab['cell_label'][e['pos'][:, 0], e['pos'][:, 1]]
        row |= {f'half_side_{tag}': summ['half_lag_net_logit'], f'rho20_side_{tag}': summ['rho_tail_net_logit'],
                f'rho31_side_{tag}': summ['rho_tail31_net_logit'], f'n_elig_side_{tag}': summ['n_elig'],
                f'n_tail20_side_{tag}': summ['n_tail'], f'n_tail31_side_{tag}': summ['n_tail31'],
                f'tail20_R_side_{tag}': summ['tail_net_logit'], f'tail20_F_side_{tag}': summ['F_tail'],
                f'min_lag_side_{tag}': summ['min_room_lag'], f'n_paths_side_{tag}': summ['n_elig_paths'],
                f'tau_m_side_{tag}': summ['tau_m_net_logit'], f'fit_status_side_{tag}': summ['fit_status_net_logit'],
                f'bound_min_side_{tag}': float(e['bound'].min()), f'n_no_event_side_{tag}': n_no_event[name],
                f'n_event_same_side_{tag}': int((ev == lab).sum()),
                f'n_event_other_side_{tag}': int(((ev >= 0) & (ev != lab)).sum()),
                f'n_event_link_side_{tag}': int((ev < 0).sum())}
        for k, ct in enumerate(CELL_TYPES):
            row[f'n_elig_side_{tag}_{ct}'] = summ[f'n_elig_{ct}']
            row[f'n_cand_side_{tag}_{ct}'] = int(n_cand[name][k])
        # 3. the two splits, on the sets of all side cells, with the predictions behind `rows`
        if name == 'lag_discriminating:all':
            split, (pred, label, cellid) = celltype_split(e, tab, seed, e['H'], f'{cache}_{tag}')
            row['celltype_scores_record_predictions'] = pooled_matches(pred, e, label, cellid, rows, seed)
            celltype = [ident | r for r in split]
            for decoder in ('all', 'room'):
                for ct in CELL_TYPES[:3]:
                    half, last = split_half([r for r in split if r['decoder'] == decoder and r['ctype'] == ct])
                    row |= {f'half_celltype_{decoder}_{ct}': half, f'last_lag_celltype_{decoder}_{ct}': last}
            del pred, split
        if name == 'lag_moved:all' and 'lag_discriminating' in e:
            split, (pred, label, cellid) = twoclock_split(e, tab, seed, e['H'], f'{cache}_{tag}')
            row['twoclock_scores_record_predictions'] = pooled_matches(pred, e, label, cellid, rows, seed)
            twoclock = [ident | r for r in split]
            for kind in ('no_later_view', 'later_view'):
                half, last = split_half([r for r in split if r['kind'] == kind])
                row |= {f'half_twoclock_{kind}': half, f'last_lag_twoclock_{kind}': last}
            row |= dict(n_twoclock_no_later_view=int((e['lag_discriminating'] == e['lag_moved']).sum()),
                        n_twoclock_later_view=int((e['lag_discriminating'] != e['lag_moved']).sum()))
            del pred, split
        del e
    row |= dict(n_paths_read=a.max_paths, bin_quota=a.bin_quota, min_split=MIN_SPLIT,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    _write(files['curves.csv'], curves)
    _write(files['celltype.csv'], celltype)
    _write(files['twoclock.csv'], twoclock)
    _write(files['summary.csv'], [row])
    with open(files['provenance.json'], 'x') as f:
        json.dump(provenance.manifest(vars(a)) | dict(script_sha256=_sha(__file__)), f, indent=1, default=str)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


# ---------------------------------------------------------------- stage: aggregate
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def store_digest(store):
    """sha256 over the sorted file names and the bytes of every path file of the store."""
    h = hashlib.sha256()
    files = sorted(Path(store).glob('*.npz'))
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes())
    return dict(path=str(store), n_files=len(files), sha256=h.hexdigest())


def stage_aggregate(a):
    import pandas as pd
    out = Path(a.out)
    files = dict(net=out / 'side_retention_per_network.csv', curves=out / 'side_retention_curves.csv',
                 celltype=out / 'side_retention_celltype_split.csv', twoclock=out / 'side_retention_twoclock_split.csv',
                 manifest=out / 'manifest.json')
    for f in files.values():
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    parts = sorted((out / 'parts').glob('s*_summary.csv'))
    read = lambda kind: pd.concat([pd.read_csv(f) for f in sorted((out / 'parts').glob(f's*_{kind}.csv'))],  # noqa: E731
                                  ignore_index=True)
    net = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True).sort_values('seed')
    curves, celltype, twoclock = read('curves'), read('celltype'), read('twoclock')
    pub = pd.read_csv(a.published)
    # `step` holds text in this file ('final' beside the numbers), so it is compared as text, as stays.py does
    pub = pub[(pub['mode'] == MODE) & (pub['step'].astype(str) == '80000') & (pub['tint'] == 0)].set_index('seed')
    if len(pub) != len(net) or not set(net['seed']) <= set(pub.index):
        raise SystemExit(f'{a.published}: {len(pub)} published rows for {len(net)} networks')
    net.insert(3, 'half_room_published', net['seed'].map(pub['half_lag_net_logit']))
    net.to_csv(files['net'], index=False, mode='x')
    curves.to_csv(files['curves'], index=False, mode='x')
    celltype.to_csv(files['celltype'], index=False, mode='x')
    twoclock.to_csv(files['twoclock'], index=False, mode='x')
    prov = {f.name: json.loads(f.read_text()) for f in sorted((out / 'parts').glob('s*_provenance.json'))}
    modules = {}
    for p in prov.values():
        modules |= p['modules']
    ran = sorted({p.get('script_sha256', 'not recorded') for p in prov.values()} | {_sha(__file__)})
    verdict = None
    if len(twoclock):
        v = clock_verdict(twoclock[twoclock['kind'] == 'table'], min(MIN_NETWORKS, len(net)))
        verdict = {k: v[k] for k in ('verdict', 'median_row_effect', 'median_column_effect', 'row_effects', 'column_effects')}
        print('two-clock verdict:', verdict, flush=True)
    checks = {f.name: json.loads(f.read_text()) for f in sorted((out / 'logs').glob('oracle_record_check*.json'))}
    doc = dict(command=' '.join(sys.argv), stage_commands={k: ' '.join(v['argv']) for k, v in prov.items()},
               code_sha256=dict(script=_sha(__file__), script_of_every_stage=ran, one_script=len(ran) == 1,
                                modules=modules),
               inputs=dict(checkpoints={str(c): _sha(c) for c in net['checkpoint']}, store=store_digest(a.store),
                           published=dict(path=str(a.published), sha256=_sha(a.published)),
                           oracle_record=json.loads((out / 'oracle_store_paths.json').read_text())),
               oracle_record_checks=checks,
               saved_scripts={f.name: _sha(f) for f in sorted(out.glob('side_retention_as_run*.py'))},
               split_rules=dict(min_split=MIN_SPLIT, min_networks=MIN_NETWORKS, two_bins=TWO_BINS,
                                effect_min=EFFECT_MIN, effect_flat=EFFECT_FLAT, column_below=COLUMN_BELOW),
               twoclock_verdict=verdict,
               outputs={f.name: _sha(f) for k, f in files.items() if k != 'manifest'},
               n_networks=int(len(net)), manifest=provenance.manifest(vars(a)))
    with open(files['manifest'], 'x') as f:
        json.dump(doc, f, indent=1, default=str)
    cols = [c for c in net.columns if c.startswith('half_')]
    for c in cols:
        v = net[c].to_numpy(float)
        fin = v[np.isfinite(v)]
        print(f'{c:40s} n={len(v)} finite={len(fin)} nan={int(np.isnan(v).sum())} inf={int(np.isinf(v).sum())} '
              + (f'median={np.median(fin):.2f} mean={fin.mean():.2f} range={fin.min():.2f}-{fin.max():.2f}' if len(fin) else ''),
              flush=True)


def stage_all(a):
    """--resume continues in an existing folder: the `paths` stage is skipped when its record is
    there, the oracle check is made again under a new file name, and every other stage still
    refuses to overwrite its own files."""
    out = Path(a.out)
    if out.exists() and not a.resume:
        raise FileExistsError(f'{out} exists; a result is never overwritten')
    base = [sys.executable, str(Path(__file__).resolve())]
    common = ['--out', str(out), '--store', str(a.store)]
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    have_record = (out / 'oracle_store_paths.npz').exists() and (out / 'oracle_store_paths.json').exists()
    if have_record and a.same_oracle_as:
        check_record(a.same_oracle_as, out)
    jobs = [] if have_record else [('paths', ['paths', *common, '--chunk', str(a.chunk)])]
    jobs += [(f'network_{i}', ['network', *common, '--checkpoint', str(c), '--max-paths', str(a.max_paths),
                              '--bin-quota', str(a.bin_quota), '--threads', str(a.threads)])
             for i, c in enumerate(a.checkpoints)]
    jobs += [('aggregate', ['aggregate', *common, '--published', str(a.published)])]
    for name, args in jobs:           # one process at a time: each result is on disk before the next loads
        with open(out / 'logs' / f'{name}.log', 'x') as log:
            code = subprocess.run(base + args, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f'{time.strftime("%H:%M:%S")} {name} exit {code}', flush=True)
        if code:
            raise SystemExit(f'{name} failed; see {out}/logs/{name}.log')
        if name == 'paths' and a.same_oracle_as:
            check_record(a.same_oracle_as, out)
    print((out / 'logs' / 'aggregate.log').read_text(), flush=True)


def compare_records(reference, new) -> dict:
    """Array-for-array comparison of two oracle records of the store. In a float array a NaN equals
    a NaN in the same place (`room_B` is NaN where the observer is certain it is outside both
    rooms); the first version did not allow that and reported two identical records as different."""
    a, b = np.load(reference), np.load(new)

    def same(k):
        return k in a.files and k in b.files and np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f')
    differing = sorted(k for k in set(a.files) | set(b.files) if not same(k))
    return dict(reference=str(reference), reference_sha256=_sha(reference), new=str(new), new_sha256=_sha(new),
                arrays=sorted(b.files), nan_equals_nan=True, differing=differing, identical=not differing)


def check_record(reference_dir, out):
    """Compare the oracle record of `out` with the one of an earlier folder, write the result to a
    new file under out/logs, and stop when they differ."""
    check = compare_records(Path(reference_dir) / 'oracle_store_paths.npz', out / 'oracle_store_paths.npz')
    n = len(list((out / 'logs').glob('oracle_record_check*.json')))
    with open(out / 'logs' / ('oracle_record_check.json' if n == 0 else f'oracle_record_check_{n + 1}.json'), 'x') as f:
        json.dump(check, f, indent=1)
    print('oracle record against', reference_dir, {k: check[k] for k in ('identical', 'differing')}, flush=True)
    if not check['identical']:
        raise SystemExit('the oracle record differs from the reference record; no network was read')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('paths', 'network', 'aggregate', 'all'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--store', required=True, help='directory of the training store (traj_*.npz)')
    ap.add_argument('--checkpoint')
    ap.add_argument('--checkpoints', nargs='+', default=[])
    ap.add_argument('--published', help='stage2_retention_networks.csv with the published half-lives')
    ap.add_argument('--same-oracle-as', help='`all`: folder of an earlier record; stop after `paths` if the '
                                             'new oracle record differs from its oracle_store_paths.npz')
    ap.add_argument('--resume', action='store_true', help='`all`: continue in an existing folder')
    ap.add_argument('--bin-quota', type=int, default=3000)
    ap.add_argument('--max-paths', type=int, default=5000)
    ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(paths=stage_paths, network=stage_network, aggregate=stage_aggregate, all=stage_all)[a.stage](a)


if __name__ == '__main__':
    main()
