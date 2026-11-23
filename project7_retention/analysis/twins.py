#!/usr/bin/env python3
"""The comparison link: the data-matched twins A1 and A2 (master spec Group A), their published
statistics computed for the two rival models and the oracle, before any network is trained.

    repetition_index(maps, threshold)   Spiers et al. 2015: per unit, Pearson r of the rate maps of every
                                        compartment pair, against a shuffle of units
    similarity_fraction(V, shared)      Plitt and Giocomo 2021: SF = cos(v, c1) / (cos(v, c0) + cos(v, c1))
    stepness(curve)                     the largest jump between adjacent shared morph values / the full rise
    run_a1(n, T, seed, ...)             A1, both priors, Bayesian (oracle posterior) and SR models
    run_a2(world_key, n, T, seed, ...)  A2, one world, Bayesian (oracle position posterior) and SR models

Every statistic is computed by the same function on a model's population and, later, on a network's
hidden states. The population of each model:
  bayes     the posterior. A1: the belief over the 25 morph values at each step (position is known
            exactly from the efference copy; the run checks the position bound). A2: the posterior over
            cells (the `position` latent).
  sr_rows   the SR of the random walk on the true states (models/successor.py), gamma GAMMA: at state s
            the population vector is row M[s, :]; in A2 summed per target cell.
  sr_eig    the N_EIG leading eigenvectors of the symmetrised SR (constant mode dropped), each split into
            its positive and negative parts so that every unit is a nonnegative rate (our choice; SF and
            the rate maps assume nonnegative activity).
The oracle-defined prediction is the bayes row; the oracle's own quantities (bound, value, delay) of
the twin latent come from oracle.summary.

Choices the papers do not fix (recorded in the output):
  * repetition: a unit's maps are divided by its peak over all compartment bins, and bins below
    THRESHOLD (0.1) are set to 0, a detection floor; a map that is then all zero gives r = 0 with
    every other compartment (no field, no repetition). Pearson r ignores amplitude, so without a floor
    a posterior that leaks 1% of its mass to the twin cell reads as full repetition; the unfloored value
    is reported next to it. Model units are all cells of the compartments (no place-cell criterion).
    Rule v2 (2026-11-20, before any trained network was scored): a compartment pair enters a unit's mean
    only when the unit is active in one or both compartments (peak >= MIN_ACTIVE x the 95th percentile of
    unit peaks), the papers' 1 Hz rule made population-relative; rule v1 counted silent units as repeating.
    The corridor is excluded, as in the paper. Shuffle: unit a in compartment i against unit b != a in
    compartment j, b a fixed derangement of the units.
  * A1 SF: the trial vector is the trial's activity averaged per track bin and concatenated over the 45
    bins. Bayes: per trial, with the S~=0 and S~=1 centroids excluding the trial itself. SR: its trial
    vector depends only on the trial's morph, so SF is computed per morph value with centroids that
    weight the five jitter values equally.

Peak memory (stated before launch). A1, n = 200 paths of T = 1,000 steps: wall and vision
observations 200 x 1,001 x 16 x 8 = 26 MB; oracle result for `morph` (25 values) and `position`
(50 values): post 200 x 1,001 x 75 x 8 = 120 MB plus about 20 (n, T + 1) arrays = 32 MB; trial
vectors at most 3,000 x 1,125 x 8 = 27 MB; SR 1,250^2 x 8 = 12.5 MB twice. About 0.3 GB per prior.
A2, n = 200, T = 1,000: views 200 x 1,001 x 147 x 8 = 235 MB, position post 200 x 1,001 x K x 8
(K = 82 cells: 131 MB; the rooms worlds K <= 110: 176 MB), about 20 (n, T + 1) arrays per latent
(64 MB), SR 328^2 x 8 (under 1 MB). About 0.6 GB. Both under the 2 GB rule.

usage: twins.py --twin a1 --n 200 --T 1000 --seed 0 --out DIR
       twins.py --twin a2 --world compartments_full --n 200 --T 1000 --seed 0 --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from project7_retention.models import bayes_hmm, successor
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle
from project7_retention.pomdp.calibrate import WALK

THRESHOLD = 0.1
MIN_ACTIVE = 0.1     # repetition rule v2: active when the peak is >= 10% of the 95th percentile of unit peaks
GAMMA = 0.95
N_EIG = 30
KS = (1, 2, 4, 5, 8, 16)
A2_WORLDS = {        # key -> (family for layouts.make, parameters, twin latent); A4's four rooms use the same analysis
    'compartments_full': ('compartments', dict(hd='full'), 'compartment'),
    'compartments_const': ('compartments', dict(hd='const'), 'compartment'),
    'rooms_rotation_full': ('rooms', dict(mode='rotation', hd='full'), 'room'),
    'rooms_rotation_const': ('rooms', dict(mode='rotation', hd='const'), 'room'),
    'rooms_translation_full': ('rooms', dict(mode='translation', hd='full'), 'room'),
    'radial_full': ('radial_compartments', dict(hd='full'), 'compartment'),
    'radial_const': ('radial_compartments', dict(hd='const'), 'compartment'),
    'odour_identity': ('compartments_odour', dict(odour='identity'), 'compartment'),
    'odour_shared': ('compartments_odour', dict(odour='shared'), 'compartment'),
    'four_rooms_full': ('four_rooms', dict(hd='full'), 'box'),
    'four_rooms_const': ('four_rooms', dict(hd='const'), 'box'),
}
ENTRY_MAX = 60       # steps since entry reported by the entry curve
A3_EXTENDS = (0, 5, 10, 20)


# ---------------------------------------------------------------- statistics
def pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson r of (U, B) arrays; 0 where either row is constant."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1.0), 0.0)


def repetition_index(maps: np.ndarray, threshold: float | None = THRESHOLD, min_active: float = MIN_ACTIVE) -> dict:
    """maps: (U, K, B) rate maps of U units in K compartments on B aligned bins.

    Activity criterion (the papers' rate rule, population-relative; rule v2, 2026-11-20): unit u is active in
    compartment k when its peak there is at least `min_active` x the 95th percentile of the units' overall
    peaks; a compartment pair enters a unit's mean only when the unit is active in one or both (Grieves et al.
    2016, Harland et al. 2017, Duvelle et al. 2021: peak above 1 Hz in one or both); a unit with no such pair is
    left out. Rule v1 had no activity criterion and counted units silent in both compartments as repeating.
    Then each unit's maps are divided by its peak and floored at `threshold` (None: no floor).
    Returns the mean over units of the mean r over the unit's entered pairs (`ordered`), its SD, the units
    entered and left out, the (K, K) pair matrix (mean r over the units that entered the pair), and the same
    statistic for shuffled unit pairs (`shuffled`)."""
    maps = np.asarray(maps, float)
    U0, K, _ = maps.shape
    kpeak = maps.max(2)                                                   # (U, K)
    peak = kpeak.max(1)
    ref = np.percentile(peak, 95) if U0 else 0.0
    active = kpeak >= min_active * ref if ref > 0 else np.zeros_like(kpeak, bool)
    norm = np.where(peak[:, None, None] > 0, maps / np.where(peak > 0, peak, 1)[:, None, None], 0.0)
    if threshold is not None:
        norm = np.where(norm >= threshold, norm, 0.0)
    perm = np.roll(np.arange(U0), 1) if U0 > 1 else np.arange(U0)
    pairs = np.full((K, K), np.nan)
    rsum, rcnt, shuffled = np.zeros(U0), np.zeros(U0), []
    for i in range(K):
        for j in range(i + 1, K):
            enter = active[:, i] | active[:, j]
            r = pearson_rows(norm[:, i], norm[:, j])
            rsum += np.where(enter, r, 0.0)
            rcnt += enter
            if enter.any():
                pairs[i, j] = pairs[j, i] = float(r[enter].mean())
                both = enter & (active[perm, i] | active[perm, j])
                if both.any():
                    shuffled.append(pearson_rows(norm[:, i], norm[perm, j])[both])
    keep = rcnt > 0
    per_unit = rsum[keep] / rcnt[keep]
    U = int(keep.sum())
    return dict(ordered=float(per_unit.mean()) if U else float('nan'),
                ordered_sd=float(per_unit.std(ddof=1)) if U > 1 else 0.0,
                n_units=U, n_left_out=int(U0 - U), pairs=pairs.tolist(),
                shuffled=float(np.concatenate(shuffled).mean()) if shuffled else float('nan'),
                threshold=threshold, min_active=min_active, rule='v2')


def _cos(V: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (V @ c) / (np.linalg.norm(V, axis=1) * np.linalg.norm(c) + 1e-300)


def similarity_fraction(V: np.ndarray, shared: np.ndarray, lo: int = 0, hi: int = 4,
                        weights: np.ndarray | None = None) -> np.ndarray:
    """SF per row of V (n, D) against the centroids of rows with shared == lo and shared == hi. With
    `weights` None, a row of an extreme class is left out of its own centroid (the paper's
    cross-validation). With weights (n,), centroids are weighted means and no row is left out."""
    V = np.asarray(V, float)
    out = np.empty(len(V))
    if weights is not None:
        w = np.asarray(weights, float)
        c0 = (w[shared == lo, None] * V[shared == lo]).sum(0) / w[shared == lo].sum()
        c1 = (w[shared == hi, None] * V[shared == hi]).sum(0) / w[shared == hi].sum()
        g0, g1 = _cos(V, c0), _cos(V, c1)
        return g1 / (g0 + g1)
    s0, s1 = V[shared == lo].sum(0), V[shared == hi].sum(0)
    n0, n1 = int((shared == lo).sum()), int((shared == hi).sum())
    for i in range(len(V)):
        c0 = (s0 - V[i]) / (n0 - 1) if shared[i] == lo else s0 / n0
        c1 = (s1 - V[i]) / (n1 - 1) if shared[i] == hi else s1 / n1
        g0, g1 = _cos(V[i:i + 1], c0)[0], _cos(V[i:i + 1], c1)[0]
        out[i] = g1 / (g0 + g1)
    return out


def stepness(curve) -> float:
    """Largest rise between adjacent points over the total rise (last - first): 1 for a single step,
    1 / (len - 1) for a straight line."""
    c = np.asarray(curve, float)
    total = c[-1] - c[0]
    return float(np.max(np.diff(c)) / total) if total != 0 else float('nan')


def normalised(curve) -> np.ndarray:
    c = np.asarray(curve, float)
    return (c - c[0]) / (c[-1] - c[0])


# ---------------------------------------------------------------- heartbeat
class Heartbeat:
    """Writes `time progress` to path every `every` seconds from a daemon thread."""

    def __init__(self, path: Path, every: float = 60.0):
        self.path, self.every, self.stage = Path(path), every, 'start'
        self._stop = threading.Event()
        self._beat()
        threading.Thread(target=self._loop, daemon=True).start()

    def _beat(self):
        self.path.write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {self.stage}\n')

    def _loop(self):
        while not self._stop.wait(self.every):
            self._beat()

    def set(self, stage: str):
        self.stage = stage
        self._beat()

    def stop(self):
        self._stop.set()
        self.set('done')


# ---------------------------------------------------------------- A1
def _trials(world, states):
    """Complete trials of the paths: (path, first step, last track step) for every trial that starts at
    dark bin 0 inside the path and reaches the last track bin before the path ends."""
    p = world.params
    nb, nd = p['track_bins'] + p['dark_bins'], p['dark_bins']
    b = world.latents['position'].label[states]
    out = []
    for i in range(len(b)):
        starts = [0] + list(np.flatnonzero((b[i, 1:] == 0) & (b[i, :-1] == nb - 1)) + 1)
        for s0 in starts:
            if (b[i, s0:] == nb - 1).any():
                s1 = s0 + _last_of_first_run(b[i, s0:], nb - 1)
                if s1 + 1 < b.shape[1]:              # the teleport after the trial is in the path
                    out.append((i, s0, s1))
    return out


def _last_of_first_run(row, value):
    """Index of the last element of the first run of `value` in row."""
    first = int(np.flatnonzero(row == value)[0])
    j = first
    while j + 1 < len(row) and row[j + 1] == value:
        j += 1
    return j


def run_a1(n=200, T=1000, seed=0, n_train=100, gamma=GAMMA, n_eig=N_EIG, beat=None, trial_sd=None,
           rare_intermediate=layouts.RARE_INTERMEDIATE) -> dict:
    """trial_sd: the per-trial likelihood SD in S units (default layouts.TRIAL_SD); a sensitivity value
    changes the wall noise of all three worlds. rare_intermediate: the rare prior's intermediate mass."""
    beat = beat or (lambda s: None)
    sig = layouts.morph_wall_sigma(trial_sd=layouts.TRIAL_SD if trial_sd is None else trial_sd)
    test = layouts.make_morph_track('imaging', sigma=sig)
    worlds = {pr: layouts.make_morph_track(pr, rare_intermediate=rare_intermediate, sigma=sig)
              for pr in ('rare', 'frequent')}
    nd, nt = test.params['dark_bins'], test.params['track_bins']
    M25 = len(test.latents['morph'].values)
    S = np.array(test.latents['morph'].values)
    shared_of = np.arange(M25) // len(layouts.MORPH_JITTER)
    states, actions = test.sample_paths(RandomWalk(), n, T, seed)
    obs = test.observe(states, actions, seed)
    trials = _trials(test, states)
    m_true = np.array([test.latents['morph'].label[states[i, s0]] for i, s0, _ in trials])
    out = dict(test_world=dict(name=test.name, spec_hash=test.spec_hash(), params=test.params),
               trial_sd=layouts.TRIAL_SD if trial_sd is None else trial_sd, rare_intermediate=rare_intermediate,
               n_paths=n, T=T, seed=seed, n_trials=len(trials),
               trials_per_shared=np.bincount(shared_of[m_true], minlength=5).tolist(), priors={})
    for pr, w in worlds.items():
        beat(f'a1 {pr}: oracle on training-prior paths')
        st2, ac2 = w.sample_paths(RandomWalk(), n_train, T, seed + 1)
        ob2 = w.observe(st2, ac2, seed + 1)
        res2 = oracle.run(w, WALK, st2, ob2, latents=['morph', 'shared', 'position'], ks=KS)
        quant = {name: oracle.summary(w, res2, name) for name in ('morph', 'shared')}
        pos_bound = float(res2['position']['bound'][:, :].mean())
        del res2, ob2
        beat(f'a1 {pr}: oracle on imaging paths')
        res = oracle.run(w, WALK, states, obs, latents=['morph', 'position'], ks=(1,))
        post = res['morph']['post']
        track_pos = res['position']['bound'][test.latents['position'].label[states] >= nd]
        Vb = np.zeros((len(trials), nt, M25))
        end_post = np.zeros((len(trials), M25))
        check = []
        for q, (i, s0, s1) in enumerate(trials):
            bins = test.latents['position'].label[states[i, s0:s1 + 1]]
            for x in range(nt):
                Vb[q, x] = post[i, s0:s1 + 1][bins == nd + x].mean(0)
            end_post[q] = post[i, s1]
            if q < 20:                                      # closed form of models/bayes_hmm.py
                on = bins >= nd
                cf = bayes_hmm.morph_trial_posterior(w, obs['wall'][i, s0:s1 + 1][on], bins[on],
                                                     w.start[:M25] / w.start[:M25].sum())
                check.append(float(np.abs(cf - post[i, s1]).max()))
        del res, post
        sh = shared_of[m_true]
        sf_b = similarity_fraction(Vb.reshape(len(trials), -1), sh)
        beat(f'a1 {pr}: successor representation')
        Msr = successor.policy_sr(w, WALK, gamma)
        idx = (nd + np.arange(nt))[:, None] * M25 + np.arange(M25)[None, :]       # (bin, morph) -> state
        U, ev = successor.eigen_code(Msr, n_eig)
        Up = np.concatenate([np.maximum(U, 0), np.maximum(-U, 0)], 1)
        sf_sr = {}
        for key, code in (('sr_rows', Msr), ('sr_eig', Up)):
            Vm = np.stack([code[idx[:, m]].ravel() for m in range(M25)])
            sf_sr[key] = similarity_fraction(Vm, shared_of, weights=np.ones(M25))
        del Msr, U, Up
        pmean = end_post @ S
        pmap = S[end_post.argmax(1)]
        curves = dict(bayes=dict(by_shared=[float(sf_b[sh == k].mean()) for k in range(5)],
                                 by_morph=[float(sf_b[m_true == m].mean()) for m in range(M25)],
                                 sd_by_shared=[float(sf_b[sh == k].std(ddof=1)) for k in range(5)]))
        for key, v in sf_sr.items():
            curves[key] = dict(by_shared=[float(v[shared_of == k].mean()) for k in range(5)],
                               by_morph=v.tolist())
        for c in curves.values():
            c['stepness'] = stepness(c['by_shared'])
            c['normalised'] = normalised(c['by_shared']).tolist()
        out['priors'][pr] = dict(
            world=dict(name=w.name, spec_hash=w.spec_hash(), params=w.params,
                       prior_shared=layouts.morph_prior(pr, rare_intermediate).tolist()),
            oracle_training_paths=dict(n_paths=n_train, T=T, seed=seed + 1, position_bound=pos_bound, **quant),
            imaging_position_bound_on_track=dict(mean=float(track_pos.mean()), min=float(track_pos.min()),
                                                 n=int(track_pos.size)),
            closed_form_check=dict(max_abs_diff=max(check), n_trials=len(check)),
            sf=curves, sr=dict(gamma=gamma, n_eig=n_eig, eigenvalues=ev.tolist()),
            end_of_track=dict(posterior_mean_by_morph=[float(pmean[m_true == m].mean()) for m in range(M25)],
                              map_by_morph=[float(pmap[m_true == m].mean()) for m in range(M25)],
                              posterior_sd_by_morph=[float(np.sqrt(((S[None] - pmean[m_true == m, None]) ** 2
                                                                    * end_post[m_true == m]).sum(1)).mean())
                                                     for m in range(M25)],
                              trials_by_morph=np.bincount(m_true, minlength=M25).tolist()))
    r, f = out['priors']['rare']['sf'], out['priors']['frequent']['sf']
    out['discriminability'] = {
        key: dict(rmse_rare_vs_frequent=float(np.sqrt(np.mean((np.array(r[key]['normalised'])
                                                              - np.array(f[key]['normalised'])) ** 2))),
                  stepness_rare=r[key]['stepness'], stepness_frequent=f[key]['stepness'])
        for key in ('bayes', 'sr_rows', 'sr_eig')}
    return out


# ---------------------------------------------------------------- A2
def aligned_bins(world, latent: str) -> np.ndarray:
    """(K, B) cell indices: bin b of compartment k is the cell of the member labelled k of one twin
    class of `latent`; one class per cell of compartment 0 (its heading-0 member)."""
    lat = world.latents[latent]
    K = lat.K - 1
    cell, head = world.latents['position'].label, world.pose[:, 2]
    cols = {}
    for c in np.unique(lat.base[(lat.label == 0) & (head == 0)]):
        members = np.flatnonzero(lat.base == c)
        lab = lat.label[members]
        if sorted(set(lab.tolist())) == list(range(K)):
            row = [int(cell[members[lab == k][0]]) for k in range(K)]
            cols.setdefault(row[0], row)              # one bin per cell (sensor-memory states share a cell)
    return np.array([cols[k] for k in sorted(cols)]).T


def steps_since_entry(label: np.ndarray, K: int) -> np.ndarray:
    """(n, T + 1) steps since the agent entered its current compartment (label < K): 0 on the first step with
    that label after a step with another label; -1 outside every compartment and before the first entry."""
    n, T1 = label.shape
    since = np.full(label.shape, -1)
    for i in range(n):
        last = -1
        for t in range(T1):
            if label[i, t] < K and t > 0 and label[i, t - 1] != label[i, t]:
                last = t
            if label[i, t] >= K:
                last = -1
            since[i, t] = t - last if last >= 0 else -1
    return since


def entry_curve(label: np.ndarray, bound: np.ndarray, K: int, max_steps: int = ENTRY_MAX) -> dict:
    """Mean bound against steps since the agent entered its current compartment (steps_since_entry); steps
    before the first entry of a path are left out. Returns mean and n per step 0..max_steps."""
    since = steps_since_entry(label, K)
    out = dict(mean=[], n=[])
    for k in range(max_steps + 1):
        m = since == k
        out['mean'].append(float(bound[m].mean()) if m.any() else float('nan'))
        out['n'].append(int(m.sum()))
    return out


def payoff_since_entry(label: np.ndarray, result: dict, K: int) -> dict:
    """The delay defined in every compartment world: steps since entry at each payoff onset of the latent
    (oracle._onsets, k = 1) that falls inside a compartment after an entry. The oracle's two lags are
    undefined where the latent is carried by position (class masses) alone, as in the four rooms."""
    since = steps_since_entry(label, K)
    onset = oracle._onsets(result, 1, 1e-12) & (since >= 0)
    x = since[onset]
    return dict(median=float(np.median(x)) if x.size else float('nan'),
                p90=float(np.percentile(x, 90)) if x.size else float('nan'), n=int(x.size),
                n_onsets_inside=int((oracle._onsets(result, 1, 1e-12) & (label < K)).sum()))


def _rate(sum_act: np.ndarray, count: np.ndarray) -> np.ndarray:
    return sum_act / np.maximum(count, 1)[:, None]


def model_rates(world, states, position_post, gamma=GAMMA, n_eig=N_EIG):
    """Per-cell rate maps of the three model populations along `states` (n, T + 1): visits per cell, the Bayes
    population (posterior over cells, `position_post` (n, T + 1, C)), the SR rows summed per target cell and
    the split SR eigenvectors, each (C, units), plus the SR eigenvalues."""
    cell = world.latents['position'].label
    C = world.latents['position'].K
    flat_cell = cell[states].ravel()
    count = np.bincount(flat_cell, minlength=C).astype(float)
    post = position_post.reshape(-1, C)
    bayes_rate = _rate(np.stack([np.bincount(flat_cell, weights=post[:, j], minlength=C) for j in range(C)], 1), count)
    Msr = successor.policy_sr(world, WALK, gamma)
    Mcell = successor.cell_columns(Msr, cell, C)
    U, ev = successor.eigen_code(Msr, n_eig)
    Up = np.concatenate([np.maximum(U, 0), np.maximum(-U, 0)], 1)
    flat_state = states.ravel()
    sr_rate = _rate(np.stack([np.bincount(flat_cell, weights=Mcell[flat_state, j], minlength=C) for j in range(C)], 1), count)
    eig_rate = _rate(np.stack([np.bincount(flat_cell, weights=Up[flat_state, j], minlength=C)
                               for j in range(Up.shape[1])], 1), count)
    return count, bayes_rate, sr_rate, eig_rate, ev


def run_a2(key, n=200, T=1000, seed=0, gamma=GAMMA, n_eig=N_EIG, beat=None) -> dict:
    beat = beat or (lambda s: None)
    family, kw, lat = A2_WORLDS[key]
    world = layouts.make(family, **kw)
    bins = aligned_bins(world, lat)
    K, B = bins.shape
    units = bins.ravel()
    beat(f'a2 {key}: oracle')
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    res = oracle.run(world, WALK, states, obs, latents=['position', lat], ks=KS, chunk=50)
    del obs
    quant = oracle.summary(world, res, lat)
    inside = world.latents[lat].label[states] < K
    lat_bound_inside = float(res[lat]['bound'][inside].mean())
    entry = entry_curve(world.latents[lat].label[states], res[lat]['bound'], K)
    pay_entry = payoff_since_entry(world.latents[lat].label[states], res[lat], K)
    beat(f'a2 {key}: rate maps')
    count, bayes_rate, sr_rate, eig_rate, ev = model_rates(world, states, res['position']['post'], gamma, n_eig)
    del res
    out = dict(world=dict(key=key, name=world.name, spec_hash=world.spec_hash(), params=world.params,
                          N=world.N, latent=lat, vision_depends_on=list(world.channels['vision'].depends_on)),
               n_paths=n, T=T, seed=seed, K=K, bins_per_compartment=B,
               visits_per_compartment=[int(count[bins[k]].sum()) for k in range(K)],
               oracle=dict(quant, bound_inside_compartments=dict(mean=lat_bound_inside, n=int(inside.sum())),
                           bound_since_entry=entry, payoff_since_entry=pay_entry),
               models={}, sr=dict(gamma=gamma, n_eig=n_eig, eigenvalues=ev.tolist()))
    for name, rate, cols in (('bayes', bayes_rate, units), ('sr_rows', sr_rate, units),
                             ('sr_eig', eig_rate, np.arange(eig_rate.shape[1]))):
        maps = np.stack([rate[bins[k]][:, cols].T for k in range(K)], 1)       # (U, K, B)
        out['models'][name] = dict(repetition=repetition_index(maps, THRESHOLD),
                                   repetition_unfloored=repetition_index(maps, None))
    # representational similarity over compartment cells: population vector at each cell
    from scipy.stats import spearmanr
    iu = np.triu_indices(len(units), 1)
    rsm = {name: np.corrcoef(rate[units])[iu] for name, rate in (('bayes', bayes_rate), ('sr_rows', sr_rate),
                                                                  ('sr_eig', eig_rate))}
    out['rsa_between_models'] = {f'{a}_vs_{b}': float(spearmanr(rsm[a], rsm[b], nan_policy='omit').statistic)
                                 for a, b in (('bayes', 'sr_rows'), ('bayes', 'sr_eig'), ('sr_rows', 'sr_eig'))}
    return out


# ---------------------------------------------------------------- A3
def run_a3(extend, n=200, T=1000, seed=0, gamma=GAMMA, beat=None) -> dict:
    """Cue-delay track with `extend` extra grey bins. Per track bin: the oracle bound on trial_type; the
    population vector correlation between near and far trials (Sun et al.'s measure) for the Bayes population
    (the outer product of the position and trial-type posteriors: the belief over Markov states when either is
    certain, as on this track) and for the SR rows."""
    beat = beat or (lambda s: None)
    world = layouts.make('cue_delay_track', extend=int(extend))
    L = world.latents['position'].K
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = world.observe(states, actions, seed)
    beat(f'a3 extend={extend}: oracle')
    res = oracle.run(world, WALK, states, obs, latents=['position', 'trial_type'], ks=KS, chunk=100)
    quant = oracle.summary(world, res, 'trial_type')
    b = world.latents['position'].label[states]
    tt = world.latents['trial_type'].label[states]
    pos_post, tt_post = res['position']['post'], res['trial_type']['post']
    bayes = np.zeros((2, L, 2 * L))
    cnt = np.zeros((2, L))
    for k in range(2):
        for x in range(L):
            m = (b == x) & (tt == k)
            cnt[k, x] = m.sum()
            if m.any():
                joint = pos_post[m][:, :, None] * tt_post[m][:, None, :]          # (n, L, 2) -> state order (bin, type)
                bayes[k, x] = joint.reshape(len(joint), -1).mean(0)
    M = successor.policy_sr(world, WALK, gamma)
    idx = np.arange(L)[:, None] * 2 + np.arange(2)[None, :]
    near, far = layouts_twin_sequences(extend)

    def pv(pop):
        return [float(np.corrcoef(pop[0, x], pop[1, x])[0, 1]) if pop[0, x].std() > 0 and pop[1, x].std() > 0
                else float('nan') for x in range(L)]
    bound_by_bin = [[float(res['trial_type']['bound'][(b == x) & (tt == k)].mean()) if cnt[k, x] else float('nan')
                     for x in range(L)] for k in range(2)]
    v1 = res['trial_type']['value'][1]
    return dict(world=dict(name=world.name, spec_hash=world.spec_hash(), params=world.params, N=world.N),
                extend=int(extend), sequences=dict(near=list(near), far=list(far)), n_paths=n, T=T, seed=seed,
                oracle=dict(quant, bound_by_bin=bound_by_bin,
                            value1_by_bin=[float(v1[b == x].mean()) for x in range(L)]),
                pv_correlation=dict(bayes=pv(bayes), sr_rows=pv(np.stack([M[idx[:, 0]], M[idx[:, 1]]]))),
                visits_by_bin=cnt.tolist(), sr=dict(gamma=gamma))


def layouts_twin_sequences(extend):
    from project7_retention.pomdp.twin_worlds import sun_sequences
    return sun_sequences(int(extend))


# ---------------------------------------------------------------- light prediction files (brief 2026-11-20)
LIGHT_TRAINING = dict(hidden=500, init='seed', k=5, log_ckpts=40, n_steps=80_000, seeds=[0, 1, 2, 3, 4], source='online')
RESULTS = '~/symm/results/project7/twins_20261120/results_v2'
LIGHT = {
    'A1': dict(
        worlds={'morph_rare': ('morph_track', dict(prior='rare')), 'morph_frequent': ('morph_track', dict(prior='frequent'))},
        policies=('random_walk',),
        direction='Bayesian remapping: on imaging-world test paths, the normalised similarity fraction (SF) at shared '
                  'morph 0.25 is lower in rare-trained than in frequent-trained networks, and each network\'s SF '
                  'curve is closer to the Bayesian curve of its prior than to the SR curve.',
        primary_measure='normalised SF at shared morph 0.25 (twins.similarity_fraction, trial vector = hidden state '
                        'averaged per track bin); rare < frequent, one-sided exact Mann-Whitney U, 5 against 5 seeds',
        oracle=f'{RESULTS}/a1.json (delay 0 steps under both lags; model curves); sensitivity a1_sd0.3.json, '
               'a1_q0.02.json',
        caveat='The oracle contrast between priors is small (Bayesian SF curves differ by an RMSE of a few hundredths, '
               'a1.json discriminability); a null on the primary measure is weak evidence.',
        note='Track world: the 2-D rodent policy does not apply; random walk only (forward 0.6, else stay).'),
    'A2': dict(
        worlds={'compartments_full': ('compartments', dict(hd='full')),
                'compartments_const': ('compartments', dict(hd='const')),
                'radial_full': ('radial_compartments', dict(hd='full')),
                'radial_const': ('radial_compartments', dict(hd='const')),
                'odour_identity': ('compartments_odour', dict(odour='identity')),
                'odour_shared': ('compartments_odour', dict(odour='shared'))},
        policies=('random_walk', 'rodent'),
        direction='Repetition is higher in parallel than in radial compartments with full head direction; '
                  'uninformative head direction raises repetition in the radial compartments and leaves the parallel '
                  'ones unchanged; an identity odour that the network predicts lowers repetition in the parallel '
                  'compartments against the shared-odour control.',
        primary_measure='floored repetition index (twins.repetition_index, threshold 0.1) over all hidden units, '
                        'held-out paths; paired by seed: parallel_full > radial_full, radial_const > radial_full, '
                        'odour_shared > odour_identity; each a one-sided sign test over 5 seeds per policy',
        oracle=f'{RESULTS}/compartments_full.json, compartments_const.json, radial_full.json, radial_const.json, '
               'odour_identity.json, odour_shared.json',
        note='Radial: 90 degrees around a hub (Grieves et al. used 60 degrees). Degraded head direction = the '
             'uninformative signal (Harland et al.: LMN lesions abolish the ADN signal). The odour world is the '
             'proposed animal experiment.'),
    'A3': dict(
        worlds={f'cue_delay_{e}': ('cue_delay_track', dict(extend=e)) for e in A3_EXTENDS},
        policies=('random_walk',),
        direction='Trial-type information along the grey segment before the first reward cue falls as the segment '
                  'lengthens: the population vector correlation between near and far trials there rises with '
                  'extend.',
        primary_measure='population vector correlation between near and far trials at the last grey bin before R1 '
                        '(Sun et al.\'s measure), against extend 0, 5, 10, 20; Spearman rho over the 20 networks, '
                        'one-sided rho > 0',
        oracle=f'{RESULTS}/a3_extend0.json ... a3_extend20.json',
        note='Track world: random walk only. The paper interleaved stretched trials in a trained task; here each '
             'length is its own world.'),
    'A4': dict(
        worlds={'four_rooms_full': ('four_rooms', dict(hd='full')), 'four_rooms_const': ('four_rooms', dict(hd='const'))},
        policies=('random_walk', 'rodent'),
        direction='Box identity is decodable from the hidden state above chance and rises with steps since entry; '
                  'it is higher with distal cues than without.',
        primary_measure='cross-validated linear decoding accuracy of box (4 classes) at 1-10 and 21-30 steps since '
                        'entry; with cues > without, one-sided sign test over 5 seeds per policy; cross-box '
                        'repetition index reported against Duvelle et al. (median cross-box r 0.10)',
        oracle=f'{RESULTS}/four_rooms_full.json, four_rooms_const.json (bound_since_entry)',
        note='Distal cues enter as the allocentric heading signal (no parallax); boxes 5 x 5 cells.'),
}
A5 = dict(direction='Across A1-A4 and the A2 odour arms, the network\'s discrimination of the distinction at stake '
                    '(SF contrast, 1 - repetition, decoding) falls with the ideal observer\'s delay for that '
                    'distinction (median delay under the secondary, discriminating lag: steps since the last view '
                    'that tells the look-alike states apart), not with its bound.',
          primary_measure='Spearman rho between the per-world network discrimination (seed mean) and the oracle '
                          'median discriminating-lag delay across the trained Part 5 worlds where it is defined; '
                          'one-sided rho < 0. Worlds with no defined lag (four rooms; radial, whose compartment has '
                          'no memory value) are reported on the axis by payoff_since_entry, outside the test',
          seeds='the A1-A4 networks; no new training',
          oracle=f'{RESULTS}/*.json: oracle.delay.discriminating (the lag that times retention, ledger L3), oracle.delay.moved, and oracle.payoff_since_entry where both lags are undefined (four rooms)')


def write_light_predictions(out_dir: Path) -> list:
    """predictions/<ID>.json for A1-A5 (direction, one measure, seeds, the trainer's entries)."""
    out_dir = Path(out_dir)
    written = []
    for exp, spec in list(LIGHT.items()) + [('A5', None)]:
        path = out_dir / f'{exp}.json'
        if path.exists():
            raise SystemExit(f'{path} exists; a prediction file is never edited')
        if spec is None:
            prediction, entries = dict(A5, experiment='A5'), {}
        else:
            entries = {}
            for tag, (family, kw) in spec['worlds'].items():
                w = layouts.make(family, **kw)
                for pol in spec['policies']:
                    t = tag if pol == 'random_walk' else f'{tag}_rodent'
                    entries[t] = dict(document=dict(params=w.params, spec_hash=w.spec_hash(), tag=t),
                                      training=dict(LIGHT_TRAINING, policy=pol))
            prediction = {k: v for k, v in spec.items() if k not in ('worlds',)}
            prediction['seeds'] = f"{len(LIGHT_TRAINING['seeds'])} per world per policy"
            n = len(entries) * len(LIGHT_TRAINING['seeds'])
            prediction['networks'] = n
            prediction['gpu_hours_at_800_per_s'] = round(n * LIGHT_TRAINING['n_steps'] / 800 / 3600, 3)
            prediction['trainer_note'] = ("training.policy 'rodent' needs the trainer to draw paths with "
                                          "project7_retention.rodent.paths; entries rebuild through "
                                          "training.bridge.world_from_entry (layouts.make dispatches the twins)")
        content = json.loads(json.dumps(dict(prediction=prediction, entries=entries), default=_jsonable))
        doc = dict(experiment=exp, written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **content,
                   content_sha256=hashlib.sha256(json.dumps(content, sort_keys=True,
                                                            separators=(',', ':')).encode()).hexdigest())
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n')
        written.append(str(path))
    return written


# ---------------------------------------------------------------- CLI
def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--twin', choices=('a1', 'a2', 'a3', 'predictions'), required=True)
    ap.add_argument('--extend', type=int, default=0, help='A3: extra grey bins')
    ap.add_argument('--world', choices=tuple(A2_WORLDS))
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--T', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--trial-sd', type=float, default=None, help='A1 sensitivity: per-trial likelihood SD in S units')
    ap.add_argument('--rare-intermediate', type=float, default=layouts.RARE_INTERMEDIATE)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.twin == 'predictions':
        print('\n'.join(write_light_predictions(Path(a.out))))
        return
    tag = a.world if a.twin == 'a2' else f'a3_extend{a.extend}' if a.twin == 'a3' else 'a1' + (f'_sd{a.trial_sd:g}' if a.trial_sd is not None else '') + (
        f'_q{a.rare_intermediate:g}' if a.rare_intermediate != layouts.RARE_INTERMEDIATE else '')
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{tag}.json'
    if path.exists():
        raise SystemExit(f'{path} exists; a result is never overwritten')
    hb = Heartbeat(out_dir / f'{tag}.heartbeat')
    t0 = time.time()
    if a.twin == 'a1':
        doc = run_a1(a.n, a.T, a.seed, beat=hb.set, trial_sd=a.trial_sd, rare_intermediate=a.rare_intermediate)
    elif a.twin == 'a3':
        doc = run_a3(a.extend, a.n, a.T, a.seed, beat=hb.set)
    else:
        doc = run_a2(a.world, a.n, a.T, a.seed, beat=hb.set)
    from project7_retention import provenance
    doc.update(seconds=round(time.time() - t0, 1), constants=dict(THRESHOLD=THRESHOLD, GAMMA=GAMMA, N_EIG=N_EIG, KS=KS),
               manifest=provenance.manifest(vars(a)),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, default=_jsonable, indent=1))
    os.replace(tmp, path)
    hb.stop()
    (out_dir / f'{tag}.DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S\n'))
    print(path)


if __name__ == '__main__':
    main()
