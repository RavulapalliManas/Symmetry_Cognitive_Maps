#!/usr/bin/env python3
"""Successor models and the hidden-state observer, scored with the networks' measures on the networks' worlds
and paths (task of 21 Nov 2026).

Models (population = the vector the measures read at each step of a held-out path):
  sr_analytic   successor.policy_sr under the random walk WALK, rows summed per target cell (twins.model_rates
                'sr_rows'); the state is given; no learning
  sr_td         models/successor_td.TabularSR, same population, learned by TD(0) on the network's training paths
  sf_single     models/successor_td.LinearSF K = 1 over phi_t = [view_t, heading block_t] (the 147 view values
                the network receives and predicts, and its 4-column heading input): one map for the world,
                the "environment-wide" SR of Pecirno and Keinath 2025
  sf_multi      LinearSF with one W per value of the bins latent (room A, room B, corridor; or the compartments
                and the hub): the compartment is given, their "multi-SR"
  oracle        the exact filter's posterior over cells (`position` latent; twins.model_rates 'bayes'): the
                Bayes-optimal hidden-state observer of the world under the walk; no learning
Hyperparameters fixed before any run: gamma = twins.GAMMA (0.95); TD step alpha = 0.05 (TabularSR: per
transition; LinearSF: per unit input energy, batch mean). Both start at the identity (successor_td docstring).

Same paths as the networks: training batch b (b = 1 .. n_steps) of network seed s is
bridge.paths(world, 8, 200, (ONLINE_STREAM, s, b)) (training/bridge.online_batch, the trainer's online source;
batch size and path length read from the run's config.json and checked). A learned model is scored after the
batch whose index equals a network checkpoint step, so step means updates in both. The held-out paths are those
of carpenter_twin and repchange: rc.run_paths(world, 'random_walk', 400, 200), key (HELDOUT_STREAM,).

Measures (existing code, unchanged), on the flat population H (n x (T + 1), U) at the flat states S:
  carpenter_twin.population_value(place=False)  median_r_active (between room A and room B, or compartments 0 and
                                                 1 in A2), repetition_floored (all compartments), n_active
  repchange.distinction_measures(H, H, ..., boot=False) on latent_arrays(world, DECODE)   acc_TT, chance
  replay_partners.aliasing_gap(H, pose[S, :2], 'translation'); fold_index = 1 - gap     rooms_translation only
  oracle bound of DECODE on the same held-out paths (world.observe with HELDOUT_STREAM; the views carry no noise
  in these worlds, so the observer sees what the network sees), mean over all steps and over steps in look-alike
  groups with two or more labels (the samples the decoder scores)

Peak memory per job (stated before launch): held-out phi 400 x 201 x 151 x 8 = 97 MB; one population of at most
max(151, C) units, 400 x 201 x 151 x 8 = 97 MB, plus the heading-balanced maps and the decoder's class means
(under 50 MB); oracle posteriors for 3 latents, 400 x 201 x (C + K + K') x 8 <= 85 MB plus 20 (n, T + 1) arrays
(13 MB); TabularSR 620^2 x 8 = 3 MB and a (1,600, 620) delta (8 MB). Under 0.6 GB. 4 BLAS threads, nice 19.

    python -m project7_retention.analysis.competitors.run static --world M6_junction --out DIR
    python -m project7_retention.analysis.competitors.run learn --world M6_junction --seed 20 --out DIR
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from project7_retention.analysis import carpenter_twin as ct, twins  # noqa: E402
from project7_retention.analysis import replay_partners as rp  # noqa: E402
from project7_retention.analysis.audit import repchange as rc  # noqa: E402
from project7_retention.models import successor, successor_td  # noqa: E402
from project7_retention.pomdp import oracle  # noqa: E402
from project7_retention.pomdp.calibrate import WALK  # noqa: E402
from project7_retention.training import bridge  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
RESULTS = Path('~/symm/results/project7').expanduser()
N_PATHS, T = ct.N_PATHS, ct.T
GAMMA = twins.GAMMA
ALPHA = 0.05
# key -> experiment, run directory (relative to RESULTS, without seed_XX), seeds, bins latent, decode latent, fold group
WORLDS = {
    'rooms_translation': ('L4', 'gpu_mirror_61130084/runs/L4/ab6797274e6da3a7', (20, 21, 22, 23, 24), 'room', 'side',
                          'translation'),
    'M6_junction': ('M6', 'gpu_mirror_61665755/runs/M6/1c20dac3c54c692c', (20, 21, 22, 23, 24), 'room', 'side', None),
    'M6_none': ('M6', 'gpu_mirror_61665755/runs/M6/527f534627175b58', (20, 21, 22, 23, 24), 'room', 'side', None),
    'A2_compartments_full': ('A2', 'gpu_mirror_61665759/runs/A2/b9967b68fe8f3732', (0, 1, 2, 3, 4), 'compartment',
                             'compartment', None),
}


# ================================================================ world, paths, inputs
def seed_dir(key, seed):
    exp, rel, *_ = WORLDS[key]
    d = RESULTS / rel / f'seed_{seed:02d}'
    if not d.exists() and seed < 10:
        d = RESULTS / rel / f'seed_{seed}'
    return d


def world_of(key, seed=None):
    exp, rel, seeds, *_ = WORLDS[key]
    cfg = json.load(open(seed_dir(key, seeds[0] if seed is None else seed) / 'config.json'))
    w = rc.world_for(exp, cfg, REPO)
    return w, cfg


def checkpoint_steps(key, seed):
    d = seed_dir(key, seed)
    return sorted(int(m.group(1)) for f in os.listdir(d) if (m := re.fullmatch(r'ckpt_(\d+)\.pt', f)))


def phi_of(world, lay, states, u8_or_obs):
    """(n, T + 1, D + 4) float64: the view values (u8 / 255, plus any extra obs columns) and the heading block of
    every state (the noise-free 'hd' channel through the layout's heading table)."""
    hd = world.channels['hd'].sample(states, np.random.default_rng(0))
    return np.concatenate([np.asarray(u8_or_obs, np.float64), np.asarray(lay.hd_table, float)[hd]], -1)


def encoded_obs(enc):
    parts = []
    if enc['u8'] is not None:
        parts.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
    if enc['extra'] is not None:
        parts.append(enc['extra'])
    return np.concatenate(parts, -1)


def heldout(world):
    """Held-out states, actions and phi, encoded in batches of 25 as rc.encode_batches encodes them."""
    lay = bridge.layout(world)
    st, ac = rc.run_paths(world, 'random_walk', N_PATHS, T)
    obs = np.concatenate([encoded_obs(bridge.encode(world, lay, st[lo:lo + 25], ac[lo:lo + 25], bridge.HELDOUT_STREAM,
                                                    lo // 25)) for lo in range(0, len(st), 25)])
    return st, ac, phi_of(world, lay, st, obs)


def training_batch(world, lay, seed, b, B, Tp):
    st, ac = bridge.paths(world, B, Tp, (bridge.ONLINE_STREAM, seed, b))
    enc = bridge.encode(world, lay, st, ac, seed, b)
    return st, phi_of(world, lay, st, encoded_obs(enc))


# ================================================================ measures
def measures(world, key, st, H) -> dict:
    exp, rel, seeds, bins_lat, dec_lat, fold = WORLDS[key]
    n, T1, U = H.shape
    S = st[:, :T1].ravel()
    X = H.reshape(-1, U)
    bins = twins.aligned_bins(world, bins_lat)
    out = {}
    if np.ptp(X, 0).max() == 0:
        return dict(constant=True)
    pv = ct.population_value(X, S, world, bins, place=False)
    out.update({k: pv[k] for k in ('median_r_active', 'mean_r_active', 'median_r_shuffle_active', 'repetition_floored',
                                   'n_active', 'n_valid', 'n_units')})
    cls, g, nc = rc.latent_arrays(world, dec_lat, S)
    path = np.repeat(np.arange(n), T1)
    dm = rc.distinction_measures(X, X, cls, g, path, nc, boot=False)
    out.update({f'{dec_lat}_{k}': dm.get(k) for k in ('acc_TT', 'chance', 'n_classes', 'n_groups')})
    if fold:
        gap = rp.aliasing_gap(X, world.pose[S, :2], fold)
        out.update(aliasing_gap=gap, fold_index=1 - gap if np.isfinite(gap) else float('nan'))
    return out


def oracle_bound(world, key, st, ac):
    exp, rel, seeds, bins_lat, dec_lat, fold = WORLDS[key]
    obs = world.observe(st, ac, bridge.HELDOUT_STREAM)
    res = oracle.run(world, WALK, st, obs, latents=['position', dec_lat], ks=(1,), chunk=50)
    L = world.latents[dec_lat]
    nlab = {b: len(np.unique(np.asarray(L.label)[np.asarray(L.base) == b])) for b in np.unique(L.base)}
    multi = np.array([nlab[b] >= 2 for b in np.asarray(L.base)])[st]
    bd = res[dec_lat]['bound']
    return res['position']['post'], dict(bound_mean=float(bd.mean()), bound_lookalike=float(bd[multi].mean()),
                                         n_lookalike_steps=int(multi.sum()), n_steps=int(bd.size))


def sr_cells(M, world):
    cell = world.latents['position'].label
    return successor.cell_columns(M, cell, world.latents['position'].K)


# ================================================================ stages
def _meta(world, extra=None):
    return dict(spec_hash=world.spec_hash(), world_name=world.name, n_paths=N_PATHS, T=T, gamma=GAMMA, alpha=ALPHA,
                heldout_key=[bridge.HELDOUT_STREAM], script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                **(extra or {}))


def _write(f, row):
    row['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with open(f, 'a') as fh:
        fh.write(json.dumps(row, default=twins._jsonable) + '\n')


def stage_static(a):
    world, cfg = world_of(a.world)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'static_{a.world}.jsonl'
    if f.exists():
        raise SystemExit(f'{f} exists; a result is never overwritten')
    st, ac, phi = heldout(world)
    t0 = time.time()
    post, ob = oracle_bound(world, a.world, st, ac)
    _write(f, dict(world=a.world, model='oracle', **_meta(world), oracle=ob, **measures(world, a.world, st, post),
                   seconds=round(time.time() - t0, 1)))
    del post
    t0 = time.time()
    Mc = sr_cells(successor.policy_sr(world, WALK, GAMMA), world)
    _write(f, dict(world=a.world, model='sr_analytic', **_meta(world), **measures(world, a.world, st, Mc[st]),
                   seconds=round(time.time() - t0, 1)))
    t0 = time.time()
    _write(f, dict(world=a.world, model='input_phi', **_meta(world), **measures(world, a.world, st, phi),
                   seconds=round(time.time() - t0, 1)))
    (out / f'DONE_static_{a.world}').write_text('done\n')


def stage_learn(a):
    world, cfg = world_of(a.world, a.seed)
    if world.spec_hash() != cfg['spec_hash'] or cfg.get('source') != 'online' or cfg.get('policy') != 'random_walk':
        raise SystemExit('the run is not an online random-walk run of this world')
    B, Tp = int(cfg['batch_size']), int(cfg['path_len'])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'learn_{a.world}_s{a.seed}.jsonl'
    if f.exists():
        raise SystemExit(f'{f} exists; a result is never overwritten')
    steps = [s for s in checkpoint_steps(a.world, a.seed) if s <= (a.max_step or 10 ** 9)]
    if int(cfg['n_steps']) <= (a.max_step or 10 ** 9) and int(cfg['n_steps']) not in steps:
        steps.append(int(cfg['n_steps']))
    lay = bridge.layout(world)
    st_h, _, phi_h = heldout(world)
    bins_lat = WORLDS[a.world][3]
    comp_lab = np.asarray(world.latents[bins_lat].label)
    K = world.latents[bins_lat].K
    sr = successor_td.TabularSR(world.N, GAMMA, ALPHA)
    sf1 = successor_td.LinearSF(phi_h.shape[-1], GAMMA, ALPHA, 1)
    sfk = successor_td.LinearSF(phi_h.shape[-1], GAMMA, ALPHA, K)
    meta = _meta(world, dict(seed=a.seed, run=str(seed_dir(a.world, a.seed)), config_hash=cfg.get('config_hash'),
                             batch_size=B, path_len=Tp, train_key=['ONLINE_STREAM', a.seed, 'b'],
                             online_stream=bridge.ONLINE_STREAM, n_steps_network=int(cfg['n_steps'])))
    hb = out / f'learn_{a.world}_s{a.seed}.heartbeat'
    t0 = time.time()
    b = 0
    for target in steps:
        while b < target:
            b += 1
            st, phi = training_batch(world, lay, a.seed, b, B, Tp)
            sr.update(st)
            sf1.update(phi)
            sfk.update(phi, comp_lab[st])
        for name, H in (('sr_td', lambda: sr_cells(sr.M, world)[st_h]), ('sf_single', lambda: sf1.code(phi_h)),
                        ('sf_multi', lambda: sfk.code(phi_h, comp_lab[st_h]))):
            _write(f, dict(world=a.world, model=name, step=target, paths_seen=target * B, **meta,
                           **measures(world, a.world, st_h, H()), seconds=round(time.time() - t0, 1)))
        hb.write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} step {target}\n')
    np.savez_compressed(out / f'learn_{a.world}_s{a.seed}_final.npz', M=sr.M, W_single=sf1.W, W_multi=sfk.W,
                        step=b)
    (out / f'DONE_learn_{a.world}_s{a.seed}').write_text('done\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('static', 'learn'))
    ap.add_argument('--world', choices=tuple(WORLDS), required=True)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--max-step', type=int, default=None, help='stop learning at this update (default: n_steps)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.stage == 'static':
        stage_static(a)
    else:
        stage_learn(a)


if __name__ == '__main__':
    main()
