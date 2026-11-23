#!/usr/bin/env python3
"""Figure 6, the two animal regimes: A1 (morph track), A2 (parallel and radial compartments) and both on one
delay axis (A5). Every network statistic is the statistic the models received in twins.py, computed on the same
worlds, so the successor representation (SR) and the Bayesian hidden-state model are the controls.

    figure6.py models   --out DIR                                   model counterparts (A1 extremes, A2 rates)
    figure6.py network  --experiment A1|A2 --tag TAG --run-dir RUN [--step final|0] --out DIR
    figure6.py untrained --experiment A1|A2 --tag TAG --seed S --out DIR   (the map at initialisation)
    figure6.py figure   --networks DIR --models DIR --twins DIR --out DIR

Network population. Hidden states on held-out paths (bridge.HELDOUT_STREAM; A1 on the imaging world, whose
paths contain the 50% intermediate trials of the paper's imaging sessions; A2 on the network's own world and
policy). A unit that takes negative values enters as its positive and negative parts.

Statistics (one per regime, the papers' own):
  A1  normalised similarity fraction (SF) per shared morph value; SF at shared 0.25; distance (RMSE) of the
      normalised curve to each model curve; repetition index between the S~=0 and S~=1 rate maps over the 45
      track bins (the A5 ordinate).
  A2  floored repetition index across the compartments (the A5 ordinate); Spearman rho between the network's
      cell-by-cell representational similarity matrix and each model's.
Effect sizes (95% t-interval over seeds; pairs share the network seed):
  E1  A1 prior: normalised SF at 0.25, frequent minus rare.
  E2  A1 model: D(SR rows) minus D(Bayes of the network's prior), per prior.
  E3  A2 arrangement: repetition, parallel minus radial (full head direction).
  E4  A2 heading in the radial arrangement: constant minus full.
  E5  A2 heading in the parallel arrangement: constant minus full (the oracle predicts 0).
  E6  A2 proposed experiment: shared odour minus identity odour.
  E7  A5: Spearman rho between the oracle's delay (discriminating lag, median at payoff) and the split learning
      made (repetition at initialisation minus trained, per seed) across the A1 and A2 worlds; 95% bootstrap
      interval over seeds and an exact permutation p over worlds. Predicted negative.
Every effect is reported at initialisation, after training and as their difference (see the figure section).

Peak memory (stated before launch): A1 trial vectors 2,400 trials x 45 bins x 1,000 units x 4 bytes = 432 MB,
one batch of hidden states 25 x 1,000 x 500 x 4 = 50 MB; A2 per-cell sums under 5 MB. Under 1 GB.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from project7_retention.analysis import twins
from project7_retention.pomdp import layouts

CONF = 0.95
A1_TAGS = ('morph_rare', 'morph_frequent')
A2_TAGS = ('compartments_full', 'compartments_const', 'radial_full', 'radial_const', 'odour_identity', 'odour_shared')
A2_KEY = {'compartments_full': 'compartments_full', 'compartments_const': 'compartments_const',
          'radial_full': 'radial_full', 'radial_const': 'radial_const',
          'odour_identity': 'odour_identity', 'odour_shared': 'odour_shared'}       # tag -> twins.A2_WORLDS key
N_PATHS, T_PATH = 200, 1000


# ---------------------------------------------------------------- statistics
def t_ci(x, conf=CONF) -> dict:
    """Mean and t-interval of the finite values of x (over seeds)."""
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    n = len(x)
    if n < 2:
        return dict(mean=float(x.mean()) if n else float('nan'), lo=float('nan'), hi=float('nan'), n=n)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), n=n)


def paired(a: dict, b: dict) -> dict:
    """t_ci of a[s] - b[s] over the seeds present in both, with the seeds used."""
    seeds = sorted(set(a) & set(b))
    return dict(t_ci([a[s] - b[s] for s in seeds]), seeds=seeds)


def rho_boot(x: list, y_by_seed: list, n_boot=10_000, seed=0, conf=CONF) -> dict:
    """Spearman rho between x (one value per world) and the per-world seed mean of y, with a bootstrap interval
    that resamples the seeds within each world. y_by_seed: one list of seed values per world."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    ys = [np.asarray(v, float) for v in y_by_seed]
    rho = stats.spearmanr(x, [v.mean() for v in ys]).statistic
    boot = np.array([stats.spearmanr(x, [rng.choice(v, len(v)).mean() for v in ys]).statistic
                     for _ in range(n_boot)])
    boot = boot[np.isfinite(boot)]
    if not np.isfinite(rho) or not len(boot):
        return dict(rho=float('nan'), lo=float('nan'), hi=float('nan'), n_worlds=len(x), n_boot=0,
                    note='undefined: the per-world values are constant')
    m = [v.mean() for v in ys]
    perms = (itertools.permutations(range(len(x))) if len(x) <= 8 else
             (rng.permutation(len(x)) for _ in range(10_000)))
    null = np.array([stats.spearmanr(x, [m[i] for i in q]).statistic for q in perms])
    return dict(rho=float(rho), lo=float(np.quantile(boot, (1 - conf) / 2)), hi=float(np.quantile(boot, (1 + conf) / 2)),
                n_worlds=len(x), n_boot=int(len(boot)),
                perm_p_one_sided_positive=float(np.mean(null >= rho - 1e-12)),
                perm_p_one_sided_negative=float(np.mean(null <= rho + 1e-12)),
                note='bootstrap: seeds resampled within worlds (seed noise, worlds fixed); permutation: world labels '
                     'permuted (generalisation over worlds). Null size measured: 0.065 and 0.05 for delays '
                     '(0, 0, 1, 5, 5, 5), 200 draws.')


def split_parts(h: np.ndarray, signed: bool) -> np.ndarray:
    return np.concatenate([np.maximum(h, 0), np.maximum(-h, 0)], -1) if signed else h


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


# ---------------------------------------------------------------- networks
def load_core(run_dir: Path, step='final'):
    from project7_retention.analysis.symmetry_part1 import load_network
    return load_network(Path(run_dir), step)


def untrained_core(world, seed: int):
    """The network at initialisation, built as train.py builds it (init rule 'seed', k = 5, 500 units)."""
    from project7_retention.training import bridge, train
    lay = bridge.layout(world)
    net = train.build_net(lay.obs_dim, lay.act_dim, 5, 500, train.init_seed('seed', int(seed)))
    core = net.core if hasattr(net, 'core') else net
    core.eval()
    return core


def held_out_paths(world, policy='random_walk', n=N_PATHS, T=T_PATH):
    from project7_retention.training import bridge
    if policy == 'random_walk':
        return bridge.paths(world, n, T, (bridge.HELDOUT_STREAM,))
    from project7_retention import rodent
    return rodent.policy_paths(world, n, T, (bridge.HELDOUT_STREAM,), policy=policy)


def hidden_batches(core, world, st, ac, batch=25):
    """Yield (lo, states (b, Tl), hidden (b, Tl, H) float32) for the paths st, ac, encoded as train.py encodes
    them (bridge.encode, held-out observation noise)."""
    import torch
    from project7_retention.training import bridge
    lay = bridge.layout(world)
    torch.manual_seed(0)
    with torch.no_grad():
        for lo in range(0, len(st), batch):
            enc = bridge.encode(world, lay, st[lo:lo + batch], ac[lo:lo + batch], bridge.HELDOUT_STREAM, lo // batch)
            parts = []
            if enc['u8'] is not None:
                parts.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
            if enc['extra'] is not None:
                parts.append(enc['extra'])
            _, h, _ = core(torch.from_numpy(np.concatenate(parts, -1)), torch.from_numpy(enc['act']))
            h = h.numpy().astype(np.float32)
            yield lo, st[lo:lo + batch, :h.shape[1]], h


# ---------------------------------------------------------------- A1
def a1_trial_vectors(test, st, batches, signed=None):
    """(V (trials, bins, units), shared level per trial): activity averaged per track bin of every complete
    trial (twins._trials). `batches` yields (lo, states, hidden); signed None decides from the first batch."""
    p = test.params
    nd, nt = p['dark_bins'], p['track_bins']
    pos = test.latents['position'].label
    shared = test.latents['shared'].label
    V, lev = [], []
    for lo, sb, h in batches:
        if signed is None:
            signed = bool(h.min() < 0)
        h = split_parts(h, signed)
        for i, s0, s1 in twins._trials(test, sb):
            b = pos[sb[i, s0:s1 + 1]]
            on = b >= nd
            acc = np.zeros((nt, h.shape[-1]), np.float32)
            cnt = np.bincount(b[on] - nd, minlength=nt).astype(np.float32)
            np.add.at(acc, b[on] - nd, h[i, s0:s1 + 1][on])
            V.append(acc / np.maximum(cnt, 1)[:, None])
            lev.append(int(shared[sb[i, s0]]))
    return np.stack(V), np.array(lev), signed


def a1_measures(V, lev, model_curves: dict) -> dict:
    """SF curve, normalised curve, SF at 0.25, distance to each model curve, extremes repetition."""
    sf = twins.similarity_fraction(V.reshape(len(V), -1), lev)
    curve = [float(sf[lev == k].mean()) for k in range(5)]
    norm = twins.normalised(curve)
    maps = np.stack([V[lev == 0].mean(0).T, V[lev == 4].mean(0).T], 1)              # (units, 2, bins)
    return dict(sf_by_shared=curve, normalised=norm.tolist(), sf025=float(norm[1]), stepness=twins.stepness(curve),
                distance={k: rmse(norm, c) for k, c in model_curves.items()},
                repetition=twins.repetition_index(maps)['ordered'],
                repetition_unfloored=twins.repetition_index(maps, None)['ordered'],
                n_trials_per_level=np.bincount(lev, minlength=5).tolist())


def a1_model_curves(a1_doc: dict, prior: str) -> dict:
    """Normalised model SF curves for a network trained on `prior` (from twins a1.json)."""
    other = 'frequent' if prior == 'rare' else 'rare'
    p, q = a1_doc['priors'][prior]['sf'], a1_doc['priors'][other]['sf']
    return dict(bayes_own=p['bayes']['normalised'], bayes_other=q['bayes']['normalised'],
                sr_rows=p['sr_rows']['normalised'], sr_eig=p['sr_eig']['normalised'])


def a1_model_repetition() -> dict:
    """Extremes repetition (S~=0 against S~=1 maps over the track bins) of the three model populations, per prior:
    Bayes units are (bin, morph), active only at their bin with the oracle's morph posterior (40 imaging paths of
    1,000 steps, seed 11); the SR rows and split eigenvectors are exact, averaged over the five jitter values."""
    from project7_retention.models import successor
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    out = {}
    test = layouts.make_morph_track('imaging')
    nd, nt = test.params['dark_bins'], test.params['track_bins']
    M25 = len(test.latents['morph'].values)
    st, ac = test.sample_paths(RandomWalk(), 40, T_PATH, 11)
    obs = test.observe(st, ac, 11)
    for pr in ('rare', 'frequent'):
        w = layouts.make_morph_track(pr)
        res = oracle.run(w, WALK, st, obs, latents=['morph'], ks=(1,))
        post = res['morph']['post']
        # Bayes population: one unit per (bin, morph), active only at its bin
        V, lev = [], []
        for i, s0, s1 in twins._trials(test, st):
            b = test.latents['position'].label[st[i, s0:s1 + 1]]
            on = b >= nd
            acc = np.zeros((nt, nt * M25))
            for x in range(nt):
                sel = on & (b == nd + x)
                if sel.any():
                    acc[x, x * M25:(x + 1) * M25] = post[i, s0:s1 + 1][sel].mean(0)
            V.append(acc)
            lev.append(int(test.latents['shared'].label[st[i, s0]]))
        V, lev = np.stack(V), np.array(lev)
        maps_b = np.stack([V[lev == 0].mean(0).T, V[lev == 4].mean(0).T], 1)
        Msr = successor.policy_sr(w, WALK, twins.GAMMA)
        U, _ = successor.eigen_code(Msr, twins.N_EIG)
        Up = np.concatenate([np.maximum(U, 0), np.maximum(-U, 0)], 1)
        idx = (nd + np.arange(nt))[:, None] * M25 + np.arange(M25)[None, :]
        rep = {'bayes': twins.repetition_index(maps_b)['ordered']}
        for key, code in (('sr_rows', Msr), ('sr_eig', Up)):
            lvl = [code[idx[:, k * 5:(k + 1) * 5]].mean(1) for k in (0, 4)]         # (bins, units), jitter-uniform
            rep[key] = twins.repetition_index(np.stack([lvl[0].T, lvl[1].T], 1))['ordered']
        out[pr] = dict(rep, n_trials=int(len(lev)))
    return out


# ---------------------------------------------------------------- A2
def a2_network_rates(world, batches, signed=None):
    C = world.latents['position'].K
    cell = world.latents['position'].label
    sums, cnt = None, np.zeros(C)
    for lo, sb, h in batches:
        if signed is None:
            signed = bool(h.min() < 0)
        h = split_parts(h, signed)
        c = cell[sb].ravel()
        if sums is None:
            sums = np.zeros((C, h.shape[-1]))
        np.add.at(sums, c, h.reshape(-1, h.shape[-1]))
        cnt += np.bincount(c, minlength=C)
    return sums / np.maximum(cnt, 1)[:, None], cnt, signed


def a2_measures(world, latent, rate, model_rates: dict) -> dict:
    bins = twins.aligned_bins(world, latent)
    K = bins.shape[0]
    units = bins.ravel()
    maps = np.stack([rate[bins[k]].T for k in range(K)], 1)
    rep = twins.repetition_index(maps)
    iu = np.triu_indices(len(units), 1)
    net = np.corrcoef(rate[units])[iu]
    rsa = {k: float(stats.spearmanr(net, np.corrcoef(r[units])[iu], nan_policy='omit').statistic)
           for k, r in model_rates.items()}
    return dict(repetition=rep['ordered'], repetition_sd=rep['ordered_sd'], n_units=rep['n_units'],
                pairs=rep['pairs'], repetition_unfloored=twins.repetition_index(maps, None)['ordered'], rsa=rsa)


def a2_models(out: Path):
    """Model rate maps (random walk, the same 200 paths x 1,000 steps, seed 0, as twins.run_a2) per A2 world."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    for tag in A2_TAGS:
        family, kw, lat = twins.A2_WORLDS[A2_KEY[tag]]
        w = layouts.make(family, **kw)
        st, ac = w.sample_paths(RandomWalk(), N_PATHS, T_PATH, 0)
        res = oracle.run(w, WALK, st, w.observe(st, ac, 0), latents=['position'], ks=(1,), chunk=50)
        count, b, s, e, _ = twins.model_rates(w, st, res['position']['post'])
        np.savez_compressed(out / f'a2_rates_{tag}.npz', bayes=b, sr_rows=s, sr_eig=e, count=count,
                            spec_hash=w.spec_hash())
        del res


# ---------------------------------------------------------------- per-network driver
def world_of(experiment, tag):
    from project7_retention.training import bridge
    doc = json.load(open(Path(__file__).resolve().parents[1] / 'predictions' / f'{experiment}.json'))
    entry = doc['entries'][tag]
    return bridge.world_from_entry(entry['document']), entry['training'].get('policy', 'random_walk')


def measure(experiment, tag, core, policy, models_dir: Path, twins_dir: Path) -> dict:
    world, _ = world_of(experiment, tag)
    if experiment == 'A1':
        prior = world.params['prior']
        test = layouts.make_morph_track('imaging', sigma=world.params['sigma'])
        st, ac = held_out_paths(test)
        V, lev, signed = a1_trial_vectors(test, st, hidden_batches(core, test, st, ac))
        a1_doc = json.load(open(Path(twins_dir) / 'a1.json'))
        return dict(a1_measures(V, lev, a1_model_curves(a1_doc, prior)), prior=prior, signed=signed)
    lat = twins.A2_WORLDS[A2_KEY[tag.removesuffix('_rodent')]][2]
    st, ac = held_out_paths(world, policy)
    rate, cnt, signed = a2_network_rates(world, hidden_batches(core, world, st, ac))
    z = np.load(Path(models_dir) / f"a2_rates_{tag.removesuffix('_rodent')}.npz")
    if str(z['spec_hash']) != world.spec_hash():
        raise ValueError(f'{tag}: model rates are for another world')
    return dict(a2_measures(world, lat, rate, {k: z[k] for k in ('bayes', 'sr_rows', 'sr_eig')}), signed=signed,
                visits=int(cnt.sum()))


# ---------------------------------------------------------------- figure
# Effects are reported three ways, paired by network seed: at the trained checkpoint, at initialisation (the
# map of the untrained network, which already reflects what the inputs tell apart: the zero point), and their
# difference (what learning changed). The dry run on untrained networks (2026-11-20, fig6_20261120/
# figure_untrained) showed that E2, E3, E4 and the delay correlation of repetition are already non-zero at
# initialisation, so the claim rests on the learning differences.
A5_WORLDS = (('A1', 'morph_rare'), ('A1', 'morph_frequent'), ('A2', 'compartments_full'),
             ('A2', 'compartments_const'), ('A2', 'odour_identity'), ('A2', 'odour_shared'))


def load_networks(d: Path) -> list:
    return [json.load(open(p)) for p in sorted(Path(d).glob('*.json'))]


def by_seed(rows, experiment, tag, step, key):
    return {r['seed']: r['measures'][key] for r in rows
            if r['experiment'] == experiment and r['tag'] == tag and r['step'] == step}


def contrasts(rows, step) -> dict:
    """Per-seed values of every effect at one checkpoint: name -> {seed: value}."""
    out = {}
    rare, freq = by_seed(rows, 'A1', 'morph_rare', step, 'sf025'), by_seed(rows, 'A1', 'morph_frequent', step, 'sf025')
    out['E1_A1_prior_sf025_frequent_minus_rare'] = {s: freq[s] - rare[s] for s in set(rare) & set(freq)}
    for pr, tag in (('rare', 'morph_rare'), ('frequent', 'morph_frequent')):
        d = by_seed(rows, 'A1', tag, step, 'distance')
        out[f'E2_A1_{pr}_D_sr_minus_D_bayes'] = {s: v['sr_rows'] - v['bayes_own'] for s, v in d.items()}
        out[f'E2b_A1_{pr}_D_bayes_other_minus_D_bayes_own'] = {s: v['bayes_other'] - v['bayes_own'] for s, v in d.items()}
    for pol in ('', '_rodent'):
        name = 'random_walk' if not pol else 'rodent'
        rep = {t: by_seed(rows, 'A2', t + pol, step, 'repetition') for t in A2_TAGS}
        for e, a, b in (('E3_A2_parallel_minus_radial', 'compartments_full', 'radial_full'),
                        ('E4_A2_radial_const_minus_full', 'radial_const', 'radial_full'),
                        ('E5_A2_parallel_const_minus_full', 'compartments_const', 'compartments_full'),
                        ('E6_A2_odour_shared_minus_identity', 'odour_shared', 'odour_identity')):
            out[f'{e}_{name}'] = {s: rep[a][s] - rep[b][s] for s in set(rep[a]) & set(rep[b])}
    return out


def a5_axis(rows, a1_doc, twins_a2, mrep, step, init_step) -> list:
    """One entry per A5 world: the oracle delay (discriminating lag, median at payoff onsets), the repetition per
    seed at the trained and initial checkpoints, their difference (the split learning made), and the models."""
    axis = []
    for exp, tag in A5_WORLDS:
        if exp == 'A1':
            pr = tag.split('_')[1]
            delay = a1_doc['priors'][pr]['oracle_training_paths']['morph']['delay']['discriminating']['median']
            models = mrep[pr]
        else:
            delay = twins_a2[tag]['oracle']['delay']['discriminating']['median']
            models = {k: twins_a2[tag]['models'][k]['repetition']['ordered'] for k in ('bayes', 'sr_rows', 'sr_eig')}
        tr, ini = by_seed(rows, exp, tag, step, 'repetition'), by_seed(rows, exp, tag, init_step, 'repetition')
        axis.append(dict(world=tag, delay=delay, trained=tr, init=ini,
                         split={s: ini[s] - tr[s] for s in set(tr) & set(ini)}, models=models))
    return axis


def figure(networks: Path, models: Path, twins_dir: Path, out: Path, step='final', init_step='0'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = load_networks(networks)
    a1 = json.load(open(twins_dir / 'a1.json'))
    mrep = json.load(open(models / 'a1_model_repetition.json'))
    tw = {t: json.load(open(twins_dir / f'{A2_KEY[t]}.json')) for t in A2_TAGS}
    ct, ci0 = contrasts(rows, step), contrasts(rows, init_step)
    eff = {}
    for k in ct:
        learn = {s: ct[k][s] - ci0[k][s] for s in set(ct[k]) & set(ci0[k])}
        eff[k] = dict(trained=dict(t_ci(list(ct[k].values())), seeds=sorted(ct[k])),
                      init=dict(t_ci(list(ci0[k].values())), seeds=sorted(ci0[k])),
                      learning=dict(t_ci(list(learn.values())), seeds=sorted(learn)))
    axis = a5_axis(rows, a1, tw, mrep, step, init_step)
    have = [a for a in axis if len(a['split']) >= 2]
    e7 = (rho_boot([a['delay'] for a in have], [list(a['split'].values()) for a in have]) if len(have) >= 3
          else dict(rho=float('nan'), note='fewer than 3 worlds with trained and initial networks'))
    hv0 = [a for a in axis if len(a['init']) >= 2]
    e7_init = (rho_boot([a['delay'] for a in hv0], [list(a['init'].values()) for a in hv0]) if len(hv0) >= 3
               else dict(rho=float('nan')))
    weak = a1['discriminability']['bayes']['rmse_rare_vs_frequent']
    stats_doc = dict(step=step, init_step=init_step, effects=eff,
                     E7_A5_rho_delay_vs_learned_split=e7, E7_init_rho_delay_vs_repetition_at_init=e7_init,
                     a5_axis=axis, a1_bayes_rmse_rare_vs_frequent=weak, n_network_rows=len(rows),
                     sources=dict(networks=str(networks), models=str(models), twins=str(twins_dir)))
    (out / 'figure6_stats.json').write_text(json.dumps(stats_doc, indent=1, default=float))
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    x = [0, 0.25, 0.5, 0.75, 1]
    for pr, tag, c in (('rare', 'morph_rare', 'C0'), ('frequent', 'morph_frequent', 'C3')):
        for st_, ls, lab in ((step, '-', 'trained'), (init_step, ':', 'initial')):
            cs = np.array([r['measures']['normalised'] for r in rows if r['tag'] == tag and r['step'] == st_])
            if len(cs):
                ci = [t_ci(cs[:, j]) for j in range(5)]
                ax[0].errorbar(x, [q['mean'] for q in ci], yerr=[[q['mean'] - q['lo'] for q in ci],
                               [q['hi'] - q['mean'] for q in ci]], color=c, ls=ls, marker='o', ms=3,
                               label=f'networks {lab}, {pr} (n = {len(cs)})')
        ax[0].plot(x, a1['priors'][pr]['sf']['bayes']['normalised'], '--', color=c, lw=1, label=f'Bayes, {pr}')
    ax[0].plot(x, a1['priors']['rare']['sf']['sr_rows']['normalised'], color='k', lw=0.8, label='SR rows')
    ax[0].set(xlabel='shared morph value', ylabel='normalised SF', title='a  A1 morph track')
    ax[0].legend(fontsize=5)
    for i, t in enumerate(A2_TAGS):
        for st_, off, mk in ((init_step, -0.1, 'o'), (step, 0.1, 's')):
            v = list(by_seed(rows, 'A2', t, st_, 'repetition').values())
            if v:
                q = t_ci(v)
                ax[1].scatter([i + off] * len(v), v, s=6, color='C0', alpha=0.5)
                ax[1].errorbar([i + off], [q['mean']], yerr=[[q['mean'] - q['lo']], [q['hi'] - q['mean']]],
                               color='C0', marker=mk, mfc='white' if st_ == init_step else 'C0',
                               label=('initial' if st_ == init_step else 'trained') if i == 0 else None)
        m = tw[t]['models']
        ax[1].scatter([i - 0.3], [m['bayes']['repetition']['ordered']], marker='x', color='C2', label='Bayes' if i == 0 else None)
        ax[1].scatter([i - 0.3], [m['sr_rows']['repetition']['ordered']], marker='+', color='C1', label='SR rows' if i == 0 else None)
    ax[1].axhline(0.48, ls=':', color='grey', lw=0.8, label='Spiers et al. 2015 (n = 104 cells)')
    ax[1].set_xticks(range(len(A2_TAGS)))
    ax[1].set_xticklabels(A2_TAGS, rotation=30, ha='right', fontsize=7)
    ax[1].set(ylabel='repetition index', title='b  A2 compartments (random walk)')
    ax[1].legend(fontsize=5)
    for a in axis:
        for key, mk, col in (('init', 'o', 'grey'), ('trained', 's', 'C0')):
            v = list(a[key].values())
            if v:
                q = t_ci(v)
                ax[2].errorbar([a['delay']], [q['mean']], yerr=[[q['mean'] - q['lo']], [q['hi'] - q['mean']]],
                               marker=mk, color=col, mfc='white' if key == 'init' else col)
        ax[2].annotate(a['world'], (a['delay'], (t_ci(list(a['init'].values()))['mean'] if a['init'] else 0)), fontsize=5)
        ax[2].scatter([a['delay']], [a['models']['bayes']], marker='x', color='C2')
        ax[2].scatter([a['delay']], [a['models']['sr_rows']], marker='+', color='C1')
    ax[2].set_xscale('symlog', linthresh=1)
    ax[2].set(xlabel="ideal observer's delay to payoff (steps)", ylabel='repetition index',
              title='c  A5: both regimes, initial (open) and trained (filled)')
    names = [k for k in eff if 'rodent' not in k or eff[k]['learning']['n']]
    for i, k in enumerate(names):
        for key, dy, col in (('init', -0.2, 'grey'), ('trained', 0.0, 'k'), ('learning', 0.2, 'C3')):
            q = eff[k][key]
            if np.isfinite(q['mean']) and np.isfinite(q['lo']):
                ax[3].errorbar([q['mean']], [i + dy], xerr=[[q['mean'] - q['lo']], [q['hi'] - q['mean']]], marker='o',
                               ms=3, color=col, label=key if i == 0 else None)
    if np.isfinite(e7.get('rho', np.nan)):
        ax[3].errorbar([e7['rho']], [len(names)], xerr=[[e7['rho'] - e7['lo']], [e7['hi'] - e7['rho']]], marker='D', color='C3')
    ax[3].axvline(0, color='grey', lw=0.8)
    ax[3].set_yticks(range(len(names) + 1))
    ax[3].set_yticklabels(names + ['E7 rho(delay, learned split)'], fontsize=5)
    ax[3].set(xlabel='effect, 95% CI over seeds', title='d  effects: initial, trained, learning')
    ax[3].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(out / 'figure6.png', dpi=150)
    plt.close(fig)
    (out / 'figure6_legend.txt').write_text(legend(stats_doc))
    return stats_doc


def legend(s) -> str:
    w = s['a1_bayes_rmse_rare_vs_frequent']
    return (
        'Figure 6. The two animal regimes in one predictive learner. (a) A1, the morph track of Plitt and Giocomo '
        '(2021): normalised similarity fraction (SF) against the shared morph value, networks at initialisation '
        '(dotted) and after training (solid) under the rare and the frequent prior (mean and 95% confidence '
        'interval over 5 seeds), with the Bayesian hidden-state model of each prior and the successor '
        'representation (SR) computed on the same world. Limitation: the twin separates the two priors weakly; the '
        f'Bayesian SF curves of the two priors differ by an RMSE of {w:.3f} (normalised units), so the prior '
        'contrast (E1) has little room and a null there is weak evidence. (b) A2, parallel and radial compartments '
        '(Spiers et al. 2015; Grieves et al. 2016; Harland et al. 2017) and the proposed odour experiment: '
        'repetition index per network (points), initial (open) and trained (filled), mean and 95% CI, with the '
        'Bayesian and SR values on the same worlds. (c) Both regimes on one axis: repetition against the ideal '
        "observer's delay from the last discriminating view to the payoff. At initialisation repetition already "
        'follows what the inputs tell apart (the zero point); the test is the split learning adds. (d) Effect sizes '
        'with 95% CIs over seeds, paired by seed: at initialisation, after training, and their difference (what '
        'learning changed); E7 is the Spearman rho between delay and the learned split (initial minus trained '
        'repetition), with a bootstrap interval over seeds. Falsifying outcome: the claim fails if learning splits '
        "the distinction no less where the ideal observer's delay is long than where it is immediate (the E7 "
        'interval includes zero or lies above it).')


# ---------------------------------------------------------------- collect trained networks
def entry_index() -> dict:
    """(experiment, spec_hash, policy) -> tag for the A1 and A2 prediction entries."""
    idx = {}
    for exp in ('A1', 'A2'):
        doc = json.load(open(Path(__file__).resolve().parents[1] / 'predictions' / f'{exp}.json'))
        for tag, e in doc['entries'].items():
            idx[(exp, e['document']['spec_hash'], e['training'].get('policy', 'random_walk'))] = tag
    return idx


def collect(mirrors: list, out: Path, models: Path, twins_dir: Path, beat=None) -> list:
    """Measure every finished A1/A2 network under the mirror roots (<root>/runs/<A1|A2>/<hash>/seed_<s>/ with
    ckpt_final.pt) at the trained and the initial checkpoint; skip results that exist. Returns written paths."""
    beat = beat or (lambda s: None)
    idx, written = entry_index(), []
    for root in mirrors:
        for exp in ('A1', 'A2'):
            for d in sorted(Path(root).glob(f'runs/{exp}/*/seed_*')):
                if not (d / 'ckpt_final.pt').exists() or not (d / 'config.json').exists():
                    continue
                cfg = json.load(open(d / 'config.json'))
                tag = idx.get((exp, cfg['spec_hash'], cfg.get('policy', 'random_walk')))
                if tag is None:
                    continue
                for step in ('final', '0'):
                    path = out / f"{exp}_{tag}_seed{int(cfg['seed'])}_{step}.json"
                    if path.exists() or not (d / f'ckpt_{step}.pt').exists():
                        continue
                    beat(f'{exp} {tag} seed {cfg["seed"]} step {step}')
                    core, _ = load_core(d, step)
                    world, policy = world_of(exp, tag)
                    t0 = time.time()
                    m = measure(exp, tag, core, policy, models, twins_dir)
                    path.write_text(json.dumps(dict(experiment=exp, tag=tag, seed=int(cfg['seed']), step=step,
                                                    policy=policy, run_dir=str(d), measures=m,
                                                    seconds=round(time.time() - t0, 1)), indent=1, default=float))
                    written.append(str(path))
    return written


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('models', 'network', 'untrained', 'figure', 'collect'))
    ap.add_argument('--mirrors', nargs='*', default=[])
    ap.add_argument('--experiment', choices=('A1', 'A2'))
    ap.add_argument('--tag')
    ap.add_argument('--run-dir')
    ap.add_argument('--step', default='final')
    ap.add_argument('--init-step', default='0', help="figure: the initial checkpoint ('0', or 'untrained')")
    ap.add_argument('--seed', type=int)
    ap.add_argument('--models', default=None)
    ap.add_argument('--twins', default=None)
    ap.add_argument('--networks', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'models':
        (out / 'a1_model_repetition.json').write_text(json.dumps(a1_model_repetition(), indent=1))
        a2_models(out)
        return
    if a.mode == 'collect':
        print('\n'.join(collect(a.mirrors, out, Path(a.models), Path(a.twins))))
        return
    if a.mode == 'figure':
        figure(Path(a.networks), Path(a.models), Path(a.twins), out, a.step, a.init_step)
        return
    if a.mode == 'network':
        core, cfg = load_core(Path(a.run_dir), a.step)
        world, policy = world_of(a.experiment, a.tag)
        if cfg['spec_hash'] != world.spec_hash():
            raise ValueError('the network was trained on another world')
        seed, step = int(cfg['seed']), str(a.step)
    else:
        world, policy = world_of(a.experiment, a.tag)
        core, seed, step = untrained_core(world, a.seed), int(a.seed), 'untrained'
    path = out / f'{a.experiment}_{a.tag}_seed{seed}_{step}.json'
    if path.exists():
        raise SystemExit(f'{path} exists; a result is never overwritten')
    t0 = time.time()
    m = measure(a.experiment, a.tag, core, policy, Path(a.models), Path(a.twins))
    path.write_text(json.dumps(dict(experiment=a.experiment, tag=a.tag, seed=seed, step=step, policy=policy,
                                    run_dir=a.run_dir, measures=m, seconds=round(time.time() - t0, 1)),
                               indent=1, default=float))
    print(path)


if __name__ == '__main__':
    main()
