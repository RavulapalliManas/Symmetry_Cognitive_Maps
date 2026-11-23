#!/usr/bin/env python3
"""Faithful Carpenter et al. 2015 twin: corridor start against uniform start, paired by seed, the between-compartment
r per checkpoint with matched room steps (registration: project7_retention/predictions/T_carpenter_faithful.json).
The measure is carpenter_twin.population_value (Carpenter's per-unit Pearson r over equivalent bins, heading-balanced
maps, active units, rule v2), unchanged; this module adds the pairing, the matching and the refutation rule.

Matching. Visits per bin move r (M6 at 11 visits per bin: step-0 r 0.55-0.69; L4 at 245: 0.94), and the corridor
start puts fewer steps in the rooms than the uniform start. For each seed pair and checkpoint, the room steps of the
condition with more of them are subsampled without replacement (generator seed MATCH_SEED, the pair's seed and the
step) to the count of the other, before the maps are made. In the code the control is the 'uniform' slot. The place-unit secondary of carpenter_twin is not computed
here (its shuffle on 200,000 room steps x 100 shifts is too slow); the active-unit median is the registered value.

Worlds: the corridor-start world (history_twins.make_carpenter, side 6, stub 7, link 7, start 'link') against the
ring control (carpenter_ring.make_carpenter_ring, side 6, link 11), in which the room swap is a symmetry of the whole
world (exact room bound 0.5). Paths: repchange.run_paths with the networks' training policy (the random walk; the
rodent policy reads walls from the planar grid and breaks the ring's symmetry), key (bridge.HELDOUT_STREAM,), N_PATHS
paths of T steps from each world's own start; hidden states from repchange.hidden_many, torch seed 0.

Refutation rule for "repetition persists without a path-integration module" (both must hold):
  (i)  at the final checkpoint, r_corridor < r_ring in at least 9 of 10 seed pairs (one-sided sign test p = 0.0107);
  (ii) Spearman rho of r_corridor against checkpoint step, over the checkpoints at step >= 2,000, is <= 0 in at least
       8 of 10 corridor-start networks.

Peak memory per job: hidden states N_PATHS x (T - k) x 500 x 4 B (50 x 3,995 x 500 x 4 = 400 MB) for one network and
checkpoint at a time, the room subset (at most 400 MB), maps (36 cells x 4 headings x 500 x 8 B), torch about 0.4 GB:
about 1.3 GB. Run with 4 BLAS threads and nice 19.

    python -m project7_retention.analysis.carpenter_faithful measure --corridor RUN --uniform RUN --out DIR --tag T
    (--uniform takes the ring control's run; the name is kept from the first design, which used a uniform start)
    python -m project7_retention.analysis.carpenter_faithful summary --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import numpy as np

from project7_retention.analysis import twins
from project7_retention.analysis.carpenter_twin import checkpoints, population_value

N_PATHS = 50
T = 4000
MATCH_SEED = 20261122
EXPERIMENT = 'T_carpenter_faithful'
REPO = Path(__file__).resolve().parents[2]
MIN_STEP_TREND = 2000


def room_rows(states, world, bins):
    """Indices of the flat states that lie in a room bin."""
    return np.flatnonzero(np.isin(world.latents['position'].label[states], bins.ravel()))


def matched_values(Ha, Sa, Hb, Sb, world_a, world_b, bins_a, bins_b, seed):
    """population_value of both conditions on equal numbers of room steps (the larger set subsampled)."""
    ia, ib = room_rows(Sa, world_a, bins_a), room_rows(Sb, world_b, bins_b)
    n = min(len(ia), len(ib))
    rng = np.random.default_rng(seed)
    if len(ia) > n:
        ia = np.sort(rng.choice(ia, n, replace=False))
    if len(ib) > n:
        ib = np.sort(rng.choice(ib, n, replace=False))
    va = population_value(Ha[ia], Sa[ia], world_a, bins_a, place=False)
    vb = population_value(Hb[ib], Sb[ib], world_b, bins_b, place=False)
    for v in (va, vb):
        v.pop('_r'), v.pop('_active')
    return va, vb, n


def verdict(final_pairs, rhos) -> dict:
    """final_pairs: [(r_corridor, r_uniform)] per seed pair; rhos: per corridor network, the Spearman rho over
    checkpoints at step >= MIN_STEP_TREND."""
    from scipy import stats
    below = int(sum(c < u for c, u in final_pairs))
    n = len(final_pairs)
    rho_le0 = int(sum(r <= 0 for r in rhos))
    return dict(n_pairs=n, n_corridor_below_uniform=below,
                sign_test_p_one_sided=float(stats.binomtest(below, n, 0.5, alternative='greater').pvalue) if n else float('nan'),
                n_rho_le0=rho_le0, n_rho=len(rhos), criterion_i=below >= 9, criterion_ii=rho_le0 >= 8,
                refuted=bool(below >= 9 and rho_le0 >= 8))


def measure_pair(corridor: Path, uniform: Path, out_file: Path, done: set, beat=None):
    from project7_retention.analysis.audit import repchange as rc
    cores = {}
    worlds = {}
    paths = {}
    for name, run in (('corridor', corridor), ('uniform', uniform)):
        core, _, cfg = rc.load_core(run, 0)
        w = rc.world_for(EXPERIMENT, cfg, REPO)
        worlds[name] = (w, twins.aligned_bins(w, 'room'), cfg)
        paths[name] = rc.run_paths(w, cfg.get('policy', 'random_walk'), N_PATHS, T)
    seed = int(worlds['corridor'][2]['seed'])
    if seed != int(worlds['uniform'][2]['seed']):
        raise ValueError('a pair must share its seed')
    steps = sorted(set(checkpoints(corridor)) & set(checkpoints(uniform)))
    steps += ['final'] if (corridor / 'ckpt_final.pt').exists() and (uniform / 'ckpt_final.pt').exists() else []
    for step in steps:
        if (seed, str(step)) in done:
            continue
        t0 = time.time()
        H, S = {}, {}
        for name, run in (('corridor', corridor), ('uniform', uniform)):
            core, _, _ = rc.load_core(run, step)
            st, ac = paths[name]
            h = rc.hidden_many([core], worlds[name][0], st, ac, 0)[0]
            S[name] = st[:, :h.shape[1]].ravel()
            H[name] = h.reshape(-1, h.shape[-1])
            del h, core
        vc, vu, n = matched_values(H['corridor'], S['corridor'], H['uniform'], S['uniform'], worlds['corridor'][0],
                                   worlds['uniform'][0], worlds['corridor'][1], worlds['uniform'][1],
                                   [MATCH_SEED, seed, 0 if step == 'final' else int(step)])
        row = dict(seed=seed, step=step, n_matched_room_steps=n, corridor=vc, uniform=vu,
                   corridor_run=str(corridor), uniform_run=str(uniform), n_paths=N_PATHS, T=T,
                   seconds=round(time.time() - t0, 1),
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        with open(out_file, 'a') as f:
            f.write(json.dumps(row) + '\n')
        del H, S
        if beat:
            beat(f'seed {seed} step {step}')


def stage_summary(a):
    from scipy import stats
    out = Path(a.out)
    rows = [json.loads(x) for f in sorted(out.glob('*.jsonl')) for x in open(f)]
    by = {}
    for r in rows:
        by.setdefault(r['seed'], {})[str(r['step'])] = r
    final_pairs, rhos, per = [], [], {}
    for seed, d in sorted(by.items()):
        xs = sorted(int(k) for k in d if k != 'final')
        rc_ = [d[str(k)]['corridor']['median_r_active'] for k in xs]
        ru_ = [d[str(k)]['uniform']['median_r_active'] for k in xs]
        late = [(k, v) for k, v in zip(xs, rc_) if k >= MIN_STEP_TREND and np.isfinite(v)]
        rho = float(stats.spearmanr(*zip(*late)).statistic) if len(late) > 2 else float('nan')
        per[seed] = dict(steps=xs, r_corridor=rc_, r_uniform=ru_, rho_corridor_late=rho)
        if 'final' in d:
            f = d['final']
            final_pairs.append((f['corridor']['median_r_active'], f['uniform']['median_r_active']))
            per[seed]['final'] = final_pairs[-1]
        if np.isfinite(rho):
            rhos.append(rho)
    res = dict(per_seed=per, verdict=verdict(final_pairs, rhos))
    json.dump(res, open(out / 'summary.json', 'w'), indent=1)
    print(json.dumps(res['verdict'], indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('measure')
    for k in ('--corridor', '--uniform', '--out', '--tag'):
        p.add_argument(k, required=True)
    p = sub.add_parser('summary')
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.stage == 'summary':
        stage_summary(a)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'{a.tag}.jsonl'
    done = {(r['seed'], str(r['step'])) for r in (json.loads(x) for x in open(f))} if f.exists() else set()
    hb = out / f'{a.tag}.heartbeat'
    measure_pair(Path(a.corridor), Path(a.uniform), f, done,
                 beat=lambda s: hb.write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + s))
    (out / f'DONE_{a.tag}').write_text('done\n')


if __name__ == '__main__':
    main()
