#!/usr/bin/env python3
"""A3 statistics for figure 6 (the cue-delay track of Sun et al. 2025), in a module separate from the frozen
figure6.py, as A_analysis_1 and cohortA_fig6_amendment1 require. Frozen by predictions/A_analysis_2.json before
any A3 network is scored.

    figure6_a3.py collect --mirrors ROOT... --out DIR        A3 networks at the final checkpoint and ckpt_0
    figure6_a3.py score --networks DIR --primary STATS --out DIR

Population: hidden states on held-out random-walk paths of the network's own world (figure6.held_out_paths,
200 paths x 1,000 steps), each unit split into its positive and negative parts when any value is negative, as in
figure6. Per network:
  maps          mean activity per unit at each (trial type, bin): states (bin, type) of the track
  repetition    twins.repetition_index (rule v2) of the near and far maps over the shared-symbol bins (the bins
                whose symbol is the same in both trial types): the A_analysis_1 A3 statistic
  pv_last_grey  Pearson r over units between the near and far population vectors at the last grey bin before the
                first reward cue (Sun et al.'s population vector correlation): the A3.json primary measure
Score:
  A3_primary    A3.json as registered: Spearman rho between extend and pv_last_grey over the 20 trained networks,
                one-sided rho > 0, permutation p over networks (10,000 draws).
  E7_secondary  A_analysis_1 as registered: E7 over the six primary worlds plus the four A3 worlds, Spearman rho of
                the oracle delay against the learned split (repetition at ckpt_0 minus final, per seed), bootstrap
                over seeds, permutation p over worlds (figure6.rho_boot).
  E7_within_A3  added in A_analysis_2 (after the original A1/A2 results were seen, before any A3 result): Spearman
                rho of delay against the learned split over the 20 A3 networks, one-sided rho < 0, permutation p
                over networks (10,000 draws), bootstrap over seeds within worlds (figure6.rho_boot, 4 worlds).
Memory: one network at a time; hidden batch 25 x 1,000 x 500 x 4 bytes = 50 MB; state sums (2L x 1,000) small.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from project7_retention.analysis import figure6 as f6
from project7_retention.analysis import twins
from project7_retention.pomdp.twin_worlds import sun_sequences

A3_TAGS = ('cue_delay_0', 'cue_delay_5', 'cue_delay_10', 'cue_delay_20')
N_PERM = 10_000


def shared_bins(extend: int) -> np.ndarray:
    near, far = sun_sequences(int(extend))
    return np.flatnonzero(np.array(near) == np.array(far))


def last_grey_bin(extend: int) -> int:
    near, _ = sun_sequences(int(extend))
    return near.index(4) - 1


def state_maps(world, batches, signed=None):
    """(maps (units, 2, bins), visits (2, bins), signed): mean activity per unit at each (type, bin)."""
    N = world.N
    sums, cnt = None, np.zeros(N)
    for lo, sb, h in batches:
        if signed is None:
            signed = bool(h.min() < 0)
        h = f6.split_parts(h, signed)
        s = sb.ravel()
        if sums is None:
            sums = np.zeros((N, h.shape[-1]))
        np.add.at(sums, s, h.reshape(-1, h.shape[-1]))
        cnt += np.bincount(s, minlength=N)
    mean = sums / np.maximum(cnt, 1)[:, None]
    L = N // 2
    maps = mean.reshape(L, 2, -1).transpose(2, 1, 0)                        # state = bin * 2 + type
    return maps, cnt.reshape(L, 2).T, signed


def a3_measures(maps, extend) -> dict:
    sb = shared_bins(extend)
    g = last_grey_bin(extend)
    rep = twins.repetition_index(maps[:, :, sb])
    pv = [float(np.corrcoef(maps[:, 0, x], maps[:, 1, x])[0, 1]) for x in range(maps.shape[2])]
    return dict(repetition=rep['ordered'], repetition_n_units=rep['n_units'], pv_last_grey=pv[g], pv_by_bin=pv,
                last_grey_bin=g, shared_bins=sb.tolist())


def measure(tag, core) -> dict:
    world, policy = f6.world_of('A3', tag)
    st, ac = f6.held_out_paths(world, policy)
    maps, visits, signed = state_maps(world, f6.hidden_batches(core, world, st, ac))
    return dict(a3_measures(maps, world.params['extend']), signed=signed, extend=world.params['extend'],
                min_visits=int(visits.min()))


def collect(mirrors, out: Path) -> list:
    """Every finished A3 network under the mirror roots, at the final checkpoint and ckpt_0; existing results
    are skipped."""
    idx = {}
    doc = json.load(open(Path(__file__).resolve().parents[1] / 'predictions' / 'A3.json'))
    for tag, e in doc['entries'].items():
        idx[(e['document']['spec_hash'], e['training'].get('policy', 'random_walk'))] = tag
    written = []
    for root in mirrors:
        for d in sorted(Path(root).glob('runs/A3/*/seed_*')):
            if not (d / 'ckpt_final.pt').exists() or not (d / 'config.json').exists():
                continue
            cfg = json.load(open(d / 'config.json'))
            tag = idx.get((cfg['spec_hash'], cfg.get('policy', 'random_walk')))
            if tag is None:
                continue
            for step in ('final', '0'):
                path = out / f"A3_{tag}_seed{int(cfg['seed'])}_{step}.json"
                if path.exists() or not (d / f'ckpt_{step}.pt').exists():
                    continue
                core, _ = f6.load_core(d, step)
                t0 = time.time()
                m = measure(tag, core)
                path.write_text(json.dumps(dict(experiment='A3', tag=tag, seed=int(cfg['seed']), step=step,
                                                run_dir=str(d), measures=m, seconds=round(time.time() - t0, 1)),
                                           indent=1, default=float))
                written.append(str(path))
    return written


def perm_spearman(x, y, n_perm=N_PERM, seed=0) -> dict:
    """Spearman rho of x against y over units (networks) with one-sided permutation p values (shuffling y)."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = stats.spearmanr(x, y).statistic
    null = np.array([stats.spearmanr(x, rng.permutation(y)).statistic for _ in range(n_perm)])
    return dict(rho=float(rho), n=int(len(x)), n_perm=n_perm,
                perm_p_one_sided_positive=float((np.sum(null >= rho - 1e-12) + 1) / (n_perm + 1)),
                perm_p_one_sided_negative=float((np.sum(null <= rho + 1e-12) + 1) / (n_perm + 1)))


def score(networks: Path, primary_stats: Path, delays: dict) -> dict:
    rows = f6.load_networks(networks)
    out = {}
    tr = [r for r in rows if r['step'] == 'final']
    out['A3_primary'] = dict(perm_spearman([r['measures']['extend'] for r in tr], [r['measures']['pv_last_grey'] for r in tr]),
                             registered='A3.json: Spearman rho over the 20 networks, one-sided rho > 0')
    split = {}
    for tag in A3_TAGS:
        fin = f6.by_seed(rows, 'A3', tag, 'final', 'repetition')
        ini = f6.by_seed(rows, 'A3', tag, '0', 'repetition')
        split[tag] = dict(delay=delays[tag], init=ini, trained=fin, split={s: ini[s] - fin[s] for s in set(fin) & set(ini)})
    out['A3_worlds'] = split
    prim = json.load(open(primary_stats))['a5_axis']
    worlds = [(a['world'], a['delay'], list(a['split'].values())) for a in prim] + \
             [(t, v['delay'], list(v['split'].values())) for t, v in split.items()]
    out['E7_secondary_10_worlds'] = dict(f6.rho_boot([w[1] for w in worlds], [w[2] for w in worlds]),
                                         worlds=[w[0] for w in worlds],
                                         registered='A_analysis_1 d, secondary: E7 with the A3 worlds added')
    xs = [v['delay'] for v in split.values() for _ in v['split']]
    ys = [y for v in split.values() for y in v['split'].values()]
    out['E7_within_A3'] = dict(network_level=perm_spearman(xs, ys),
                               bootstrap_over_seeds=f6.rho_boot([v['delay'] for v in split.values()],
                                                                [list(v['split'].values()) for v in split.values()]),
                               registered='A_analysis_2: one-sided rho < 0, permutation over the 20 networks')
    pv0 = {t: f6.t_ci(list(f6.by_seed(rows, 'A3', t, '0', 'pv_last_grey').values())) for t in A3_TAGS}
    pv1 = {t: f6.t_ci(list(f6.by_seed(rows, 'A3', t, 'final', 'pv_last_grey').values())) for t in A3_TAGS}
    out['descriptive'] = dict(pv_last_grey_init=pv0, pv_last_grey_trained=pv1,
                              split_by_world={t: f6.t_ci(list(v['split'].values())) for t, v in split.items()},
                              repetition_init={t: f6.t_ci(list(v['init'].values())) for t, v in split.items()},
                              repetition_trained={t: f6.t_ci(list(v['trained'].values())) for t, v in split.items()})
    out['n_rows'] = len(rows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('collect', 'score'))
    ap.add_argument('--mirrors', nargs='*', default=[])
    ap.add_argument('--networks')
    ap.add_argument('--primary')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'collect':
        print('\n'.join(collect(a.mirrors, out)))
        return
    reg = json.load(open(Path(__file__).resolve().parents[1] / 'predictions' / 'A_analysis_1.json'))
    delays = reg['prediction']['d_e7_worlds']['secondary_delays']
    path = out / 'a3_stats.json'
    if path.exists():
        raise SystemExit(f'{path} exists; a result is never overwritten')
    path.write_text(json.dumps(score(Path(a.networks), Path(a.primary), delays), indent=1, default=float))
    print(path)


if __name__ == '__main__':
    main()
