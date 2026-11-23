#!/usr/bin/env python3
"""Reading rules of registration_real.json and its amendment 1, applied to the real_planted.py outputs in one folder.
Writes DIR/summary_real.json (refuses to overwrite). Reads JSONL only; peak memory under 0.3 GB.

  calibration    per network: mean recovered rho4 of the level -1 arm (true 0.95); gate >= 0.90. Rooms: every bin with
                 >= 50 states at >= 0.90 in every calibration draw.
  levels         per world and level: mean over draws per network, then the mean of the network means, t interval df 4;
                 ratio = that / planted; draw-level SD; hit rate of drho4 = rho4 - the network's real-label rho4 >= 0.1
                 (Clopper-Pearson); at level 0 that rate is the false-split rate.
  curve          strictly rising network-mean curve with non-overlapping adjacent intervals; inversion half-width at each
                 level = 1.96 x draw-level SD / local slope (one network) and / sqrt(5) (5-seed mean), local slope =
                 central difference of the mean curve (one-sided at the ends).
  split          exact share (split_time = planted step), earlier, later, never, per arm.
  rooms          per planted h: mean of network-mean half-lives, t interval df 4, binned planted half-life, share of draws
                 within 20% of it, oracle half-life.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, t as tdist


def rows(f):
    return [json.loads(line) for line in open(f)] if Path(f).exists() else []


def tci(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) < 2:
        return dict(n=int(len(v)), mean=float(v.mean()) if len(v) else np.nan, ci95=[np.nan, np.nan])
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    q = tdist.ppf(0.975, len(v) - 1)
    return dict(n=int(len(v)), mean=float(m), ci95=[float(m - q * se), float(m + q * se)])


def cp(k, n):
    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def net_means(rs, key):
    by = {}
    for r in rs:
        by.setdefault(r['seed'], []).append(r[key])
    return {s: float(np.nanmean(v)) for s, v in sorted(by.items())}


def levels(d, world):
    cal = rows(d / f'rel_cal_{world}.jsonl')
    gate = {s: m >= 0.90 for s, m in net_means(cal, 'rho4').items()}
    rs = [r for r in rows(d / f'rel_levels_{world}.jsonl') if gate.get(r['seed'], False)]
    out = dict(calibration=dict(true=0.95, network_means=net_means(cal, 'rho4'), gate_pass=gate), levels={})
    for lev in sorted({r['level'] for r in rs}):
        v = [r for r in rs if r['level'] == lev]
        nm = net_means(v, 'rho4')
        m = tci(list(nm.values()))
        dd = [r['rho4'] - r['control_rho4'] for r in v]
        k = int(sum(x >= 0.1 for x in dd))
        out['levels'][str(lev)] = dict(planted=lev, n_draws=len(v), network_means=nm, recovered=m,
                                       ratio=dict(mean=m['mean'] / lev, ci95=[c / lev for c in m['ci95']]) if lev > 0 else None,
                                       draw_sd=float(np.std([r['rho4'] for r in v], ddof=1)),
                                       oracle=tci(list(net_means(v, 'oracle4').values())),
                                       split_rule=dict(k=k, n=len(dd), rate=k / len(dd), cp95=cp(k, len(dd))))
    L = [out['levels'][k] for k in sorted(out['levels'], key=float)]
    x = np.array([l['planted'] for l in L]); y = np.array([l['recovered']['mean'] for l in L])
    rising = bool(np.all(np.diff(y) > 0))
    sep = bool(all(L[i + 1]['recovered']['ci95'][0] > L[i]['recovered']['ci95'][1] for i in range(len(L) - 1)))
    inv = {}
    for i, l in enumerate(L):
        j0, j1 = max(i - 1, 0), min(i + 1, len(L) - 1)
        slope = (y[j1] - y[j0]) / (x[j1] - x[j0])
        h1 = 1.96 * l['draw_sd'] / slope if slope > 0 else np.inf
        inv[str(l['planted'])] = dict(local_slope=float(slope), half_width_one_network=float(h1),
                                      half_width_5seed_mean=float(h1 / np.sqrt(5)),
                                      invertible_one_network=bool(h1 <= 0.1), invertible_5seed_mean=bool(h1 / np.sqrt(5) <= 0.1))
    out['curve'] = dict(rising=rising, adjacent_intervals_separate=sep, built=rising and sep,
                        points=[[float(a), float(b)] for a, b in zip(x, y)], inversion=inv if rising and sep else None)
    return out


def splits(d, world):
    out = {}
    for f in sorted(d.glob(f'rel_split_{world}_p*.jsonl')):
        rs = rows(f)
        if not rs:
            continue
        P = rs[0]['planted_step']
        tt = [r['split_time'] for r in rs]
        n = len(tt)
        dd = np.array([r['drho4'] for r in rs])
        out[f.stem] = dict(post=rs[0]['post'], planted_step=P, n=n, exact=sum(x == P for x in tt),
                           earlier=sum(x is not None and x < P for x in tt), later=sum(x is not None and x > P for x in tt),
                           never=sum(x is None for x in tt), split_any=sum(x is not None for x in tt),
                           exact_share=sum(x == P for x in tt) / n,
                           crossing_share_pre=float((dd[:, :rs[0]['kstar']] >= 0.1).mean()),
                           crossing_share_post=float((dd[:, rs[0]['kstar']:] >= 0.1).mean()))
    return out


def rooms(d):
    cal = rows(d / 'rel_rooms_cal.jsonl')
    gate = {}
    for r in cal:
        ok = all(v[1] is not None and v[1] >= 0.90 for v in r['curve'].values() if v[0] >= 50)
        gate[r['seed']] = gate.get(r['seed'], True) and ok
    rs = [r for r in rows(d / 'rel_rooms.jsonl') if gate.get(r['seed'], False)]
    out = dict(calibration_gate=gate, half_lives={})
    for h in sorted({r['planted_half_life'] for r in rs}):
        v = [r for r in rs if r['planted_half_life'] == h]
        truth = float(np.mean([r['binned_planted_half_life'] for r in v]))
        nm = net_means(v, 'half_life')
        m = tci(list(nm.values()))
        within = sum(abs(r['half_life'] - truth) <= 0.2 * truth for r in v if np.isfinite(r['half_life']))
        out['half_lives'][str(h)] = dict(planted=h, binned_planted=truth, n_draws=len(v), network_means=nm, recovered=m,
                                         ratio=dict(mean=m['mean'] / truth, ci95=[c / truth for c in m['ci95']]),
                                         contains_truth=bool(m['ci95'][0] <= truth <= m['ci95'][1]),
                                         within_20pct=f'{within} of {len(v)}',
                                         oracle=tci(list(net_means(v, 'oracle_half_life').values())))
    return out


def additive(d):
    rs = rows(d / 'add_threshold_L8.jsonl') + rows(d / 'levels_l4_value_zero_L8.jsonl')
    out = {}
    for lev in sorted({r['level'] for r in rs}):
        v = [r for r in rs if r['level'] == lev]
        out[str(lev)] = dict(n=len(v), seeds=sorted({r['seed'] for r in v}), recovered_mean=float(np.mean([r['rho4'] for r in v])),
                             recovered_min=float(np.min([r['rho4'] for r in v])), recovered_max=float(np.max([r['rho4'] for r in v])),
                             oracle_mean=float(np.mean([r['oracle4'] for r in v])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    f = d / 'summary_real.json'
    if f.exists():
        raise FileExistsError(f)
    out = dict(levels={w: levels(d, w) for w in ('l4_value_zero_L8', 'l4_value_zero_L32') if (d / f'rel_levels_{w}.jsonl').exists()},
               split={w: splits(d, w) for w in ('l4_value_zero_L8', 'l4_value_zero_L32')},
               rooms=rooms(d), additive_EXPLORATORY=additive(d))
    with open(f, 'x') as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f)


if __name__ == '__main__':
    main()
