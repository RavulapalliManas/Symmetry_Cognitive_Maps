#!/usr/bin/env python3
"""The four ideal-observer quantities (bound, predictive value, delay, sensory precision) for
every latent in the registry of one world, under the paper's random walk. No network.

usage: pomdp_quantities.py --factory project7_retention.pomdp.layouts:make
           --param family=mirror --param hd=const --n 500 --T 200 --seed 0 --ks 1 2 4 5 8 16
           --out DIR --tag mirror_const [--save-record] [--max-mem-gb 2] [--payoff-k 5]
           [--lag-from room=side] [--kl-eps 0.01 0.001 0.1]

The world is factory(**params); a --param value is read as an int, then a float, then a string.
Paths come from `World.sample_paths` (path j uses default_rng([seed, j])), observations from
`World.observe`, the quantities from `oracle.run` and `oracle.summary` (definitions in
oracle.py). Per latent the script adds the mean `maxpost` and, where K <= 8, the mean bound and
mean `maxpost` split by the true value. Every mean states its n, counted from the array.
--ks defaults to 1 2 4 5 8 16; 5 is the horizon the networks are trained with.

Delays. Two lags are reported for every latent (oracle.py): the primary `lag_moved`, an event
where the KL of the module docstring exceeds --kl-eps (nats; the first value is the primary
threshold, default 0.01, then the sensitivity values 0.001 and 0.1), and the secondary
`lag_discriminating`. <lag> below is discriminating, moved (the primary threshold), or
moved_eps<e> for every --kl-eps value e, the primary one included (moved_eps0.001).
  delay_<lag>_*              the delays at the payoff onsets of value[1] (`oracle.delay_table`):
                             median, mean, p90 (numpy linear interpolation), n, n_onsets,
                             n_no_information.
  lag_disagreement_*         primary against secondary delay at those onsets
                             (`oracle.lag_disagreement`): n_onsets, n_both, n_differ, frac_differ,
                             median_difference (primary - secondary), n_primary_only,
                             n_secondary_only, n_neither.
  kl_eps_primary, kl_eps_all the thresholds; kl_eps_all joins them with ';'.
--payoff-k k (each k one of --ks) adds, per latent, the same fields with the payoff onset defined
on value[k], in the columns delay_payoff_k<k>_<lag>_* and delay_payoff_k<k>_lag_disagreement_*.
The default columns do not change. --lag-from LATENT=OTHER takes the lag of those delays from
OTHER (`oracle.delays`, lag_from): the `room` of the rooms worlds has no lag event of its own,
`side` has.

Output, never overwritten (the script stops before any work if a file exists):
  DIR/<tag>.json   the summaries, the world's spec_hash() and params, n, T, seed, ks, kl_eps, the
                   batch size, and provenance.manifest.
  DIR/<tag>.csv    one row per latent.
  DIR/<tag>_record_<batch>.npz and .json   with --save-record: the per-step record of each
                   batch, written by `oracle.save`.

Memory. The largest arrays are the sampled views, n x (T+1) x D x 8 bytes, and the posterior of
the largest latent, n x (T+1) x K x 8 bytes; both exist for one batch of paths at a time. For
n = 500, T = 200, D = 147, K = 324 (`position` in an 18 x 18 arena): 118 MB and 260 MB.
`batch_size` bounds one batch by --max-mem-gb (default 2): per path (T+1) x 8 x (the emission
dimensions of all channels + the sum over latents of K + 6 + len(kl_eps) + len(ks)) bytes of
observations and results plus 11 x N x 8 bytes of beliefs inside the filter (oracle.py), and once
max(ks) x N x D x 8 bytes of propagated tables. For the ridged world (N = 1,296, T = 200, three
kl_eps, the six default ks) that is 1.00 MB per path plus 25 MB, so 2 GB holds 2,115 paths and
n = 500 runs as one batch of 0.5 GB. Between batches only the per-step scalars are kept:
n x (T+1) x (7 + len(kl_eps) + len(ks)) x 8 bytes per latent (the fields KEEP, one lag_moved per
kl_eps, one value per k), 13 MB at n = 500.
After the batches are freed, `oracle.precision` holds three pairs x D x 8 byte arrays, pairs =
all twin pairs of the latent. That does not depend on n and --max-mem-gb does not bound it:
`position` in an 18 x 18 arena has 4 x C(324, 2) = 209,304 pairs, 3 x 246 MB = 0.74 GB. The peak
is the larger of the two phases, plus about 0.4 GB for the interpreter and the libraries that
provenance.manifest imports.

Noise. Batch b observes with `world.observe(states, actions, seed, batch=b)`: an independent
stream per batch, and independent of the path draws. With a noisy channel and more than one
batch the numbers therefore depend on the batch size, which the JSON records.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project7_retention import provenance  # noqa: E402
from project7_retention.policies import RandomWalk  # noqa: E402
from project7_retention.pomdp import oracle  # noqa: E402

SPLIT_K = 8                    # split by value only for latents with at most this many values
KEEP = ('true', 'bound', 'maxpost', 'kl', 'lag_moved', 'lag_discriminating', 'next_payoff')


def parse_value(text: str):
    literal = {'true': True, 'false': False, 'none': None}
    if text.lower() in literal:               # bool('False') is True: never pass these as strings
        return literal[text.lower()]
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def batch_size(world, T: int, ks, max_mem: float, n_eps: int = len(oracle.KL_EPS)) -> int:
    """Largest number of paths per `oracle.run` call under `max_mem` bytes (module docstring).
    n_eps: the number of kl_eps thresholds, one lag_moved array each."""
    dims = {name: c.mean().shape[1] for name, c in world.channels.items()}
    per_path = ((T + 1) * 8 * (sum(dims.values())
                               + sum(lat.K + 6 + n_eps + len(ks) for lat in world.latents.values()))
                + 11 * world.N * 8)
    fixed = max(ks) * world.N * 8 * sum(d for name, d in dims.items() if world.channels[name].predicted)
    return max(1, int((max_mem - fixed) // per_path))


def run_batches(world, n: int, T: int, seed: int, ks, max_mem: float, record=None, meta=None,
                kl_eps=oracle.KL_EPS):
    """(result, batch, policy): the fields KEEP, `value`, `lag_moved_eps` and `kl_eps` of
    `oracle.run` for all n paths, filtered `batch` paths at a time."""
    kl_eps = tuple(float(e) for e in kl_eps)
    policy = RandomWalk()
    if policy.p[world.A:].any():
        raise ValueError('the random walk takes an action the world does not have')
    states, actions = world.sample_paths(policy, n, T, seed)
    batch = batch_size(world, T, ks, max_mem, len(kl_eps))
    parts = []
    for b, lo in enumerate(range(0, n, batch)):
        sl = slice(lo, lo + batch)
        obs = world.observe(states[sl], actions[sl], seed, batch=b)
        res = oracle.run(world, policy.p[:world.A], states[sl], obs, ks=ks, chunk=min(500, batch),
                         kl_eps=kl_eps)
        del obs
        if record is not None:
            oracle.save(f'{record}_{b:03d}', res, world, dict(meta, batch=b, paths=[lo, min(lo + batch, n)]))
        parts.append({name: {**{k: r[k] for k in KEEP}, 'value': r['value'],
                             'lag_moved_eps': r['lag_moved_eps']} for name, r in res.items()})
        del res
    result = {name: {**{k: np.concatenate([p[name][k] for p in parts]) for k in KEEP},
                     'value': {k: np.concatenate([p[name]['value'][k] for p in parts]) for k in ks},
                     'lag_moved_eps': {e: np.concatenate([p[name]['lag_moved_eps'][e] for p in parts])
                                       for e in kl_eps},
                     'kl_eps': np.array(kl_eps)}
              for name in world.latents}
    return result, batch, policy


def describe(world, result, name: str, payoff_ks=(), lag_from=None) -> dict:
    """`oracle.summary` (per k in payoff_ks with the delays of the payoff defined on value[k],
    lags of latent lag_from) plus K, the mean `maxpost`, and for K <= SPLIT_K the means by true
    value."""
    lat, r = world.latents[name], result[name]
    out = oracle.summary(world, result, name, payoff_ks=payoff_ks, lag_from=lag_from)
    out.update(K=lat.K, dynamics=lat.dynamics,
               maxpost=dict(mean=float(r['maxpost'].mean()), n=int(r['maxpost'].size)))
    if lat.K <= SPLIT_K:
        out['by_value'] = {}
        for k, v in enumerate(lat.values):
            m = r['true'] == k
            out['by_value'][str(v)] = dict(
                n=int(m.sum()),
                bound_mean=float(r['bound'][m].mean()) if m.any() else float('nan'),
                maxpost_mean=float(r['maxpost'][m].mean()) if m.any() else float('nan'))
    return out


def csv_row(head: dict, s: dict) -> dict:
    row = dict(head, latent=s['latent'], K=s['K'], bound_mean=s['bound']['mean'], bound_n=s['bound']['n'],
               maxpost_mean=s['maxpost']['mean'], maxpost_n=s['maxpost']['n'])
    for k, v in s['value'].items():
        row.update({f'value_k{k}_mean': v['mean'], f'value_k{k}_n': v['n']})
    row.update(kl_eps_primary=s['kl_eps']['primary'], kl_eps_all=';'.join(f'{e:g}' for e in s['kl_eps']['all']))
    for which, d in s['delay'].items():
        row.update({f'delay_{which}_{key}': val for key, val in d.items()})
    row.update({f'lag_disagreement_{key}': val for key, val in s['lag_disagreement'].items()})
    for channel, d in s['precision'].items():
        row.update({f'dprime_{channel}_{key}': val for key, val in d.items()})
    for field in (f for f in s if f.startswith('delay_payoff_k')):
        for which, d in s[field].items():
            row.update({f'{field}_{which}_{key}': val for key, val in d.items()})
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--factory', required=True, help='module:function that returns a World')
    ap.add_argument('--param', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ks', type=int, nargs='+', default=[1, 2, 4, 5, 8, 16])
    ap.add_argument('--kl-eps', type=float, nargs='+', default=list(oracle.KL_EPS),
                    help='thresholds of lag_moved in nats; the first is the primary one')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--save-record', action='store_true')
    ap.add_argument('--max-mem-gb', type=float, default=2.0)
    ap.add_argument('--payoff-k', type=int, nargs='+', default=[], help='extra payoff horizons')
    ap.add_argument('--lag-from', action='append', default=[], metavar='LATENT=OTHER',
                    help='lag of the --payoff-k delays of LATENT from OTHER')
    a = ap.parse_args(argv)
    if not set(a.payoff_k) <= set(a.ks):
        raise ValueError(f'--payoff-k {a.payoff_k} must be among --ks {a.ks}')
    if min(a.kl_eps) <= 0 or len(set(a.kl_eps)) != len(a.kl_eps):
        raise ValueError(f'--kl-eps {a.kl_eps} must be distinct positive thresholds')
    lag_from = dict(x.split('=', 1) for x in a.lag_from)
    if lag_from and not a.payoff_k:
        raise ValueError('--lag-from applies to the --payoff-k delays only')
    out = Path(a.out).expanduser()
    files = dict(json=out / f'{a.tag}.json', csv=out / f'{a.tag}.csv')
    existing = [f for f in files.values() if f.exists()] + sorted(out.glob(f'{a.tag}_record_*'))
    if existing:
        raise FileExistsError(f'{[str(f) for f in existing]} exist; a result is never overwritten')
    t0 = time.time()
    module, function = a.factory.split(':')
    params = dict((p.split('=', 1)[0], parse_value(p.split('=', 1)[1])) for p in a.param)
    world = getattr(importlib.import_module(module), function)(**params)
    if not set(lag_from) | set(lag_from.values()) <= set(world.latents):
        raise ValueError(f'--lag-from {lag_from}: every latent must be one of {list(world.latents)}')
    ks = tuple(a.ks)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(tag=a.tag, factory=a.factory, n=a.n, T=a.T, seed=a.seed, ks=list(ks), kl_eps=list(a.kl_eps))
    if a.payoff_k:
        meta.update(payoff_k=a.payoff_k, lag_from=lag_from)
    result, batch, policy = run_batches(world, a.n, a.T, a.seed, ks, a.max_mem_gb * 2 ** 30,
                                        record=out / f'{a.tag}_record' if a.save_record else None, meta=meta,
                                        kl_eps=a.kl_eps)
    summaries = {name: describe(world, result, name, a.payoff_k, lag_from.get(name)) for name in world.latents}
    n_paths = len(next(iter(result.values()))['true'])
    spec = world.spec_hash()
    head = dict(tag=a.tag, world=world.name, spec_hash=spec, N=world.N, n_paths=n_paths, T=a.T, seed=a.seed)
    rows = [csv_row(head, s) for s in summaries.values()]
    doc = dict(meta, world=world.name, spec_hash=spec, params=world.params, N=world.N, n_paths=n_paths,
               policy=dict(name=policy.name, probs=policy.p[:world.A].tolist()),
               channels={name: dict(depends_on=list(getattr(c, 'depends_on', ())), sigma=getattr(c, 'sigma', None))
                         for name, c in {**world.channels, **world.action_channels}.items()},
               batch=batch, n_batches=-(-a.n // batch), seconds=round(time.time() - t0, 1), latents=summaries,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               manifest=provenance.manifest(vars(a)))
    with open(files['json'], 'x') as f:
        json.dump(doc, f, indent=1, default=str)
    with open(files['csv'], 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
               if k not in ('spec_hash', 'tag', 'world')}, flush=True)
    print(f'wrote {files["json"]} and {files["csv"]} in {doc["seconds"]} s', flush=True)


if __name__ == '__main__':
    main()
