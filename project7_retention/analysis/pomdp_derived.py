#!/usr/bin/env python3
"""Experiment L2 over the existing gridworlds: one information sheet per world, then the joined
tables.

usage: pomdp_derived.py --list
       pomdp_derived.py --tag rooms_translation --out DIR [--max-mem-gb 2]
       pomdp_derived.py --collect --out DIR

Worlds. Every entry of predictions/deciding_run.json and predictions/matched_information.json,
rebuilt from the parameters stored in the entry; its spec_hash must equal the stored one or the
job stops before any work. The retrospective lags and fields run on the first `n_retro_for`
paths only: their cost grows with paths x steps x states (about 1 s per step for 4 paths at
N = 7,492, T = 1,000), and RETRO_BUDGET caps that product. Every other quantity uses all paths.
n, T and seed are the entry's (500 x 200 for the layouts, 200 x 1,000
for the cue-lag and payoff-length worlds, 400 x 1,000 for the routes). Observations follow the
batches of the script that wrote the entry (pomdp_quantities.py: its batch size; lagged.py and
matched.py: one batch), so the named rows can be compared with the entry. Plus EXTRA: the rotated
rooms, the mirror and the rectangle under both head-direction signals of section 17, the five
ridged worlds, and the s1 and s2 arenas under full and uninformative head direction (500 x 200,
seed 0; no stored hash to check).

Output, never overwritten: DIR/info_sheets/<spec_hash>.json (info_sheet.write) and DIR/jobs/<tag>.json
(tag, spec_hash, the check against the stored hash, seconds). --collect writes DIR/tables/*.csv:
summary (one row per world and distinction), partition (per world and window), twin_check (per
world, named latent and window), pair_tables (m = 1, latents with at most 8 values) and flags.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project7_retention import provenance  # noqa: E402
from project7_retention.analysis import info_sheet as ish  # noqa: E402

PRED = Path(__file__).resolve().parents[1] / 'predictions'
FILES = ('deciding_run.json', 'matched_information.json')
RETRO_BUDGET = 1.5e8    # paths x steps x states that carry the retrospective filters (about 20 min)
_L = dict(hd_noise=0.0, vision_sigma=0.0, seed=0)
EXTRA = {
    'rooms_rotation': ('layouts', dict(family='rooms', mode='rotation', side=6, tint_b=0.0, hd='full', **_L)),
    'mirror_hd_const': ('layouts', dict(family='mirror', size=18, hd='const', **_L)),
    'mirror_hd_full': ('layouts', dict(family='mirror', size=18, hd='full', **_L)),
    'rectangle_hd_const': ('layouts', dict(family='rectangle', width=18, height=12, hd='const', **_L)),
    'rectangle_hd_full': ('layouts', dict(family='rectangle', width=18, height=12, hd='full', **_L)),
    **{f'ridged_{r}_sigma{s}': ('ridged', dict(size=18, period=4, relief=r, touch_sigma=float(s), hd='full',
                                               vision_sigma=0.0, seed=0))
       for r, s in (('flat', 0), ('ridge', 0), ('ridge', 1.0), ('texture', 0), ('texture', 1.0))},
    **{f'arena_{sym}_hd_{hd}': ('layouts', dict(family='arena', symmetry=sym, hd=hd, **_L))
       for sym in ('s1', 's2') for hd in ('full', 'const')},
}

# The L4 world list decided by the owner on 19 November 2026 (EXPERIMENT_LEDGER.md section 20),
# with the spec hashes the sweeps workstream stored in cpu-angad:~/symm/results/project7/
# sweeps_20261119 where that run built the same world. Timed worlds: 200 paths of 1,000 steps;
# arena worlds: 500 paths of 200 steps; seed 0.
SWEEPS = '~/symm/results/project7/sweeps_20261119'
_T = dict(L=8, payoff_len=1, sigma=0.65625, refractory=True)
_REFR = {2: '31ce82d310013e65dec779d02a04870d7371d96ab25406390166d81c8b7fc325',
         4: 'a3efff1493e1d31aebed2e2ef79b77640b882788380c07dcddb4ebbe479a19af',
         8: 'e1e34676ff5efa505f5146fe336b05e90bee948923cd5afb8a375e26e607761c',
         16: 'e5fd7caf5d888dc2b5b49129a51eb7db3dc64cdd7678e7aa67325655b13d9fef',
         32: 'eacd62f7595c4eaaf374023c46f5e9afa97309d39a1d44401920a7b3dd458f85'}
_S4 = dict(family='arena', symmetry='s4', **_L)


def _staged(step):
    from project7_retention.pomdp import layouts
    return layouts.staged_hd_sigma(step, **layouts.STAGED)


L4 = {
    # payoff views, refractory on (the sweeps run had no refractory timer; only v = 1 equals a stored world)
    **{f'l4_payoff_views_v{v}': ('lagged', dict(_T, **({'payoff_views': v} if v > 1 else {})), 200, 1000, 'single',
                                 _REFR[8] if v == 1 else None, 'owner decision 2026-11-19')
       for v in (1, 2, 4, 8, 16)},
    **{f'l4_cue_lag_refractory_L{L}': ('lagged', dict(_T, L=L), 200, 1000, 'single', _REFR[L],
                                        f'{SWEEPS}/cue_lag_refractory')
       for L in (2, 4, 8, 16, 32)},
    'l4_arena_s4_hd_absent': ('layouts', dict(_S4, hd='absent'), 500, 200, 'quantities',
                              '5e6b1bb29f32c75266b47d4e72761d72a51f81e33ebf601e3474567ffd71848e', f'{SWEEPS}/hd_arena'),
    'l4_arena_s4_hd_landmark_drift0.05': ('layouts', dict(_S4, hd='landmark_corrected', hd_drift=0.05), 500, 200,
                                          'quantities', '1f4f8ef65acc1727b3793484c6cd2269ddaf5f1a7f02f945575dac29140c4d4e',
                                          f'{SWEEPS}/hd_arena'),
    **{f'l4_arena_s4_hd_staged_{name}': ('layouts', dict(_S4, hd='harmonic1', **({'hd_sigma': step} if step else {})),
                                         500, 200, 'quantities', stored, 'layouts.STAGED')
       for name, step, stored in (('start', 'sigma0', 'dc4d22b3f8f1377137540417daae63471979c8206e1b3c5df51a62f76e92c323'),
                                  ('mid', 'mid', '7e61d0e454e0574d9e815c1d8bb1066f6edab2b4c590b945c5975629a069b6c1'),
                                  ('end', None, None))},
    # owner decision 2026-11-19, second list: contrast 144 (160 does not render) and the value-zero
    # controls, the refractory cue-lag worlds with payoff amplitude a = 0
    'contrast_corrected_c144': ('layouts', dict(family='rooms_contrast', contrast=144, hd='full', hd_noise=0.0,
                                                link=23, seed=0, side=6, stub=22, vision_sigma=0.0), 500, 200,
                                'quantities', None, 'owner decision 2026-11-19'),
    **{f'l4_value_zero_L{L}': ('lagged', dict(_T, L=L, a=0.0), 200, 1000, 'single', None, 'owner decision 2026-11-19')
       for L in (2, 4, 8, 16, 32)},
}


def registry() -> dict:
    out = {}
    for f in FILES:
        doc = json.loads((PRED / f).read_text())
        for tag, e in doc['entries'].items():
            d = e['document']
            p = d['params']
            kind = p['family'] if p['family'] in ('lagged', 'matched') else 'layouts'
            out[tag] = dict(kind=kind, params=p[kind] if kind != 'layouts' else p, n=d['n'], T=d['T'], seed=d['seed'],
                            spec_hash=d['spec_hash'], source=f, obs_batches='quantities' if kind == 'layouts' else 'single',
                            )
    for tag, (kind, p) in EXTRA.items():
        out[tag] = dict(kind=kind, params=p, n=500, T=200, seed=0, spec_hash=None, source='extra',
                        obs_batches='quantities')
    for tag, (kind, p, n, T, ob, stored, src) in L4.items():
        p = dict(p)
        if p.get('hd_sigma') == 'sigma0':          # the staged signal at step 0, at 40,000 and at 80,000
            p['hd_sigma'] = _staged(0)
        elif p.get('hd_sigma') == 'mid':
            p['hd_sigma'] = _staged(40_000)
        out[tag] = dict(kind=kind, params=p, n=n, T=T, seed=0, spec_hash=stored, source=src, obs_batches=ob)
    out['l4_arena_s4_hd_staged_end']['spec_hash'] = out['arena_s4_hd_harmonic1']['spec_hash']
    return out


def n_retro_for(n, T, N) -> int:
    """Paths that carry the retrospective lags and fields: all n when n T N <= RETRO_BUDGET,
    else floor(RETRO_BUDGET / (T N)), at least 1."""
    return int(min(n, max(1, RETRO_BUDGET // (T * N))))


def build(entry):
    from project7_retention.pomdp import lagged, layouts, matched, terrain
    p = dict(entry['params'])
    if entry['kind'] == 'lagged':
        return lagged.make_lagged(**p)
    if entry['kind'] == 'matched':
        return matched.make_matched(**p)
    if entry['kind'] == 'ridged':
        return terrain.make_ridged(**p)
    return layouts.make(**p)


def cue_bound_check(tag, out):
    """lagged.cue_bound (mean bound on last_room at the cue steps, with its standard error) of a
    timed world, on the entry's paths; written to out/cue_bound/<tag>.json, never overwritten."""
    from project7_retention.pomdp import lagged
    path = Path(out).expanduser() / 'cue_bound' / f'{tag}.json'
    if path.exists():
        raise FileExistsError(f'{path} exists; a result is never overwritten')
    entry = registry()[tag]
    world = build(entry)
    t0 = time.time()
    cb = lagged.cue_bound(world, entry['n'], entry['T'], entry['seed'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x') as f:
        json.dump(dict(tag=tag, spec_hash=world.spec_hash(), n=entry['n'], T=entry['T'], seed=entry['seed'],
                       cue_bound=cb, seconds=round(time.time() - t0, 1)), f, indent=1, default=ish._jsonable)
    print(f'{tag}: cue bound {cb}', flush=True)


def run_one(tag, out, max_mem_gb):
    out = Path(out).expanduser()
    job = out / 'jobs' / f'{tag}.json'
    if job.exists():
        raise FileExistsError(f'{job} exists; a result is never overwritten')
    entry = registry()[tag]
    t0 = time.time()
    world = build(entry)
    spec = world.spec_hash()
    if entry['spec_hash'] is not None and spec != entry['spec_hash']:
        raise ValueError(f'{tag}: rebuilt spec_hash {spec} differs from the stored {entry["spec_hash"]}')
    sheet_path = out / 'info_sheets' / f'{spec}.json'
    if sheet_path.exists():          # the same world under another tag: one sheet, one more job record
        head = json.loads(sheet_path.read_text())
        if (head['n'], head['T'], head['seed']) != (entry['n'], entry['T'], entry['seed']):
            raise ValueError(f'{tag}: {sheet_path} exists with other n, T or seed')
        job.parent.mkdir(parents=True, exist_ok=True)
        with open(job, 'x') as f:
            json.dump(dict(tag=tag, spec_hash=spec, stored_spec_hash=entry['spec_hash'],
                           hash_checked=entry['spec_hash'] is not None, sheet=str(sheet_path),
                           shared_with=head['tag'], seconds=round(time.time() - t0, 1)), f, indent=1)
        print(f'{tag}: same world as {head["tag"]}; sheet {sheet_path}', flush=True)
        return
    n_retro = n_retro_for(entry['n'], entry['T'], world.N)
    doc = ish.sheet(world, entry['n'], entry['T'], entry['seed'], entry['obs_batches'], max_mem_gb, tag=tag,
                    n_retro=n_retro)
    doc['registry_entry'] = {k: v for k, v in entry.items() if k != 'params'}
    doc['manifest'] = provenance.manifest(dict(tag=tag, max_mem_gb=max_mem_gb))
    doc['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path = ish.write(doc, out)
    job.parent.mkdir(parents=True, exist_ok=True)
    with open(job, 'x') as f:
        json.dump(dict(tag=tag, spec_hash=spec, stored_spec_hash=entry['spec_hash'],
                       hash_checked=entry['spec_hash'] is not None, sheet=str(path),
                       seconds=round(time.time() - t0, 1), timing=doc['timing']), f, indent=1)
    print(f'{tag}: wrote {path} in {time.time() - t0:.0f} s', flush=True)


# ---------------------------------------------------------------- tables
def _delay_cols(prefix, d):
    row = {}
    for k in ish.PAYOFF_KS:
        for lag, key in (('primary', 'moved'), ('secondary', 'discriminating')):
            e = d[f'payoff_k{k}'][key]
            row[f'{prefix}_k{k}_{lag}_median'] = e['median']
            row[f'{prefix}_k{k}_{lag}_n'] = e['n']
            row[f'{prefix}_k{k}_{lag}_n_onsets'] = e['n_onsets']
    return row


def collect(out, folder='tables'):
    out = Path(out).expanduser()
    sheets = [json.loads(p.read_text()) for p in sorted((out / 'info_sheets').glob('*.json'))]
    tables = {k: [] for k in ('summary', 'partition', 'twin_check', 'pair_tables', 'flags')}
    for s in sheets:
        head = dict(tag=s['tag'], spec_hash=s['spec_hash'], N=s['N'], n=s['n'], T=s['T'], n_retro=s['n_retro'])
        fl = s['flags']
        for name, q in s['quantities'].items():
            f = fl['per_distinction'][name]
            row = dict(head, distinction=name, kind=q['kind'], K=q['K'], bound=q['bound']['mean'],
                       bound_n=q['bound']['n'], within_bound=q['within_bound']['mean'],
                       within_chance=q['within_chance']['mean'], n_twin_steps=q['n_twin_steps'],
                       information=f['information'], mi_within=q['mi_within']['mean'], mi_total=q['mi_total']['mean'],
                       **{f'V{k}': v['mean'] for k, v in q['value'].items()},
                       v5_over_position=f['v5_over_position'],
                       information_without_value=f['information_without_value'],
                       value_without_information=f['value_without_information'],
                       information_without_value_relative=f['information_without_value_relative'],
                       value_without_information_relative=f['value_without_information_relative'])
            if 'delay' in q:
                row.update(_delay_cols('delay_forward', q['delay']))
            if 'delay_retrospective' in q:
                row.update(_delay_cols('delay_retro', q['delay_retrospective']))
            for ch, v in q['precision']['frac_informative'].items():
                row[f'frac_informative_{ch}'] = v['all_steps']
            tables['summary'].append(row)
        for m in ('m1', 'm4'):
            dd = s['distinctions']['derived'][m]
            pr = {k: v for k, v in dd['pairs'].items() if not k.endswith('hist') and k != 'hist_index'}
            tables['partition'].append(dict(head, window=m, **pr, stable_round=dd['bisimulation']['stable_round'],
                                            converged=dd['bisimulation']['converged'],
                                            n_blocks=dd['bisimulation']['n_blocks_final'],
                                            labelled_stable_round=dd['variants']['labelled']['stable_round'],
                                            inputs_stable_round=dd['variants']['inputs']['stable_round']))
            for name, c in s['distinctions']['twin_pair_check'][m].items():
                row = dict(head, window=m, latent=name, **c)
                if m == 'm1':
                    tw = dd['named_pair_tables'][name]['twin_pairs']
                    row.update(twin_aliased=tw['n_aliased'], twin_relevant=tw['n_relevant'],
                               twin_equivalent=tw['n_equivalent'], twin_median_h=tw['median_h'])
                tables['twin_check'].append(row)
        for name, t in s['distinctions']['derived']['m1']['named_pair_tables'].items():
            for c in t['pair_table'] or []:
                tables['pair_tables'].append(dict(head, latent=name, **c))
        tables['flags'].append(dict(
            head, information_without_value=';'.join(k for k, f in fl['per_distinction'].items() if f['information_without_value']),
            value_without_information=';'.join(k for k, f in fl['per_distinction'].items() if f['value_without_information']),
            information_without_value_relative=';'.join(k for k, f in fl['per_distinction'].items()
                                                        if f['information_without_value_relative']),
            value_without_information_relative=';'.join(k for k, f in fl['per_distinction'].items()
                                                        if f['value_without_information_relative']),
            policy_leakage=fl['policy_leakage']['flag'], leakage_max_nats=fl['policy_leakage']['max_nats'],
            target_leakage=fl['target_leakage']['flag'], seconds=s['timing']['total_s'],
            retro_max_rows=s['trace_stats']['max_rows'], retro_cap_drops=s['trace_stats']['cap_drops']))
    (out / folder).mkdir(exist_ok=True)
    for table, rows in tables.items():
        path = out / folder / f'{table}.csv'
        with open(path, 'x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        print(f'{path}: {len(rows)} rows')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--tag')
    ap.add_argument('--collect', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--max-mem-gb', type=float, default=2.0)
    ap.add_argument('--tables', default='tables', help='name of the folder --collect writes')
    ap.add_argument('--cue-bound', action='store_true', help='with --tag: lagged.cue_bound of a timed world')
    a = ap.parse_args(argv)
    if a.list:
        for tag, e in registry().items():
            print(tag, e['kind'], e['n'], e['T'], e['source'])
    elif a.collect:
        collect(a.out, a.tables)
    elif a.cue_bound:
        cue_bound_check(a.tag, a.out)
    else:
        run_one(a.tag, a.out, a.max_mem_gb)


if __name__ == '__main__':
    main()
