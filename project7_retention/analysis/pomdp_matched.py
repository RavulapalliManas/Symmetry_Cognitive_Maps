#!/usr/bin/env python3
"""Calibrate the worlds of one sweep to one ideal-observer bound and write their quantities. No
training; the oracle only.

    python project7_retention/analysis/pomdp_matched.py --out DIR --sweep routes
    python project7_retention/analysis/pomdp_matched.py --out DIR --sweep cue_lag --lags 32
    python project7_retention/analysis/pomdp_matched.py --out DIR --sweep payoff_length
    python project7_retention/analysis/pomdp_matched.py --out DIR --sweep cue_lag --collect
    python project7_retention/analysis/pomdp_matched.py --out DIR --sweep payoff_views --lengths 1 4 --views 1 2 4 8 16
    python project7_retention/analysis/pomdp_matched.py --out DIR --sweep cue_lag --refractory --sigma 0.65625

Sweeps. Defaults: target 0.9, 200 random-walk paths of 1,000 steps, seed 0.
  routes         the conditions of pomdp/matched.py (link start), each route calibrated to the
                 exit bound on `side`. Row file matched_<condition>.json, table
                 matched_routes.csv. Geometry: layouts.CORRECTED (stub 22, link 23), the
                 default of matched.py; --stub 7 --link 0 runs the first geometry, which needs
                 its own --out folder.
  cue_lag        pomdp/lagged.py with payoff_len = 1 and L in --lags (default 2 4 8 16 32),
                 sigma calibrated per L to the bound on `last_room` at the cue step. Row file
                 cue_lag_L<L>.json, table cue_lag.csv. Geometry: the layout's own (stub 7,
                 link 0), the default of lagged.py. The columns stub and link state the
                 geometry every row was built with.
  payoff_length  pomdp/lagged.py with L = 8 and payoff_len in --lengths (default 1 2 4 8),
                 calibrated the same way. Row file payoff_length_n<n>.json, table
                 payoff_length.csv.
  payoff_views   pomdp/lagged.py with L = 8, every payoff_len in --lengths and every
                 payoff_views in --views (default 1 2 4 8 16): v payoff features of amplitude a
                 shown at the same steps. Row file payoff_views_n<n>_v<v>.json, table
                 payoff_views.csv.
--refractory builds the lagged worlds with no restart (lagged.py): an exit while the timer runs
shows no cue. Its file names end in _refractory.
--sigma S skips the calibration of a lagged sweep and builds every row at cue noise S. The cue
bound is still measured on the same paths and written with within_accept. lagged.py states why
one sigma serves every L, length and view count: the bound at a cue step depends on the cue
alone. The file names end in _sigma<S>.
--predict-cues is the secondary test: the cue channels are prediction targets. Every file name
of that run ends in _predict_cues, so it never shares a file with the primary run.

One invocation writes the row files of the rows it is given: the world's parameters and spec
hash, the calibrated knob and the bisection history, the quantities (`matched.quantities` or
`lagged.quantities`) and `provenance.manifest`. A row whose file exists is skipped and reported.
--collect runs nothing: it reads the row files of the sweep and writes the table, one line per
row. It stops when a row file is missing. No file is ever overwritten. A route that cannot reach
the target is written with its error and no quantities.

Calibration and quantities use the same n paths, T steps and seed (common random numbers), so
the achieved bound is the one the quantities are computed on. Its standard error over paths is
in the file. The bisection tolerance is 0.005; the owner's acceptance bar (calibrate.ACCEPT,
0.02) is the column `within_accept`.

Run at most one invocation per row: two would compute the same row and the second would fail
to write it.

Peak memory (stated before launch). routes: the sampled views, n x (T + 1) x 147 x 8 bytes,
235 MB at n = 200, T = 1,000, plus the oracle's beliefs (chunk 200 x N <= 700 x 8 bytes x 12
copies, 13 MB), its no-observation marginals ((T + 1) x 700 x 8 bytes, 6 MB) and its propagated
tables (20 x 700 x 147 x 8 bytes, 16 MB): under 1 GB with imports. cue_lag and payoff_length:
pomdp/lagged.py states the arithmetic; with ks up to 16 the largest world (L = 32, N = 22,340)
holds 235 MB of views, 179 MB of marginals, 423 MB of propagated tables and 300 MB of beliefs,
about 1.25 GB by this count; the measured peak resident memory of that row is 1.53 GB, under
the 2 GB ceiling.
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
from project7_retention.pomdp import lagged, layouts, matched  # noqa: E402
from project7_retention.pomdp.calibrate import ACCEPT  # noqa: E402

LAG_KS = (1, 2, 4, 5, 8, 16)


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return str(x)


def geometry(a) -> dict:
    """--stub and --link when given; an absent one leaves the default of the family."""
    return {k: v for k, v in (('stub', a.stub), ('link', a.link)) if v is not None}


def built(doc: dict) -> dict:
    """stub and link of the world a row file describes, read from its layout parameters; the
    layout records one only when it differs from its own default."""
    p = doc.get('params')
    return {k: p.get(k, layouts.OPTIONAL['rooms_contrast'][k]) if p else '' for k in ('stub', 'link')}


def run_route(condition: str, a) -> dict:
    kw = dict(side=a.side, contrast=a.contrast, start=a.start, predict_cues=a.predict_cues, **geometry(a))
    doc = dict(condition=condition, target=a.target, n=a.n, T=a.T, seed=a.seed, **kw)
    if condition in matched.BRACKET:
        try:
            c = matched.calibrated(condition, target=a.target, n=a.n, T=a.T, seed=a.seed, **kw)
        except ValueError as e:
            return dict(doc, error=str(e))
        world = c['world']
        doc.update(knob=c['knob'], value=c['value'], calibration=c['calibration'])
    else:
        world = matched.make_matched(condition, **kw)
    doc.update(world=world.name, N=world.N, spec_hash=world.spec_hash(), params=world.params,
               quantities=matched.quantities(world, n=a.n, T=a.T, seed=a.seed, ks=tuple(a.ks)))
    return doc


def run_lagged(L: int, payoff_len: int, a, views: int = 1) -> dict:
    kw = dict(side=a.side, a=a.amplitude, predict_cues=a.predict_cues, payoff_views=views,
              refractory=a.refractory, **geometry(a))
    doc = dict(L=L, payoff_len=payoff_len, target=a.target, n=a.n, T=a.T, seed=a.seed, **kw)
    if a.sigma is None:
        try:
            c = lagged.calibrated(L, payoff_len, target=a.target, n=a.n, T=a.T, seed=a.seed, **kw)
        except ValueError as e:
            return dict(doc, error=str(e))
        world = c['world']
        doc.update(knob=c['knob'], value=c['value'], calibration=c['calibration'])
    else:
        world = lagged.make_lagged(L, payoff_len, sigma=a.sigma, **kw)
        doc.update(knob='sigma', value=a.sigma, calibration=None)
    doc.update(world=world.name, N=world.N, spec_hash=world.spec_hash(), params=world.params,
               quantities=lagged.quantities(world, n=a.n, T=a.T, seed=a.seed, ks=tuple(a.ks)))
    return doc


def rows(a) -> list:
    """(file stem, function that computes the row) for every row of the invocation."""
    tag = suffix(a)
    if a.sweep == 'routes':
        return [(f'matched_{c}{tag}', lambda c=c: run_route(c, a)) for c in a.conditions]
    if a.sweep == 'cue_lag':
        return [(f'cue_lag_L{L}{tag}', lambda L=L: run_lagged(L, 1, a)) for L in a.lags]
    if a.sweep == 'payoff_views':
        return [(f'payoff_views_n{m}_v{v}{tag}', lambda m=m, v=v: run_lagged(lagged.LENGTH_LAG, m, a, v))
                for m in a.lengths for v in a.views]
    return [(f'payoff_length_n{m}{tag}', lambda m=m: run_lagged(lagged.LENGTH_LAG, m, a)) for m in a.lengths]


def suffix(a) -> str:
    """The end of every file name of the invocation: _predict_cues, _refractory, _sigma<S>."""
    return ('_predict_cues' if a.predict_cues else '') + ('_refractory' if a.refractory else '') + \
        (f'_sigma{a.sigma:g}' if a.sigma is not None else '')


def route_line(doc: dict) -> dict:
    """One table line of the routes sweep, from a row file read back from JSON."""
    q = doc.get('quantities')
    line = dict(condition=doc['condition'], start=doc['start'], predict_cues=doc['predict_cues'], **built(doc),
                target=doc['target'], n_paths=doc['n'], T=doc['T'], seed=doc['seed'], N=doc.get('N', ''),
                knob=doc.get('knob', ''), knob_value=doc.get('value', ''), error=doc.get('error', ''))
    if q:
        e = q['exit_bound']
        line.update(exit_bound=e['mean'], exit_bound_se=e['se'], n_exit_events=e['n_events'],
                    n_paths_with_exit=e['n_paths'],
                    within_accept=abs(e['mean'] - doc['target']) <= ACCEPT if 'knob' in doc else '',
                    bound_all_steps=q['bound']['mean'])
        for k, v in q['value'].items():
            line[f'V{k}_all_steps'], line[f'V{k}_at_exit'] = v['mean'], q['at_exit']['value'][k]
        for key, d in q['after_exit'].items():
            for field in ('median_delay', 'median_wait', 'n', 'n_events', 'n_no_payoff', 'n_no_information'):
                line[f'after_exit_{key}_{field}'] = d[field]
    line['spec_hash'] = doc.get('spec_hash', '')
    return line


def lagged_line(doc: dict) -> dict:
    """One table line of the cue_lag or payoff_length sweep, from a row file read back from JSON."""
    q = doc.get('quantities')
    line = dict(L=doc['L'], payoff_len=doc['payoff_len'], payoff_views=doc.get('payoff_views', 1), a=doc['a'],
                predict_cues=doc['predict_cues'], refractory=doc.get('refractory', False),
                **built(doc), target=doc['target'], n_paths=doc['n'], T=doc['T'], seed=doc['seed'], N=doc.get('N', ''),
                sigma=doc.get('value', ''), sigma_calibrated=doc.get('calibration') is not None,
                error=doc.get('error', ''))
    if q:
        c, b, ev, ar = q['cue_bound'], q['before_payoff'], q['events'], q['arrival']
        line.update(cue_bound=c['mean'], cue_bound_se=c['se'], n_cue_events=c['n_events'],
                    n_paths_with_cue=c['n_paths'], within_accept=abs(c['mean'] - doc['target']) <= ACCEPT,
                    n_delivered=ev['delivered'], n_restarted=ev['restarted'], n_truncated=ev['truncated'],
                    bound_before_payoff=b['mean'], bound_at_cue_delivered=b['at_cue'],
                    max_bound_change=b['max_change'], arrival_n_equal_L=ar['n_equal_L'],
                    arrival_min=ar['min'], arrival_max=ar['max'], arrival_n_sign_correct=ar['n_sign_correct'],
                    bound_all_steps=q['summary']['bound']['mean'])
        for k, v in q['value'].items():
            line[f'V{k}_all_steps'], line[f'V{k}_at_prediction'] = v['all_steps'], v['at_prediction']
        for key, d in q['delay'].items():
            for field in ('median', 'min', 'max', 'n', 'n_equal_L_minus_1', 'median_wait', 'n_no_payoff',
                          'n_no_information'):
                line[f'delay_{key}_{field}'] = d[field]
    line['spec_hash'] = doc.get('spec_hash', '')
    return line


def collect(a, out: Path) -> None:
    """Write the table of the sweep from its row files. payoff_length and payoff_views add, per
    k, the ratio of each value to the value of the first line (the shortest payoff, one view)."""
    table = out / (dict(routes='matched_routes', cue_lag='cue_lag', payoff_length='payoff_length',
                        payoff_views='payoff_views')[a.sweep] + suffix(a) + '.csv')
    docs = []
    for stem, _ in rows(a):
        path = out / f'{stem}.json'
        if not path.exists():
            raise SystemExit(f'{path} is missing: run the row before --collect')
        docs.append(json.loads(path.read_text()))
    lines = [route_line(d) if a.sweep == 'routes' else lagged_line(d) for d in docs]
    if a.sweep in ('payoff_length', 'payoff_views'):
        for name in [k for k in lines[0] if k.startswith('V')]:
            for line in lines:
                line[f'{name}_ratio'] = line[name] / lines[0][name] if name in line and lines[0][name] else ''
    fields = list(dict.fromkeys(k for line in lines for k in line))
    with open(table, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        w.writerows(lines)
    print(f'wrote {table}: {len(lines)} lines, {len(fields)} columns', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--sweep', choices=('routes', 'cue_lag', 'payoff_length', 'payoff_views'), default='routes')
    ap.add_argument('--collect', action='store_true')
    ap.add_argument('--predict-cues', action='store_true')
    ap.add_argument('--conditions', nargs='+', default=list(matched.CONDITIONS))
    ap.add_argument('--lags', type=int, nargs='+', default=list(lagged.LAGS))
    ap.add_argument('--lengths', type=int, nargs='+', default=list(lagged.LENGTHS))
    ap.add_argument('--views', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    ap.add_argument('--refractory', action='store_true')
    ap.add_argument('--sigma', type=float, default=None, help='fixed cue noise of a lagged sweep (no calibration)')
    ap.add_argument('--amplitude', type=float, default=lagged.AMPLITUDE)
    ap.add_argument('--target', type=float, default=0.9)
    ap.add_argument('--start', choices=('uniform', 'link'), default='link')
    ap.add_argument('--side', type=int, default=6)
    ap.add_argument('--stub', type=int, default=None)
    ap.add_argument('--link', type=int, default=None)
    ap.add_argument('--contrast', type=int, default=80)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--T', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ks', type=int, nargs='+', default=None)
    a = ap.parse_args(argv)
    if a.sweep == 'routes' and (a.refractory or a.sigma is not None):
        ap.error('--refractory and --sigma apply to the lagged sweeps only')
    if a.ks is None:
        a.ks = [1, 5, 20] if a.sweep == 'routes' else list(LAG_KS)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if a.collect:
        collect(a, out)
        return
    for stem, compute in rows(a):
        path = out / f'{stem}.json'
        if path.exists():
            print(f'skip {stem}: {path} exists', flush=True)
            continue
        t0 = time.time()
        doc = compute()
        doc.update(seconds=round(time.time() - t0, 1),
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   manifest=provenance.manifest(vars(a)))
        with open(path, 'x') as f:
            json.dump(doc, f, indent=1, default=_plain)
        line = (route_line if a.sweep == 'routes' else lagged_line)(json.loads(path.read_text()))
        print(stem, doc.get('error') or {k: v for k, v in line.items() if k in (
            'knob_value', 'sigma', 'exit_bound', 'exit_bound_se', 'n_exit_events', 'cue_bound', 'cue_bound_se',
            'n_cue_events', 'n_delivered', 'arrival_n_equal_L', 'delay_moved_median',
            'delay_discriminating_median', 'after_exit_moved_median_delay',
            'after_exit_discriminating_median_delay')}, f'{doc["seconds"]} s', flush=True)


if __name__ == '__main__':
    main()
