#!/usr/bin/env python3
"""Run the theory checks of NOTES.md and write one JSON line per world (never overwrites).

    python -m theory.symmetry.run_checks harmonic --out DIR
    python -m theory.symmetry.run_checks rd --out DIR [--n 200 --T 1000 --batches 2]

harmonic  every square arena (s1, s2, s4) x head direction (full, axis, parity, const, harmonic1, 2, 4,
          absent, harmonic1 with hd_sigma 2) and every hex arena (C1, C2, C3, C6) x (harmonic1, 2, 3, 4, 6,
          absent): harmonic.check (bisimulation blocks against the G_q orbits) and harmonic.late_bound.
rd        graded_lag at L = 2 and 16, mu = 0, 1/16, 1/8, 1/4, 1/2, 1, 2 (sigma0 = 0.5, d' = 4 mu): x and V_1 at
          the prediction steps (rd_boundary.twin_points), max |x^2 - V_1|, critical_tau (closed form) and
          anneal_critical (numerical, on the points x (f_A - f_B) / |f_A - f_B| in R^2 with a common offset),
          and the split amplitude on a tau grid. Paths in `batches` independent batches of n (seed = batch).

A heartbeat file (time, item, progress) is rewritten every 60 s; DONE_<part> marks the end.
Peak memory: harmonic, one world at a time (under 0.2 GB; harmonic.py); rd, one batch: views
n x (T + 1) x 147 x 8 bytes (235 MB at 200 x 1,000) plus the oracle at N = 7,492 (lagged.py: about 0.7 GB).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from project7_retention.pomdp import layouts as lo
from theory.symmetry import harmonic as hm
from theory.symmetry import rd_boundary as rd

SQUARE_HD = [('full', {}), ('axis', {}), ('parity', {}), ('const', {}), ('harmonic1', {}), ('harmonic2', {}),
             ('harmonic4', {}), ('absent', {}), ('harmonic1', {'hd_sigma': 2.0})]
HEX_HD = ['harmonic1', 'harmonic2', 'harmonic3', 'harmonic4', 'harmonic6', 'absent']
RD_L = (2, 16)
RD_MU = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)
SIGMA0 = 0.5


class Heartbeat:
    def __init__(self, path):
        self.path, self.item, self.done, self.total = Path(path), '', 0, 0
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop.is_set():
            self.path.write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} item={self.item} '
                                 f'progress={self.done}/{self.total}\n')
            self._stop.wait(60)

    def stop(self):
        self._stop.set()


def _append(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(row, default=float) + '\n')


def harmonic_worlds():
    for sym in ('s1', 's2', 's4'):
        for hd, extra in SQUARE_HD:
            yield dict(family='arena', symmetry=sym, hd=hd, **extra)
    for sym in ('C1', 'C2', 'C3', 'C6'):
        for hd in HEX_HD:
            yield dict(family='hex_arena', symmetry=sym, hd=hd)


def run_harmonic(out: Path, hb: Heartbeat, n: int, T: int):
    items = list(harmonic_worlds())
    hb.total = len(items)
    for p in items:
        hb.item = json.dumps(p)
        q = dict(p)
        w = lo.make(q.pop('family'), **q)
        t0 = time.time()
        row = dict(params=p, spec_hash=w.spec_hash(), check=hm.check(w))
        lat = [k for k in ('quarter_turn', 'rotation', 'half_turn') if k in w.latents]
        row['late_bound'] = hm.late_bound(w, lat[0], n=n, T=T) if lat else None
        row['seconds'] = time.time() - t0
        _append(out / 'harmonic.jsonl', row)
        hb.done += 1


def run_rd(out: Path, hb: Heartbeat, n: int, T: int, batches: int):
    items = [(L, mu) for L in RD_L for mu in RD_MU]
    hb.total = len(items)
    for L, mu in items:
        hb.item = f'L={L} mu={mu}'
        w = lo.make('graded_lag', L=L, mu=mu, sigma0=SIGMA0)
        t0 = time.time()
        parts = [rd.twin_points(w, n=n, T=T, seed=b) for b in range(batches)]
        x = np.concatenate([p['x'] for p in parts])
        v1 = np.concatenate([p['v1'] for p in parts])
        vk = np.concatenate([p['vk'] for p in parts])
        wts = np.ones(len(x))
        row = dict(L=L, mu=mu, sigma0=SIGMA0, d_prime=2 * mu / SIGMA0, spec_hash=w.spec_hash(), n=n, T=T,
                   batches=batches, n_events=int(len(x)), delta=parts[0]['delta'], D=parts[0]['D'],
                   v1_pred_mean=float(v1.mean()) if len(v1) else float('nan'),
                   vk_pred_mean=float(vk.mean()) if len(vk) else float('nan'),
                   vk_all_mean=float(np.mean([p['vk_mean'] for p in parts])),
                   x2_minus_v1_max=float(np.abs(x ** 2 - v1).max()) if len(x) else float('nan'))
        if len(x) and np.any(x != 0):
            tc = rd.critical_tau(x, wts)
            # numerical check: annealing on points in R^2, the twin direction plus a common offset
            pts = np.stack([x, np.full(len(x), 0.3)], 1)
            row.update(tau_c_closed=tc, tau_c_closed_centred=rd.critical_tau(x, wts, centred=True),
                       mean_x=float(x.mean()), tau_c_anneal=rd.anneal_critical(pts, wts),
                       split_curve=[(f, rd.split_amplitude(x, wts, f * tc)) for f in
                                    (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.01, 1.1, 1.5)])
        row['seconds'] = time.time() - t0
        _append(out / 'rd.jsonl', row)
        hb.done += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('harmonic', 'rd'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--T', type=int, default=200)
    ap.add_argument('--batches', type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f'{a.part}.jsonl'
    if target.exists():
        raise FileExistsError(f'{target} exists; a result is never overwritten')
    hb = Heartbeat(out / f'HEARTBEAT_{a.part}')
    if a.part == 'harmonic':
        run_harmonic(out, hb, a.n, a.T)
    else:
        run_rd(out, hb, a.n, a.T, a.batches)
    hb.stop()
    (out / f'DONE_{a.part}').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')


if __name__ == '__main__':
    main()
