"""L5 analysis of the full simulation grid (672 cells x 3 seeds per initial weight), streamed.

Usage (cpu-angad, from ~/symm/repo, 4 threads, nice 19):
    python -m theory.minimal.analysis_full --runs RESULTS_DIR --out RESULTS_DIR/analysis_full

Same per-network quantities, agreement rule and collapse test as analysis.py, which reads the reduced grid.
Difference: one ensemble file is open at a time, and each network's trajectory is reduced by
analysis.per_network before the next is read. Peak memory: one ensemble's t and gain arrays
(240 networks x 20,001 log points x 2 arrays x 4 bytes, about 38 MB) plus the per-network rows; under 0.5 GB.
Outputs: networks_<init>.csv, agreement_<init>.csv, and summary.json with the agreement counts per init and the
collapse test on simulated split times for every (dprime, sigma) slice with at least 6 finite cells.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from theory.minimal.analysis import collapse_test, per_network, summarise, write_csv
from theory.minimal.sweep import manifest


def stream_networks(d: Path):
    rows = list(csv.DictReader(open(d / 'cells.csv')))
    for k in sorted({int(r['ensemble']) for r in rows}):
        with np.load(d / f'ens_{k}.npz') as z:
            t, gain = z['t'], z['gain']
            pi, pf = z['probe_init'], z['probe_final']
            for r in (r for r in rows if int(r['ensemble']) == k):
                j = int(r['member'])
                r = dict(r, t=t[j].astype(float), gain=gain[j].astype(float),
                         probe_init=float(pi[j]), probe_final=float(pf[j]))
                for key in ('v', 'dprime', 'sigma', 'lr'):
                    r[key] = float(r[key])
                r['D'], r['seed'] = int(r['D']), int(r['seed'])
                yield per_network(r)
            del t, gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'manifest.json').write_text(json.dumps(manifest(vars(args)), indent=1))
    summary = {}
    for init in ('aligned', 'random'):
        d = runs / f'full_{init}'
        if not (d / 'DONE').exists():
            continue
        nets = list(stream_networks(d))
        write_csv(out / f'networks_{init}.csv', nets)
        cells = summarise(nets)
        write_csv(out / f'agreement_{init}.csv', cells)
        comp = [c for c in cells if c['v'] > 0]
        fin = [c for c in comp if np.isfinite(c['T_theory'])]
        summary[f'agreement_{init}'] = dict(
            n_networks=len(nets), n_cells=len(comp), n_theory_finite=len(fin),
            n_pass_median=int(sum(c['pass'] for c in comp)),
            n_pass_median_finite=int(sum(c['pass'] for c in fin)),
            n_pass_all_seeds=int(sum(c['all_seeds_pass'] for c in comp)),
            n_split_sim_finite=int(sum(np.isfinite(c['T_sim']) for c in comp)),
            n_split_sim_finite_theory_inf=int(sum(np.isfinite(c['T_sim']) and np.isinf(c['T_theory']) for c in comp)),
            n_split_sim_inf_theory_finite=int(sum(np.isinf(c['T_sim']) and np.isfinite(c['T_theory']) for c in comp)))
        if init == 'aligned':
            slices = {}
            for c in comp:
                if np.isfinite(c.get('T_sim', np.inf)) and c['T_sim'] > 0:
                    slices.setdefault((c['dprime'], c['sigma']), []).append(c)
            for (dp, sg), sc in sorted(slices.items()):
                for dmin in (0, 1):
                    s = [c for c in sc if c['D'] >= dmin]
                    if len(s) < 6:
                        continue
                    res = collapse_test(np.log10([c['v'] for c in s]), [c['D'] for c in s],
                                        np.log10([c['T_sim'] for c in s]))
                    res['n_finite'] = len(s)
                    summary[f'collapse_sim_aligned_dprime{dp}_sigma{sg}_Dmin{dmin}'] = res
        del nets
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k.startswith('agreement')}, indent=1, default=float))


if __name__ == '__main__':
    main()
