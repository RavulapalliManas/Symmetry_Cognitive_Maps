#!/usr/bin/env python3
"""L5 numbers for the theory section of the paper (paper/sections/06_theory.tex), from result files only.

Inputs (copies of the result files of record; originals on cpu-angad, ~/symm/results/project7/L5_20261119/):
  reports/data/L5_full/summary.json             analysis_full/summary.json (full grid, theory.minimal.analysis_full)
  reports/data/L5_full/agreement_aligned.csv    analysis_full, one row per cell, aligned initial weights
  reports/data/L5_full/agreement_random.csv     analysis_full, random initial weights
  reports/data/L5_full/reduced_summary.json     analysis/summary.json (reduced grid, limits, theory phase grid)
Output:
  reports/data/L5_paper_numbers.csv   one row per quantity: value, description (read by paper/numbers/gen_macros.py)

    python project7_retention/analysis/l5_paper_numbers.py
"""
from __future__ import annotations

from pathlib import Path

import json
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'reports' / 'data' / 'L5_full'
OUT = ROOT / 'reports' / 'data' / 'L5_paper_numbers.csv'
WIENER_TOL = 0.05     # final memory within 5% of the Wiener asymptote (theory/minimal/NOTES.md section 5.3)
MODE_EXCESS = 0.10    # final memory above the one-mode asymptote by more than 10%
COLLAPSE_BAR = 0.04   # collapse acceptance bar, log10 units, set before the runs (NOTES.md section 4)


def code_constant(path: Path, pattern: str) -> float:
    """One number read from the code that produced the runs; the pattern must match exactly once."""
    m = re.findall(pattern, path.read_text())
    if len(m) != 1:
        raise ValueError(f'{pattern!r} matches {len(m)} times in {path}')
    return float(m[0])


def settings():
    """Model and analysis settings, read from the code (its sha256 is in reports/data/L5_full/manifest.json)."""
    mini = ROOT.parent / 'theory' / 'minimal'
    test = ROOT.parent / 'tests' / 'project7_retention' / 'test_minimal_model.py'
    seeds = re.findall(r"'--seeds'.*default=\[([0-9, ]+)\]", (mini / 'sweep.py').read_text())
    if len(seeds) != 1:
        raise ValueError('sweep.py --seeds default not found exactly once')
    d_all = re.findall(r'^D_ALL = \(([0-9, ]+)\)', (mini / 'sweep.py').read_text(), re.M)
    if len(d_all) != 1:
        raise ValueError('sweep.py D_ALL not found exactly once')
    return {
        'set_T': (code_constant(mini / 'process.py', r'\n    T: int = (\d+)'), 'episode length T (process.py)'),
        'set_t0': (code_constant(mini / 'process.py', r'\n    t0: int = (\d+)'), 'cue step t0 (process.py)'),
        'set_hidden': (code_constant(mini / 'sweep.py', r"'--hidden', type=int, default=(\d+)"),
                       'hidden units (sweep.py default)'),
        'set_seeds': (len(seeds[0].split(',')), 'seeds per cell (sweep.py default)'),
        'set_D_max': (max(int(x) for x in d_all[0].split(',')), 'largest delay D in the grid (sweep.py D_ALL)'),
        'set_agree_pct': (100 * code_constant(mini / 'analysis.py', r'\nTOL = ([0-9.]+)'),
                          'agreement tolerance, percent (analysis.py TOL)'),
        'set_split_frac': (code_constant(mini / 'analysis.py', r'\nTHETA_REL = ([0-9.]+)'),
                           'split threshold, fraction of the asymptote (analysis.py THETA_REL)'),
        'set_energy_episodes': (code_constant(test, r'sample\(\[p\], ([0-9_]+),').__int__(),
                                'Monte Carlo episodes in the energy test'),
        'set_energy_pct': (100 * code_constant(test, r'< ([0-9.]+) \* mc'), 'energy test tolerance, percent'),
        'set_wiener_pct': (100 * WIENER_TOL, 'Wiener asymptote tolerance, percent (this script)'),
        'set_mode_pct': (100 * MODE_EXCESS, 'one-mode excess threshold, percent (this script)'),
        'set_collapse_bar': (COLLAPSE_BAR, 'collapse acceptance bar, log10 units (NOTES.md section 4)'),
    }


def quantities():
    full = json.load(open(SRC / 'summary.json'))
    red = json.load(open(SRC / 'reduced_summary.json'))
    q = {}
    for init in ('aligned', 'random'):
        a = full[f'agreement_{init}']
        q[f'n_networks_{init}'] = (a['n_networks'], f'networks per initial weight ({init}), full grid')
        q[f'n_cells_{init}'] = (a['n_cells'], f'cells with v > 0 ({init})')
        q[f'n_theory_finite_{init}'] = (a['n_theory_finite'], f'cells where the per-mode theory splits ({init})')
        q[f'n_pass_finite_{init}'] = (a['n_pass_median_finite'],
                                      f'of those, simulated split time within 10% of theory, seed median ({init})')
        q[f'n_sim_split_theory_none_{init}'] = (a['n_split_sim_finite_theory_inf'],
                                                f'cells where the simulation splits and the theory does not ({init})')
        q[f'n_theory_split_sim_none_{init}'] = (a['n_split_sim_inf_theory_finite'],
                                                f'cells where the theory splits and the simulation does not ({init})')

    # Collapse test on simulated split times (aligned), every (dprime, sigma) slice x delay floor.
    fits = {k: v for k, v in full.items() if k.startswith('collapse_sim_aligned_')}
    forms = ('separable', 'shift', 'geometric', 'value_only')
    best = {k: min(forms, key=lambda f: v[f]['rms']) for k, v in fits.items()}
    shift_rms = np.array([v['shift']['rms'] for v in fits.values()])
    value_rms = np.array([v['value_only']['rms'] for v in fits.values()])
    q['n_collapse_fits'] = (len(fits), 'collapse fits on simulated split times (slices x delay floors)')
    q['n_collapse_shift_best'] = (sum(b == 'shift' for b in best.values()), 'fits where the shift form has lowest RMS')
    q['collapse_shift_rms_min'] = (shift_rms.min(), 'shift form RMS, log10 units, minimum over fits')
    q['collapse_shift_rms_max'] = (shift_rms.max(), 'shift form RMS, log10 units, maximum over fits')
    q['collapse_value_rms_min'] = (value_rms.min(), 'value-only RMS, minimum over fits')
    q['collapse_value_rms_max'] = (value_rms.max(), 'value-only RMS, maximum over fits')
    # Acceptance rule set before the runs (theory/minimal/NOTES.md section 4): a form holds if its RMS <= 0.04.
    for dmin in (1, 0):
        sub = {k: v for k, v in fits.items() if k.endswith(f'_Dmin{dmin}')}
        q[f'collapse_n_Dmin{dmin}'] = (len(sub), f'fits with D >= {dmin}')
        q[f'collapse_shift_pass_Dmin{dmin}'] = (sum(v['shift']['rms'] <= COLLAPSE_BAR for v in sub.values()),
                                               f'D >= {dmin}: fits where the shift form passes (RMS <= {COLLAPSE_BAR})')
        q[f'collapse_separable_pass_Dmin{dmin}'] = (sum(v['separable']['rms'] <= COLLAPSE_BAR for v in sub.values()),
                                                   f'D >= {dmin}: fits where the separable form passes')
    exc = [k for k, b in best.items() if b != 'shift']
    if len(exc) != 1:
        raise ValueError(f'expected exactly one fit where shift is not best, found {exc}')
    e = fits[exc[0]]
    dp, sg = re.fullmatch(r'collapse_sim_aligned_dprime([0-9.]+)_sigma([0-9.]+)_Dmin1', exc[0]).groups()
    q['collapse_exception_dprime'] = (float(dp), 'exception slice: dprime')
    q['collapse_exception_sigma'] = (float(sg), 'exception slice: sigma')
    q['collapse_exception_separable_rms'] = (e['separable']['rms'], f'exception {exc[0]}: separable RMS')
    q['collapse_exception_shift_rms'] = (e['shift']['rms'], f'exception {exc[0]}: shift RMS')
    q['collapse_exception_n'] = (e['n_finite'], f'exception {exc[0]}: finite cells')

    # Theory phase grid (eps 0.1, D >= 1): fitted delay offsets h(D) and the geometric (constant discount) form.
    t = red['collapse_theory_eps0.1_Dmin1']
    h = t['shift']['h_D']
    steps = np.diff([h[k] for k in sorted(h, key=int)])
    q['theory_n_cells'] = (t['n_finite'], 'theory phase grid, eps 0.1, D >= 1: finite cells')
    q['theory_shift_rms'] = (t['shift']['rms'], 'theory phase grid: shift RMS')
    q['theory_separable_rms'] = (t['separable']['rms'], 'theory phase grid: separable RMS')
    q['theory_geometric_rms'] = (t['geometric']['rms'], 'theory phase grid: geometric (constant discount) RMS')
    q['theory_h_step_first'] = (steps[0], 'theory: h(D) step from D = 1 to 2, decades')
    q['theory_h_step_last'] = (steps[-1], f'theory: h(D) step from D = {len(steps)} to {len(steps) + 1}, decades')

    # Asymptote: one-mode against Wiener (unconstrained kernel). Only cells whose simulation splits within the
    # horizon test an asymptote; unsplit cells end with memory near 0 (seed-median M_end / M_W = 0.0).
    for init in ('aligned', 'random'):
        c = pd.read_csv(SRC / f'agreement_{init}.csv')
        c = c[(c.v > 0) & np.isfinite(c.T_sim)]
        q[f'asym_n_{init}'] = (len(c), f'cells with v > 0 whose simulation splits ({init})')
        q[f'asym_wiener_{init}'] = (int((abs(c.M_end / c.M_inf_wiener - 1) <= WIENER_TOL).sum()),
                                    f'final memory within {WIENER_TOL:.0%} of the Wiener asymptote ({init})')
        q[f'asym_above_mode_{init}'] = (int((c.M_end > (1 + MODE_EXCESS) * c.M_inf_mode).sum()),
                                        f'final memory above the one-mode asymptote by > {MODE_EXCESS:.0%} ({init})')

    # Trivial limits.
    for init in ('aligned', 'random'):
        c = pd.read_csv(SRC / f'agreement_{init}.csv')
        z = c[c.v == 0]
        q[f'v0_n_{init}'] = (len(z), f'cells with v = 0 ({init})')
        q[f'v0_max_mem_end_{init}'] = (float(abs(z.mem_end).max()), f'v = 0: largest final |E[y_pay z]| ({init})')
        q[f'v0_max_mem_init_{init}'] = (float(abs(z.mem_init).max()), f'v = 0: largest initial |E[y_pay z]| ({init})')
    r = [x['T_frozen'] / x['T_trained'] for init in ('aligned', 'random') for x in red[f'limit_D0_{init}']
         if x['T_trained'] and x['T_frozen']]
    q['D0_freeze_ratio_min'] = (min(r), 'D = 0: split time with W_h frozen over trained, minimum (both inits)')
    q['D0_freeze_ratio_max'] = (max(r), 'D = 0: split time with W_h frozen over trained, maximum (both inits)')
    q['D0_freeze_n'] = (len(r), 'D = 0: cells compared (both inits)')
    return q


def main():
    rows = [dict(quantity=k, value=v, description=d) for k, (v, d) in {**settings(), **quantities()}.items()]
    df = pd.DataFrame(rows)
    if not np.isfinite(df.value.astype(float)).all():
        raise ValueError('non-finite value')
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
