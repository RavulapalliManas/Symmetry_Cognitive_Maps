#!/usr/bin/env python3
"""X0.1 table: published value against the 3 reproduced seeds, by the frozen acceptance rule.

    python -m project7_retention.reproduction.compare --res RES --predictions project7_retention/predictions \
        --out RES/x01_table.csv

Reads predictions/X0.1_<result>.json (published values and rule; content hash checked first) and the
analysis outputs RES/out/<step>/ written by analyze_cpu.sh. One row per published entry:
published mean or value, its n, min and max; the reproduced value per seed (20, 21, 22); their
mean, min and max; and the verdict (PASS, FAIL, or NOT RUN when the outputs do not exist).
Rules (frozen in the prediction files): A = reproduced mean inside [published min, max];
B = published scalar inside [reproduced min, max]; C = equal within relative 1e-3.
--write-reproduced FILE lists every PASS entry with its per-seed values (the regression list).
Memory: the output tables, a few MB.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from project7_retention.analysis.pomdp_predictions import verify

SEEDS = (20, 21, 22)


def _csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


class Outputs:
    def __init__(self, res: Path):
        self.o = res / 'out'

    def per_seed(self, df, col, **where):
        if df is None:
            return None
        for k, v in where.items():
            df = df[df[k].astype(str) == str(v)]
        if df.empty:
            return None
        return {int(s): float(g[col].mean()) for s, g in df.groupby('seed')}

    def get(self, result, key):  # -> {seed: value} or scalar or None
        o = self.o
        if key.startswith('archive_C2_contrast'):
            return None             # not recomputed: archive-only readout, code deleted
        m = re.match(r'archive_PAA_gain_(s\d)$', key)
        if m:                       # published metric (compute_PAA_gain), one value per seed pair, keyed by seed_a
            df = _csv(o / 'sci_k5/ra_sci_paa.csv')
            if df is None:
                return None
            df = df[df.condition == m[1]]
            return {int(r.seed_a * 100 + r.seed_b): float(r.paa_original) for r in df.itertuples()}
        m = re.match(r'c2_phase_(s\d)_(\w+)$', key)
        if m:
            return self.per_seed(_csv(o / 'phase_block_k5/phase_block.csv'), 'phase_block', condition=m[1], hd_mode=m[2])
        m = re.match(r'c4_phase_s4_(\w+)$', key)
        if m:
            return self.per_seed(_csv(o / 'phase_block_k5/phase_block.csv'), 'c4_block', condition='s4', hd_mode=m[1])
        m = re.match(r'(?:ra_isotypic_(s\d)_full|archive_RA_(s\d))$', key)
        if m:
            return self.per_seed(_csv(o / 'spectrum_k5/spectrum.csv'), 'RA', condition=m[1] or m[2], hd_mode='full')
        m = re.match(r'archive_SCI_(s\d)$', key)
        if m:
            return self.per_seed(_csv(o / 'sci_k5/ra_sci_networks.csv'), 'sci_cosine', condition=m[1])
        m = re.match(r'replay_cov_ratio_k(\d)_(\w+)$', key)
        if m:
            df = _csv(o / f'replay_k{m[1]}/replay.csv')
            if df is not None:
                df = df.assign(ratio=df.off_cov / df.wake_cov)
            return self.per_seed(df, 'ratio', condition='s2', hd_mode=m[2])
        m = re.match(r'phase_k(\d)_(\w+)$', key)
        if m:
            return self.per_seed(_csv(o / f'phase_k{m[1]}/phase.csv'), 'phase_acc', condition='s2', hd_mode=m[2])
        m = re.match(r'room_(gen|seen)_d(\d)p(\d\d)$', key)
        if m:
            df = _csv(o / 'weakbreak/weakbreak_snr.csv')
            if df is None:
                return None
            df = df[np.isclose(df.d_prime, float(f'{m[2]}.{m[3]}'), atol=0.006)]
            return self.per_seed(df, f'room_{m[1]}')
        if key == 'spearman_room_gen_vs_dprime':
            df = _csv(o / 'weakbreak/weakbreak_snr.csv')
            if df is None:
                return None
            from scipy.stats import spearmanr
            return {int(s): float(spearmanr(g.d_prime, g.room_gen).statistic) for s, g in df.groupby('seed')}
        m = re.match(r'(half_lag_net_logit|half_lag_net_knn)$', key)
        if m:
            return self._retention('translation', m[1])
        m = re.match(r'rho_tail_logit_(roomaux|base_tr)$', key)
        if m:
            return self._retention('roomaux' if m[1] == 'roomaux' else 'translation', 'rho_tail_net_logit')
        if key in ('V_prediction_payoff', 'room_step_share_r', 'ratio_report_p0008_over_prediction'):
            p = o / 'payoff/payoff_ratio.txt'
            if not p.exists():
                return None
            t = p.read_text()
            pat = {'V_prediction_payoff': r'V \(prediction payoff per knowable room step\) = ([0-9.e-]+)',
                   'room_step_share_r': r'r = ([0-9.]+)',
                   'ratio_report_p0008_over_prediction': r'p = 0\.008: report payoff [0-9.e-]+, ratio to prediction ([0-9.]+)'}
            return float(re.search(pat[key], t).group(1))
        if key == 'L_ref_val_loss_th0to5':
            return self.per_seed(_csv(o / 'lref/worth_lref.csv'), 'val_loss_th0to5')
        m = re.match(r'contrast_corrected_c(\d+)_side_V(\d)$', key)
        if m:
            df = _csv(o / f'contrast_c{m[1]}/contrast_corrected_c{m[1]}.csv')
            if df is None:
                return None
            return float(df[df.latent == 'side'][f'value_k{m[2]}_mean'].iloc[0])
        if key in ('dimW_95', 'r2_ablW', 'r2_intact'):
            return self.per_seed(_csv(o / 'memory/r3causal_memory_networks.csv'), key)
        if key == 'translation_frac_one_shared_fp':
            df = _csv(o / 'dynamics/fixed_points_translation.csv')
            if df is None:
                return None
            df = df[(df.finder == 'iterate') & (df.condition == 'actual')]
            return {int(s): float(((g['n_fp_tol0.01'] == 1) & (g.n_fp_shared_by_rooms >= 1)).mean())
                    for s, g in df.groupby('seed')}
        if key == 'rotation_frac_two_or_more_fp':
            df = _csv(o / 'dynamics/fixed_points_rotation.csv')
            if df is None:
                return None
            df = df[(df.finder == 'iterate') & (df.condition == 'identical')]
            return {int(s): float((g['n_fp_tol0.01'] >= 2).mean()) for s, g in df.groupby('seed')}
        m = re.match(r'jacobian_abs_lmax_(translation|rotation)$', key)
        if m:
            df = _csv(o / f'dynamics/jacobian_{m[1]}.csv')
            if df is None:
                return None
            return self.per_seed(df, 'abs_l1_median')   # aggregate() takes abs_lmax_* over this column
        raise KeyError(f'{result}: no reproduced quantity for {key}')

    def _retention(self, arm, col):
        out = {}
        for s in SEEDS:
            p = self.o / f'retention_{arm}_{s}/{arm}_{s}_summary.csv'
            if p.exists():
                out[s] = float(pd.read_csv(p)[col].iloc[0])
        return out or None


def verdict(rule, pub, rep):
    if rule == 'C':
        return 'PASS' if np.isclose(rep, pub['value'], rtol=1e-3, atol=0) else 'FAIL'
    v = np.array(list(rep.values()), float)
    if rule == 'A':
        return 'PASS' if pub['min'] <= v.mean() <= pub['max'] else 'FAIL'
    return 'PASS' if v.min() <= pub['value'] <= v.max() else 'FAIL'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True, type=Path)
    ap.add_argument('--predictions', required=True, type=Path)
    ap.add_argument('--out', required=True)
    ap.add_argument('--write-reproduced', default=None,
                    help='new file listing every PASS entry with its reproduced values (for test_reproduction.py)')
    a = ap.parse_args(argv)
    outs, rows, passed = Outputs(a.res), [], []
    for pf in sorted(a.predictions.glob('X0.1_*.json')):
        assert verify(pf), f'content hash mismatch: {pf}'
        doc = json.loads(pf.read_text())['entries']['published']['document']
        for key, pub in doc['entries'].items():
            rep = outs.get(doc['result'], key)
            row = dict(result=doc['result'], entry=key, rule=pub['rule'],
                       published=pub.get('mean', pub.get('value')), published_n=pub.get('n', pub.get('n_published')),
                       published_min=pub.get('min'), published_max=pub.get('max'))
            if isinstance(rep, dict):
                row['values'] = ';'.join(f'{k}={v:.6g}' for k, v in sorted(rep.items()))
            if rep is None or (isinstance(rep, dict) and len(rep) < len(SEEDS) and pub['rule'] != 'C'):
                row['verdict'] = 'NOT RUN' if not rep else f'INCOMPLETE ({len(rep)} of {len(SEEDS)})'
            elif isinstance(rep, dict):          # keys: seeds, or seed pairs (100 * seed_a + seed_b) for PAA
                v = np.array([rep[k] for k in sorted(rep)])
                row.update({f'seed_{s}': rep[s] for s in SEEDS if s in rep}, repro_mean=v.mean(), repro_min=v.min(),
                           repro_max=v.max(), verdict=verdict(pub['rule'], pub, rep))
            else:
                row.update(repro_mean=rep, verdict=verdict(pub['rule'], pub, rep))
            rows.append(row)
            if row['verdict'] == 'PASS':
                passed.append(dict(result=doc['result'], entry=key,
                                   values={str(k): v for k, v in rep.items()} if isinstance(rep, dict) else rep))
    if a.write_reproduced:
        with open(a.write_reproduced, 'x') as f:
            json.dump(dict(res=str(a.res), entries=passed), f, indent=1)
    cols = ['result', 'entry', 'rule', 'published', 'published_n', 'published_min', 'published_max',
            'seed_20', 'seed_21', 'seed_22', 'values', 'repro_mean', 'repro_min', 'repro_max', 'verdict']
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(pd.DataFrame(rows).groupby(['result', 'verdict']).size().to_string())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
