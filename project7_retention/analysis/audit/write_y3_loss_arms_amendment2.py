#!/usr/bin/env python3
"""Writes and freezes predictions/Y3_loss_arms_amendment2.json: the owner's decision on the Y3 loss arms (21 November
2026): 12 seeds per arm, original Y3 at seeds 20-31, margin 0.03. Hash: sha256 of json.dumps(amendment block,
sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.

CLI: write_y3_loss_arms_amendment2.py --base B --amend1 A1 --out FILE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import time
from pathlib import Path

import numpy as np
from scipy import stats

MARGIN = 0.03
SEEDS = list(range(20, 32))


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--amend1', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    for f in (a.base, a.amend1):
        if os.access(f, os.W_OK):
            raise SystemExit(f'{f} is not read-only')
    base, am1 = json.load(open(a.base)), json.load(open(a.amend1))
    orig = base['registration']['original_end_states_known']
    pooled = np.array(list(orig['D_pooled_per_seed'].values()), float)
    sd = float(pooled.std(ddof=1))
    hw = {n: float(stats.t.ppf(0.95, n - 1) * sd / np.sqrt(n)) for n in (5, 10, 12)}
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        decided_by='owner, through the parent agent, 21 November 2026: option 1, extended',
        statement='written after Y3_loss_arms.json and Y3_loss_arms_amendment1.json were frozen and before any arm '
                  'network was trained or scored; replaces only the rules named here',
        amends=[dict(file='Y3_loss_arms.json', content_sha256=base['content_sha256'], file_sha256=sha(a.base)),
                dict(file='Y3_loss_arms_amendment1.json', content_sha256=am1['content_sha256'], file_sha256=sha(a.amend1))],
        seeds=dict(
            arm_L=SEEDS, arm_E=SEEDS,
            original_Y3=dict(seeds=SEEDS,
                             record=[20, 21, 22, 23, 24],
                             cohort_A=[25, 26, 27, 28, 29],
                             new=[30, 31],
                             cohort_note='cohort A seeds 25-29 (in training; config identical to the original except '
                                         'the seed, checked before scoring by a config diff with 0 mismatches other than '
                                         'the seed) enter as original-Y3 data under this registration only; their '
                                         'cohort A figure 4 analysis (cohortA_fig4.json) stays separate and is '
                                         'unaffected',
                             new_note='seeds 30-31 of the original Y3 are new networks with the original config and '
                                      'code tree, differing only in the seed'),
            worlds='the 8 Y3 worlds y3_wall_{n1,n2}_{r1,r2} and y3_odour_{n1,n2}_{r1,r2}',
            networks=dict(arm_L=96, arm_E=96, original_new=16, original_total=96, total_new=208)),
        outcome='unchanged from Y3_loss_arms.json: the registered Y3 dq per world (code of record), D = dq_wall - '
                'dq_odour per level and seed, the per-seed mean of D over the 4 levels; every untrained baseline at the '
                'same seed (seeds 25-31 scored with --init-seeds where no untrained score of record exists)',
        interval='t-interval over the 12 seeds (df 11): two-sided 90% interval, whose bounds are the one-sided 95% '
                 'bounds; arm L against the original paired by seed (Delta = D_O - D_L per seed)',
        decision=dict(
            margin=MARGIN,
            margin_reason='owner decision on the proposal: at 12 seeds and the original seed SD the 90% half-width is '
                          f'{hw[12]:.3f}, at or below the margin, so "vanishes" is reachable; the margin is 60% of the '
                          'original pooled D (0.050). The original level n1_r2 (D 0.028) lies inside it; the decision '
                          'is on the pooled statistic, not per level',
            vanishes='90% interval of D_L inside [-0.03, 0.03] and lower bound of Delta > 0',
            shrinks='lower bound of Delta > 0 and not vanishes',
            salience_or_information='lower bound of D_L > 0 and lower bound of Delta <= 0',
            inconclusive='every other outcome',
            replaces='the 0.025 margin and the 5-seed interval of Y3_loss_arms.json'),
        arm_E='secondary and descriptive, as registered: scaling the wall input changes salience and loss weight '
              'together; D_E and D_O - D_E reported with the same intervals, no verdict',
        arm_E_scoring_requirement='unchanged from Y3_loss_arms_amendment1.json: arm E networks are scored with their '
                                  'recorded gains applied (senses_retention.collect with bridge.layout(world, gains) '
                                  'and the gain-aware input check, a separate module hashed before any arm E network is '
                                  'scored), with the check of gains, layout and rebuilt variance; a scorer without the '
                                  'gains gives invalid results',
        original_D_before_these_runs=dict(
            D_pooled_5_seeds=orig['D_pooled'],
            statement='the original D at 5 seeds is 0.050 with a one-sided 95% lower bound of -0.002: the wall-over-'
                      'odour gain is not established before these runs',
            seed_sd=sd, expected_half_width_at_original_sd={str(n): v for n, v in hw.items()}))
    doc = dict(experiment='Y3_loss_arms_amendment2', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1, default=float)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=block['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=sha(a.out), half_width=hw)))


if __name__ == '__main__':
    main()
