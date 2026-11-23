#!/usr/bin/env python3
"""Writes and freezes predictions/Y3_loss_arms_amendment3.json (21 November 2026): arm E as a wall-only ensemble
paired with the original odour networks; df = 11 restated; the expected 90% half-width at n = 12 for the margins in
question. Hash: sha256 of json.dumps(amendment block, sort_keys=True, separators=(',', ':')). Read-only.

CLI: write_y3_loss_arms_amendment3.py --base B --amend1 A1 --amend2 A2 --out FILE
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


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--amend1', type=Path, required=True)
    ap.add_argument('--amend2', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    prev = []
    for f in (a.base, a.amend1, a.amend2):
        if os.access(f, os.W_OK):
            raise SystemExit(f'{f} is not read-only')
        prev.append(dict(file=f.name, content_sha256=json.load(open(f))['content_sha256'], file_sha256=sha(f)))
    base = json.load(open(a.base))
    pooled = np.array(list(base['registration']['original_end_states_known']['D_pooled_per_seed'].values()), float)
    sd = float(pooled.std(ddof=1))
    hw12 = float(stats.t.ppf(0.95, 11) * sd / np.sqrt(12))
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        statement='written after Y3_loss_arms.json and amendments 1 and 2 were frozen and before any arm network was '
                  'trained or scored; changes only the rules named here',
        amends=prev,
        arm_E=dict(
            design='wall ensemble only: y3_wall_{n1,n2}_{r1,r2} with the registered gains (amendment 1), seeds 20-31; '
                   'no arm-E odour ensemble (the trainer showed it would duplicate the original configs, since the '
                   'odour gain is 1)',
            pairing='D_E per level and seed = dq(arm E wall) - dq(original odour, same level and seed); the original '
                    'odour networks are those of amendment 2 (record 20-24, cohort A 25-29, new 30-31)',
            untrained='arm E wall baselines scored with --init-seeds on the gained wall world through the gain-aware '
                      'scorer of amendment 1; original odour baselines as for the original',
            networks=48,
            role='secondary and descriptive, as registered'),
        seeds=dict(arm_L=list(range(20, 32)), original_Y3=list(range(20, 32)),
                   cohort_reuse='cohort A seeds 25-29 enter as original-Y3 data under this registration only (config '
                                'identical except the seed, checked before scoring); their cohort A figure 4 analysis '
                                'stays separate and unaffected'),
        primary_statistic='unchanged: per seed, the mean of D over the 4 levels; arm L against the original paired by '
                          'seed; t-interval over 12 seeds with df = 11 (two-sided 90%, bounds = one-sided 95% bounds); '
                          'the decision table and the falsifiers of Y3_loss_arms.json unchanged apart from df',
        margin=dict(
            in_force=0.03,
            source='Y3_loss_arms_amendment2.json (owner decision relayed by the parent: "Margin +-0.03, as you proposed")',
            conflict='a later parent message asked that the margin stay 0.025; it reached this workstream after '
                     'amendment 2 was frozen and conflicts with the owner decision recorded there; the margin is not '
                     'changed here; a change to 0.025 needs an explicit owner confirmation and a further amendment '
                     'before any arm network is scored',
            expected_half_width_n12=hw12, original_seed_sd=sd,
            reading=f'at the original seed SD the expected 90% half-width at n = 12 is {hw12:.3f}: below 0.03, so '
                    f'"vanishes" is reachable at margin 0.03 if arm L is as variable as the original; above 0.025, so '
                    'at margin 0.025 "vanishes" would need arm L to be less variable than the original (seed SD below '
                    f'{0.025 * np.sqrt(12) / stats.t.ppf(0.95, 11):.3f})'))
    doc = dict(experiment='Y3_loss_arms_amendment3', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1, default=float)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=block['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=sha(a.out), half_width_n12=hw12, sd=sd)))


if __name__ == '__main__':
    main()
