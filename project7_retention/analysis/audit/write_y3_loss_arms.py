#!/usr/bin/env python3
"""Writes and freezes predictions/Y3_loss_arms.json (owner-approved training of two Y3 arms, 21 November 2026).
Reads the original Y3 dq of record (senses_fig4_20261120/scores) to state the original D per level and seed; hash
= sha256 of json.dumps(registration block, sort_keys=True, separators=(',', ':')); read-only; refuses to overwrite.

CLI: write_y3_loss_arms.py --scores DIR --code-root REPO --out predictions/Y3_loss_arms.json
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

LEVELS = ('n1_r1', 'n1_r2', 'n2_r1', 'n2_r2')
MARGIN = 0.025


def dq(scores: Path, tag: str) -> dict:
    t = json.load(open(scores / f'Y3_{tag}.json'))
    u = json.load(open(scores / f'Y3_{tag}_init.json'))
    return {int(s): t['seeds'][s]['at_scored']['q'] - u['seeds'][s]['at_scored']['q'] for s in t['seeds'] if s in u['seeds']}


def t90(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(mean=float(v.mean()), lo90=float(v.mean() - h), hi90=float(v.mean() + h), sd=float(v.std(ddof=1)), n=len(v))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    D = {}
    for lv in LEVELS:
        w, o = dq(a.scores, f'y3_wall_{lv}'), dq(a.scores, f'y3_odour_{lv}')
        D[lv] = {s: w[s] - o[s] for s in sorted(set(w) & set(o))}
    seeds = sorted(set.intersection(*[set(d) for d in D.values()]))
    pooled = [float(np.mean([D[lv][s] for lv in LEVELS])) for s in seeds]
    sr = a.code_root / 'project7_retention/analysis/senses_retention.py'
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        approved_by='owner (training approved), through the parent agent, 21 November 2026',
        question='Does the wall-over-odour retention gain of the original Y3 come from the squared-error loss weighting '
                 'each channel by its variance? (Y3 input audit: wall total input variance 7.0-14.9 times odour at '
                 'matched levels; the twin-distinguishing component only 0.88-1.91 times.)',
        arms=dict(
            L='squared error of each sense column divided by that column\'s training variance; vision at weight 1; '
              'worlds, inputs and initialisation as the original Y3',
            E='the wall input scaled down to the odour total variance of the same level, dimension unchanged; '
              'loss as the original',
            common='the 8 Y3 worlds y3_wall_{n1,n2}_{r1,r2} and y3_odour_{n1,n2}_{r1,r2}; seeds 20-24; 80,000 updates; '
                   'the trainer\'s new code tree (its hash recorded in every run config; any difference from the '
                   'original Y3 config other than the arm\'s change is listed by the trainer before scoring)'),
        outcome=dict(
            per_world='the registered Y3 dq: q(trained) - q(untrained, same seed, same world, same scored steps), at the '
                      'payoff onsets (senses_retention.py score, code of record unchanged, sha256 ' + hashlib.sha256(sr.read_bytes()).hexdigest() + ')',
            untrained='arm L: the original untrained scores of record, provided arm L ckpt_0 equals the original ckpt_0 '
                      'of the same world and seed (checked, max abs difference 0); otherwise scored with --init-seeds on '
                      'arm L. Arm E: scored with --init-seeds on the arm E world (its inputs differ)',
            per_level='D = dq_wall - dq_odour, same level and seed',
            primary_statistic='per seed, the mean of D over the 4 levels (the seed is the replication unit); arm L '
                              'D_L against the original D_O; Delta = D_O - D_L per seed (paired by seed, levels '
                              'matched inside the mean)',
            interval='t-interval over the 5 seeds (df 4): two-sided 90% interval, whose bounds are the one-sided 95% '
                     'bounds used below'),
        decision=dict(
            margin=MARGIN,
            margin_reason='half the original pooled D (0.050); below every original per-level mean D (smallest 0.028), '
                          'so no original level would itself count as vanished; a gain halved or more counts as gone',
            vanishes='90% interval of D_L inside [-0.025, 0.025] and lower bound of Delta > 0',
            shrinks='lower bound of Delta > 0 and not vanishes',
            salience_or_information='lower bound of D_L > 0 and lower bound of Delta <= 0',
            inconclusive='every other outcome'),
        predictions=dict(
            loss_account='D_L is not above 0 (lower bound of D_L <= 0) and is below the original (lower bound of Delta '
                         '> 0); its strongest form is "vanishes"',
            salience_or_information_account='D_L stays above 0 (lower bound of D_L > 0)',
            falsifiers=['the loss account is falsified if the lower bound of D_L is above 0 or the lower bound of '
                        'Delta is at or below 0',
                        'the salience or information account is falsified if the lower bound of D_L is at or below 0 '
                        'and the lower bound of Delta is above 0']),
        arm_E='secondary and descriptive: scaling the wall input changes its salience (input magnitude) and its loss '
              'weight (the wall column is a prediction target) together, so arm E alone cannot separate the two '
              'accounts; D_E and D_O - D_E are reported with the same intervals, no verdict',
        n=dict(networks_per_arm=40, total=80, worlds=8, seeds=[20, 21, 22, 23, 24]),
        original_end_states_known=dict(
            note='the original Y3 end states are known (EXPERIMENT_LEDGER sections 35-38; this audit); the original D '
                 'per level and seed is recorded here from the scores of record',
            source=str(a.scores), D_per_level_and_seed={lv: {str(s): v for s, v in d.items()} for lv, d in D.items()},
            D_pooled_per_seed=dict(zip([str(s) for s in seeds], pooled)), D_pooled=t90(pooled),
            D_per_level={lv: t90(list(d.values())) for lv, d in D.items()}),
        limits=['the original pooled D is not above 0 at the seed level: mean 0.050, 90% interval [-0.002, 0.101] '
                '(n = 5); the loss-account bar ("not above 0") is already met by the original itself, so the '
                'comparison with the original (Delta) carries the test',
                'at the original seed SD (0.054) the 90% half-width at n = 5 is 0.052, larger than the margin 0.025: '
                '"vanishes" is reachable only if arm L is far less variable; the vanishes-against-shrinks distinction '
                'is underpowered at 5 seeds',
                'about 11-12 seeds per arm (paired with the same original seeds) give a half-width at or below 0.03; '
                'adding seeds requires a separate amendment before any arm network is scored'],
        scoring='senses_retention.py score --exp Y3 --tag <world> --runs <the arm\'s run folder only> (arm L shares spec '
                'hashes with the original, so the run folder, not the spec hash, separates the arms); arm E worlds by '
                'the documents the trainer registers before scoring, with --predictions <that file>')
    doc = dict(experiment='Y3_loss_arms', registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1, default=float)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=block['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=hashlib.sha256(a.out.read_bytes()).hexdigest(), D_pooled=block['original_end_states_known']['D_pooled'])))


if __name__ == '__main__':
    main()
