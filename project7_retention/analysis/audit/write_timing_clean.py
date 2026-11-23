#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_clean.json (parent decision "End-state test", 22 November 2026, under the
owner's delegation), before any clean run. Hash: sha256 of json.dumps(registration, sort_keys=True,
separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_clean.py --repo DIR --tests TEXT --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from project7_retention.analysis.audit import timing_clean as tc
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    code = {p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/timing_clean.py',
                                         'project7_retention/analysis/audit/timing_endstate.py',
                                         'project7_retention/analysis/audit/timing_strength.py',
                                         'project7_retention/analysis/audit/repchange.py',
                                         'tests/project7_retention/test_audit_timing_clean.py')}
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        decided_by='parent agent under the owner\'s delegation (ledger "End-state test", 22 Nov 2026)',
        statement='written after T_timing_endstate was computed (D -0.115 [-0.199, -0.049], 133 of 140 networks clamped '
                  'outside the planted range; pooled planted curve -2.02 to -1.59) and after the exploratory Tobit; before '
                  'any clean run',
        question='With the existing step-0 latent code removed, does the strength measure still slope with delay at a '
                 'fixed planted strength, and is there a delay effect on the end-state strength beyond that bias?',
        networks='the 200 networks of T_timing_strength (40 timed worlds), step-0 checkpoint, registered held-out paths',
        projection='per network: R0 = step-0 residual class means of the registered latent (kept classes, all held-out '
                   'samples); V = the top principal directions of R0 holding 90% of its energy, at most 50; Q = I - V V^T; '
                   'clean step-0 states Xc = X0 Q; the remaining step-0 code (the measure on Xc against itself) is reported',
        plant=dict(vectors='the T_timing_floor unit vectors per label value, projected by Q and renormalised',
                   amplitude='a = sqrt(s tr Cov(Xc))', strengths=list(tc.STRENGTHS),
                   measure='T_timing_strength (S, L, S*) with Xc as step 0 and Xc + plant as the end'),
        coverage=dict(rule=f'at least {tc.COVERAGE_MIN} of the above-limit real networks (T_timing_strength rows) lie inside '
                           'the range of the all-network median planted log10 S* over the strengths',
                      if_not_met='the end-state difference is not computable as registered and is reported as such'),
        validation=dict(rule='at each strength, world-clustered OLS of log10 S* (clean plant) on log2(1 + delay) over the '
                             '200 networks: the 95% interval of the slope lies inside [-0.1, 0.1]',
                        verdict='PASS only if it holds at every strength'),
        endstate=dict(statistic='as T_timing_endstate (above-limit networks; D = real slope minus the slope of the matched '
                                'world offset; world-cluster bootstrap, 5,000 resamples), with the clean planted curves and '
                                'log10 strength axis of this file',
                      claim_rule='an end-state delay effect is claimed only if the interval of D excludes 0'),
        outcomes=['validation PASS and D interval below 0: delay lowers the end-state code strength beyond the measurement '
                  'bias, with a calibrated measure',
                  'validation PASS and D interval containing 0: no end-state delay effect beyond the bias',
                  'validation PASS and D interval above 0: longer delay goes with stronger end-state codes',
                  'validation FAIL (the clean plant still slopes with delay): the measure itself depends on delay apart from '
                  'any step-0 code (for example through label balance, class counts or path coverage per world); D is still '
                  'computed against the matched clean bias, but the result is conditional on a delay-dependent instrument '
                  'and the clean planted slope is reported as the instrument\'s delay dependence',
                  'coverage not met: the end-state difference is not computable as registered'],
        exploratory='the step-0 latent code strength (the measure on X0 against itself, no plant, no projection) against '
                    'log2(1 + delay), world-clustered OLS: tests the candidate that long-delay worlds start with less of the '
                    'latent; not a registered test',
        code=dict(sha256=code, tests=a.tests),
        command='timing_clean.py run --manifest manifest_v2/manifest.csv --figure fig4 [--experiment ...] and fig6 --out '
                '~/symm/results/project7/audit_20261121/timing_floor/clean; timing_clean.py analyze --rows .../clean '
                '--strength-rows .../strength --out .../clean/clean_analysis.json')
    doc = dict(experiment='T_timing_clean', registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
