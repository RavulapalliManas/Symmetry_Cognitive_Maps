#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate_cohort_amendment3.json: a code-correction record for amendment 2
(numerical fix in timing_cohort.firth_fit), written before any cohort analysis and before any amendment-2 number.
Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_endstate_cohort_amendment3.py --repo DIR --tests TEXT --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    d = json.load(open(pred / 'T_timing_endstate_cohort_amendment2.json'))
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends=dict(file='project7_retention/predictions/T_timing_endstate_cohort_amendment2.json',
                    content_sha256=d['content_sha256'], file_sha256=sha(pred / 'T_timing_endstate_cohort_amendment2.json'),
                    code_sha256_replaced=d['amendment']['code']['sha256']),
        kind='code correction; no rule, statistic, bound or claim changes',
        found_by='the first original-seed exploratory run of amendment 2 (22 Nov 2026, about 10:41 UTC) raised '
                 'numpy.linalg.LinAlgError (singular matrix) in firth_profile_ci on the long-hold set (125 networks, 103 '
                 'below); the run wrote no output file and computed no amendment-2 number',
        cause='firth_fit, profile mode (one coefficient fixed): the intercept started at 0; when step halving found no '
              'ascent step the last trial step was still taken, reaching a point with penalised log-likelihood -inf; '
              'later steps were then always accepted and drifted until every weight p(1 - p) underflowed to 0',
        fix=['a failed line search keeps the current point and ends the iterations',
             'a trial point is accepted only if its penalised log-likelihood is finite',
             'profile mode starts the intercept at the event log-odds net of the fixed term',
             'the Newton step uses least squares (numpy.linalg.lstsq) in place of numpy.linalg.solve'],
        estimand='unchanged: the Firth estimate maximises the same penalised likelihood; the profile interval is the same '
                 'set; the exact known-answer test (one binary covariate: the half-count corrected log odds ratio, to 1e-6) '
                 'and the MLE-agreement test pass before and after',
        regression_test='tests/project7_retention/test_audit_timing_cohort.py::test_firth_profile_survives_far_fixed_slopes '
                        '(fails on the amendment-2 code with the same LinAlgError; passes after the fix)',
        written_before='any cohort analysis and any amendment-2 number on any seeds',
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/timing_cohort.py',
                                                       'tests/project7_retention/test_audit_timing_cohort.py')},
                  changed_function='timing_cohort.firth_fit only', tests=a.tests))
    doc = dict(experiment='T_timing_endstate_cohort_amendment3', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
