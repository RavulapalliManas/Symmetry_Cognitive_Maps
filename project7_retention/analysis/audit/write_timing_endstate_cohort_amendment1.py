#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate_cohort_amendment1.json (parent decision, 22 November 2026, under
the owner's delegation), before any cohort analysis and before the original-seed exploratory co-primary.
Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_endstate_cohort_amendment1.py --repo DIR --tests TEXT --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from project7_retention.analysis.audit import timing_cohort as tco
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    base = a.repo / 'project7_retention/predictions/T_timing_endstate_cohort.json'
    bd = json.load(open(base))
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends=dict(file='project7_retention/predictions/T_timing_endstate_cohort.json',
                    content_sha256=bd['content_sha256'], file_sha256=sha(base), written_utc=bd['registration']['written_utc']),
        decided_by='parent agent under the owner\'s delegation (22 Nov 2026, after the original-seed exploratory D)',
        written_before='any cohort analysis (no end-state, Cox or below-range number computed on cohort networks; '
                       'measurement rows are being written) and before the original-seed exploratory co-primary',
        reason='On the original seeds (exploratory), the in-range restriction is delay dependent: all 75 above-limit '
               'networks at delay <= 5 are in range; at delay > 5, 22 of 65 are, and all 43 excluded networks have delay '
               '> 5 (in-range D +0.094 [-0.016, 0.206]). D alone measures strength conditional on reaching the calibrated '
               'range and cannot see an effect that keeps networks below it.',
        coprimary=dict(
            quantity='per measurable network (real S finite), below = below the detection limit (S < L or S <= 0) or '
                     'log10 S* below the lowest pooled reference median min(m) (m_k: median over all cohort networks of the '
                     'clean planted log10 S* at 10^-2 to 10^0)',
            test='logistic regression (GLM binomial) of below on log2(1 + delay), covariance clustered by world; 95% Wald '
                 'interval of the slope',
            claim_rule='a delay effect on reaching the calibrated range is claimed only if the 95% interval of the slope '
                       'excludes 0',
            instrument_bias='at strengths below 10^-2 the clean-plant validation slopes were positive (+0.076, +0.055, '
                            '+0.037 at 10^-3.5, 10^-3, 10^-2.5; T_timing_clean): the measure reads long-delay networks as '
                            'stronger at low strength, which works against finding more below-range networks at long delay',
            not_computable='fewer than 3 worlds, one outcome value, one delay, or a failed fit (for example perfect '
                           'separation), reported as such'),
        secondary=dict(
            test='the co-primary within Y3 and Y3b2 only (delay varies within this task family; floor min(m) kept from '
                 'all cohort networks)',
            purpose='bears on the family confound: across all worlds, delay is partly carried by task family (S2 and A2 '
                    'against Y3)',
            claim_rule='as the co-primary; secondary'),
        readings=dict(
            graded_weakening='in-range D interval below 0 (the end-state code is weaker with longer delay among networks '
                             'that build it), with or without a rise in the below-range fraction: the L5 linear endpoint',
            all_or_none='below-range fraction rises with delay (interval above 0) and the in-range D interval contains 0: '
                        'delay decides whether a network builds the code, not how strong the code is once built; '
                        'consistent with latch formation (consistent with, not a test of, a latch mechanism)',
            neither='both intervals contain 0: no delay effect on the end-state code is shown in the cohort',
            other='any other combination is reported as observed, with both intervals'),
        unchanged='every other part of the base file: networks, measures, reference, D statistic and claim rule, '
                  'validation, Cox secondary, timing of the single analysis (completion or 2026-11-23T12:00Z)',
        exploratory_original_seeds='the co-primary and the family secondary on the 200 original-seed networks, computed '
                                   'after this file is frozen; labelled exploratory',
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/timing_cohort.py',
                                                       'tests/project7_retention/test_audit_timing_cohort.py')},
                  functions='timing_cohort.below_range_logistic (co-primary: experiments=None; secondary: '
                            f'experiments={list(tco.FAMILY)}); called by timing_cohort.py analyze and explore',
                  measurement_code='strength_network, clean_strengths, tot_var and the endpoint and trajectory calls are '
                                   'unchanged from the base file\'s hash; only analysis functions were added',
                  tests=a.tests))
    doc = dict(experiment='T_timing_endstate_cohort_amendment1', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
