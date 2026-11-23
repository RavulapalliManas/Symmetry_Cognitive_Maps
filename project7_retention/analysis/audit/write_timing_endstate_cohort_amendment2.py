#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate_cohort_amendment2.json (parent decision, 22 November 2026, under
the owner's delegation), before any cohort analysis and before the original-seed exploratory runs of its tests.
Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_endstate_cohort_amendment2.py --repo DIR --tests TEXT --out FILE
"""
import argparse, hashlib, json, math, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from project7_retention.analysis.audit import timing as tm
    from project7_retention.analysis.audit import timing_cohort as tco
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    amends = {}
    for n in ('T_timing_endstate_cohort.json', 'T_timing_endstate_cohort_amendment1.json'):
        d = json.load(open(pred / n))
        amends[n] = dict(content_sha256=d['content_sha256'], file_sha256=sha(pred / n))
    P = tm.predictors()
    long_d = sorted(P[w]['delay'] for e, ws in tco.WORLDS.items() for w in ws if P[w]['delay'] > tco.LONG_HOLD)
    short_d = sorted({P[w]['delay'] for e, ws in tco.WORLDS.items() for w in ws if P[w]['delay'] <= tco.LONG_HOLD})
    span = math.log2(1 + long_d[-1]) - math.log2(1 + long_d[0])
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends={f'project7_retention/predictions/{k}': v for k, v in amends.items()},
        decided_by='parent agent under the owner\'s delegation (22 Nov 2026, after the original-seed exploratory co-primary)',
        written_before='any cohort analysis and before the original-seed exploratory runs of tests 1 and 2; the original-seed '
                       'co-primary (amendment 1) had been computed: by delay band 0 of 25 (0), 0 of 50 (0-5), 45 of 55 '
                       '(5-16), 58 of 70 (> 16) below the calibrated range',
        question='Does the below-range fraction separate worlds that must hold the cue from worlds that need not (a step), '
                 'or does it grow with how long the cue must be held (graded)?',
        long_hold_indicator=dict(
            definition=f'delay > {tco.LONG_HOLD} (timing.predictors delay)',
            why_not_an_oracle_flag='no oracle field marks "cue absent from the current input" for every experiment: Y3 has '
                                   'informative_fraction per sense (floor 1.0, odour 0.19), but Y3b2, S2 and A2 oracles do '
                                   'not; the indicator is therefore operational',
            selection_note='the cut was read from the original seeds; in the cohort every cut between '
                           f'{short_d[-1]} and {long_d[0]} gives the same split (cohort delays at or below the cut: '
                           f'{short_d}; above: from {long_d[0]:.2f} to {long_d[-1]:.2f}). The A2 delay-5 worlds '
                           '(compartments, odour_shared) hold the cue for about 5 steps and fall on the short side.'),
        test1_long_hold_equivalence=dict(
            set=f'cohort networks of worlds with delay > {tco.LONG_HOLD} ({len(long_d)} worlds planned: S2 9, Y3 9, Y3b2 3)',
            quantity='the amendment-1 below-range indicator (floor from all cohort networks)',
            model='logistic regression of the indicator on log2(1 + delay)',
            bound=dict(value=tco.EQ_BOUND, unit='logit slope per doubling of (1 + delay)',
                       justification=[f'the cohort long-hold delays span {span:.2f} doublings of (1 + delay) '
                                      f'({long_d[0]:.2f} to {long_d[-1]:.2f}); a slope of 0.5 changes the odds by at most '
                                      f'{math.exp(tco.EQ_BOUND * span):.2f}x over that span (centred on an 82% base rate, about 72% '
                                      'to 89%)',
                                      'one third of the pooled original-seed slope (1.51 per doubling, exploratory, which '
                                      'mixes the step and any grading)',
                                      'set before any test-1 number was computed on any seeds'],
                       limitation='a wide bound: equivalence rules out only a steep graded cost, not a shallow one'),
            intervals='world-clustered Wald (GLM binomial) 90% and 95%, and Firth profile penalised-likelihood 90% and 95% '
                      '(not clustered)',
            rule=dict(equivalent='both 90% intervals inside (-0.5, 0.5) (two one-sided tests at 0.05)',
                      graded='both 95% intervals above 0 and not equivalent',
                      equivalent_with_small_effect='both 95% intervals above 0 and both 90% intervals inside the bound',
                      negative='both 95% intervals below 0',
                      inconclusive='otherwise'),
            predictions=dict(graded_holding_cost='a positive slope outside the bound',
                             must_hold='equivalence')),
        test2_model_comparison=dict(
            set='all measurable cohort networks of the co-primary',
            models=['below ~ 1 + I(delay > 5)', 'below ~ 1 + log2(1 + delay)'],
            fit='unpenalised maximum likelihood; when a group of the indicator is constant (for example no below-range '
                'network at delay <= 5) its contribution is the supremum 0 and the indicator coefficient is unbounded',
            rule='delta AIC = AIC(continuous) - AIC(indicator), 2 parameters each: > 2 favours the long-hold indicator; '
                 '< -2 favours continuous delay; otherwise no preference',
            reported='the likelihood-ratio tests of adding each predictor to the other (1 df; not clustered by world, '
                     'anticonservative; descriptive)',
            readings=dict(must_hold='indicator favoured and test 1 equivalent',
                          graded='continuous favoured or test 1 graded',
                          other='reported as observed')),
        separation=dict(
            interval='the Firth estimate and 95% profile penalised-likelihood interval (Heinze and Schemper 2002) are the '
                     'reported intervals for the amendment-1 co-primary and the family secondary',
            claim_rule='a co-primary or family claim requires both the world-clustered Wald interval (amendment 1) and the '
                       'Firth profile interval to exclude 0 on the same side (the stricter of the two; neither is relaxed)',
            limitation='the Firth profile interval is not clustered by world'),
        unchanged='everything else in the base file and amendment 1, including the single analysis at completion or '
                  '2026-11-23T12:00Z',
        exploratory_original_seeds='tests 1 and 2 (and the Firth intervals) on the 200 original-seed networks, computed '
                                   'after this file is frozen; labelled exploratory',
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/timing_cohort.py',
                                                       'tests/project7_retention/test_audit_timing_cohort.py')},
                  functions='timing_cohort.long_hold_equivalence, hold_model_comparison, firth_interval, firth_fit, '
                            'firth_profile_ci; called by analyze and explore (key amendment2)',
                  unchanged_check='removing the amendment-2 block reproduces the amendment-1 hash of timing_cohort.py',
                  tests=a.tests))
    doc = dict(experiment='T_timing_endstate_cohort_amendment2', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out),
                          span=span, long=long_d, short=short_d)))


if __name__ == '__main__':
    main()
