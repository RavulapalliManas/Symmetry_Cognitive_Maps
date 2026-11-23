#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate_cohort_amendment5.json (parent, ledger "Test 3 scored", 22 Nov 2026):
the value-frequency test on the cohort, before any cohort analysis and after the exploratory original-seed run.
Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_endstate_cohort_amendment5.py --repo DIR --tests TEXT --exploratory FILE --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--exploratory', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    d = json.load(open(pred / 'T_timing_endstate_cohort_amendment4.json'))
    ex = json.load(open(a.exploratory))['result']
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends=dict(file='project7_retention/predictions/T_timing_endstate_cohort_amendment4.json',
                    content_sha256=d['content_sha256'], file_sha256=sha(pred / 'T_timing_endstate_cohort_amendment4.json'),
                    chain='T_timing_endstate_cohort and amendments 1-4 unchanged'),
        decided_by='parent agent under the owner\'s delegation (ledger "Test 3 scored", 22 Nov 2026)',
        written_before='any cohort analysis; after the exploratory original-seed run (review/value_link_original_exploratory'
                       '.json and _v2.json), which informed the outcome choice below',
        question='Does a predictive map keep a distinction in proportion to how often the distinction changes its '
                 'predicted observations?',
        predictor=dict(frac5='fraction of held-out steps (t < T - 5) at which the oracle value V_5(t) > 1e-12 '
                             '(value_frac.py; pomdp/oracle.py value[5]; random-walk oracle policy; registered latent)',
                       relation_to_value='the registered timing "value" predictor is mean V_1; mean V_5 = frac5 x mag5 '
                                         '(conditional magnitude); frac5 is the frequency part, not the same quantity '
                                         '(Spearman of frac5 with V1 over the 40 original worlds: %.2f)' % ex['spearman_frac5_vs_V1'],
                       per_world_files='~/symm/results/project7/audit_20261121/review/vfrac_*.jsonl (40 worlds, computed '
                                       'once; the cohort worlds are a subset)',
                       check='mean V_1 reproduces the stored oracle V1 within 0.83-1.03 in Y3, Y3b2, A2 and A3; in S2 it is '
                             '0.001 of the stored value (an unexplained normalisation or channel-set difference); frac5 '
                             'does not depend on the channel normalisation, but the S2 channel set was not checked'),
        primary=dict(outcome='per world, the fraction of networks in the calibrated range (amendment-1 indicator, floor '
                             'from all cohort rows)',
                     test='world-level Spearman rho of log10 frac5 against the in-range fraction; one-sided permutation '
                          'p over worlds (20,000, seed 0); predicted rho > 0; confirmed if p < 0.05',
                     changed_from_the_request='the requested world median log10 S* is kept as a secondary: S* = max(S, L) '
                                              'assigns below-limit networks their detection limit, high in S2 (the '
                                              'lowest-frequency worlds), which on the original seeds alone turned the '
                                              'family-adjusted slope negative (all S*: %.2f [%.2f, %.2f]; above-limit only: '
                                              '%.2f [%.2f, %.2f])' % (ex['secondary_family']['coef'], *ex['secondary_family']['ci95'],
                                                                     ex['above_limit']['family_sense']['coef'],
                                                                     *ex['above_limit']['family_sense']['ci95'])),
        secondary=dict(S_median='world-level Spearman of log10 frac5 against the world median log10 S*, as requested',
                       network_ols='log10 S* ~ log10 frac5, world-clustered SE, all networks and above-limit networks only',
                       family=dict(codings=['sense (floor, odour, wall, vision, touch; A1, A2 each)',
                                            'experiment x sense (S2 separate from Y3 and Y3b2)'],
                                   model='log10 S* ~ log10 frac5 + family, world-clustered SE, all networks and above-limit '
                                         'only, each coding',
                                   against='the 95% interval of the frac5 coefficient includes 0 once family is in',
                                   not_informative='family explains more than 90%% of the world-level variance of log10 '
                                                   'frac5 (on the original seeds: sense %.2f, experiment x sense %.3f)'
                                                   % (ex['secondary_family']['family_r2_of_x'],
                                                      ex['secondary_family_experiment_sense']['family_r2_of_x'])),
                       matched_check='descriptive: cross-family world pairs with frac5 within 0.05 and their in-range '
                                     'fractions; on the original seeds every A2 world (frac5 0.52-0.54, 40 of 40 in range) '
                                     'matches every Y3 wall world (0.51-0.56, 0 of 25), a direct counterexample to '
                                     'frequency alone'),
        cohort_note='the cohort has no A3 worlds; the A2 cohort worlds and S2 odour may be missing at the analysis time; '
                    'the world set is whatever T_timing_endstate_cohort analyses',
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/value_link.py',
                                                       'project7_retention/analysis/audit/value_frac.py',
                                                       'project7_retention/analysis/audit/timing_cohort.py',
                                                       'project7_retention/analysis/audit/timing_inherit.py',
                                                       'tests/project7_retention/test_audit_value_link.py')},
                  command='value_link.py cohort --vfrac <R>/review/vfrac_*.jsonl --rows <R>/timing_cohort/rows --out '
                          '<R>/timing_cohort/value_link_cohort.json, once, with the analyze stage', tests=a.tests))
    doc = dict(experiment='T_timing_endstate_cohort_amendment5', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
