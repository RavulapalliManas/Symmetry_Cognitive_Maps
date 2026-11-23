#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate_cohort_amendment6.json (parent, 22 Nov 2026): current-input
visibility of the latent against final in-range status on the cohort, before any cohort analysis and after the
exploratory original-seed run. Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')).
CLI: write_timing_endstate_cohort_amendment6.py --repo DIR --exploratory FILE --tests TEXT --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--exploratory', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    d = json.load(open(pred / 'T_timing_endstate_cohort_amendment5.json'))
    ex = json.load(open(a.exploratory))['result']
    wt = ex['world_table']
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends=dict(file='project7_retention/predictions/T_timing_endstate_cohort_amendment5.json',
                    content_sha256=d['content_sha256'], file_sha256=sha(pred / 'T_timing_endstate_cohort_amendment5.json'),
                    chain='T_timing_endstate_cohort and amendments 1-5 unchanged'),
        decided_by='parent agent under the owner\'s delegation (22 Nov 2026: "if it separates the pair, register it as '
                   'amendment 6 before the cohort analysis")',
        written_before='any cohort analysis; after the exploratory original-seed run (review/input_link_original_'
                       'exploratory.json); the reduced-path readouts of A2 and Y3 wall had been reported before the rules '
                       'were fixed, so the pair comparison on the original seeds was not blind',
        question='Does current-input visibility of the latent predict whether networks end in the calibrated range?',
        predictor=dict(definition='per world, the input-only readout of the registered latent from the current observation '
                                  'columns (k = 1, no recurrence, no actions): timing_strength.strength on the encoded '
                                  'observations, the world\'s training policy, the registered held-out path counts '
                                  '(timing.PATHS), torch seed 0 (input_control.py --ks 1 --full-paths --variants obs)',
                       detected='S >= L and S > 0', value='log10 S* (S* = max(S, L))',
                       cohort='the readout depends on the world and the held-out paths only, not on the network; the '
                              'cohort worlds are the original worlds, so the per-world values are those already computed '
                              '(review/inputk1_*.jsonl); nothing is recomputed for the cohort'),
        primary=dict(outcome='per world, the fraction of cohort networks in the calibrated range (amendment-1 indicator, '
                             'floor from all cohort rows)',
                     test='world-level Spearman rho of the input log10 S* against the in-range fraction; one-sided '
                          'permutation p (20,000, seed 0); confirmed if rho > 0 and p < 0.05'),
        counts_against=['criterion 1: rho <= 0 or p >= 0.05',
                        'criterion 2: the input readout does not separate the cohort A2 worlds from the Y3/Y3b2 wall worlds '
                        '(their input log10 S* ranges overlap); not assessable if the A2 cohort worlds are missing',
                        'reported counterexamples: input undetected but >= 80% of networks in range; input detected but no '
                        'network in range'],
        boundary_check='descriptive: on the original seeds y3_floor_n2_r2 (input %.2f, in-range %.2f) lies beside '
                       'y3_wall_n1_r1 (%.2f, %.2f) and y3_odour_n1_r1 (%.2f, %.2f): equal visibility, opposite outcomes; '
                       'the cohort values of these three worlds are reported' % (
                           wt['y3_floor_n2_r2']['input_log10_S_star'], wt['y3_floor_n2_r2']['in_range_fraction'],
                           wt['y3_wall_n1_r1']['input_log10_S_star'], wt['y3_wall_n1_r1']['in_range_fraction'],
                           wt['y3_odour_n1_r1']['input_log10_S_star'], wt['y3_odour_n1_r1']['in_range_fraction']),
        interpretation_limits=['the in-range outcome uses the same variance-fraction measure as the predictor; a network '
                               'that passes its current input forward is in range without holding anything, so a '
                               'confirmed relation can mean "the measure sees input-driven codes" as well as "networks '
                               'keep what the input shows"',
                               'the weights agent\'s causal F says the Y3 wall networks hold and use a code (F 0.68-0.83) '
                               'while they sit below the S* floor; S* in-range status is therefore not a retention '
                               'measure for held codes',
                               'S2 input readouts are undetected with high limits (80 paths), so their log10 S* is the '
                               'limit'],
        exploratory_original=dict(spearman=ex['spearman'], detected_vs_not=ex['detected_vs_not'],
                                  pair_gap_log10=ex['pair_A2_vs_wall'].get('gap_log10'),
                                  counterexamples=ex['counterexamples']),
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/input_link.py',
                                                       'project7_retention/analysis/audit/input_control.py',
                                                       'project7_retention/analysis/audit/timing_cohort.py',
                                                       'tests/project7_retention/test_audit_input_link.py')},
                  inputs={f'review/inputk1_{g}.jsonl': sha(Path.home() / f'symm/results/project7/audit_20261121/review/inputk1_{g}.jsonl')
                          for g in ('A1_A2_A3', 'S2', 'Y3_Y3b2')},
                  command='input_link.py cohort --input <R>/review/inputk1_*.jsonl --rows <R>/timing_cohort/rows --out '
                          '<R>/timing_cohort/input_link_cohort.json, once, with the analyze stage', tests=a.tests))
    doc = dict(experiment='T_timing_endstate_cohort_amendment6', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
