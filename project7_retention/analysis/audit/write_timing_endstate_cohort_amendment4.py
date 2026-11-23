#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate_cohort_amendment4.json (parent decision, 22 Nov 2026): the
inheritance-from-initialisation test on the cohort, before any cohort analysis. Hash: sha256 of json.dumps(amendment,
sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_endstate_cohort_amendment4.py --repo DIR --manifest FILE --tests TEXT --out FILE
"""
import argparse, csv, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    d = json.load(open(pred / 'T_timing_endstate_cohort_amendment3.json'))
    man = list(csv.DictReader(open(a.manifest)))
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends=dict(file='project7_retention/predictions/T_timing_endstate_cohort_amendment3.json',
                    content_sha256=d['content_sha256'], file_sha256=sha(pred / 'T_timing_endstate_cohort_amendment3.json'),
                    chain='T_timing_endstate_cohort and amendments 1-3 unchanged'),
        decided_by='parent agent under the owner\'s delegation (22 Nov 2026, after the A3 counterexample to "must hold")',
        written_before='any cohort analysis; after the original-seed exploratory inheritance result (family determines the '
                       'final status in 198 of 200 networks: A1, A2, A3 and floor 0 of 95 below; odour 38 of 40, touch, '
                       'vision and wall all below; M3 s0 Firth -0.84 [-4.94, 2.59])',
        step0_checkpoints=dict(check='manifest has_ckpt0', manifest=str(a.manifest),
                               with_ckpt0=sum(r['has_ckpt0'] == 'True' for r in man), networks=len(man),
                               measure='timing_cohort.strength_network writes step0 (the measure on the step-0 states '
                                       'against themselves) for every cohort network'),
        test='timing_inherit.inheritance on the cohort strength rows: final below-range status (amendment-1 indicator) on '
             'raw log10 S*_0; models M1 (s0), M2 (s0 + log2(1 + delay)), M3 (s0 + cue family), M0 (family); Firth '
             'estimates with 95% profile penalised-likelihood intervals, world-clustered Wald where the unpenalised fit '
             'exists; the 2 x 2 of step-0 above or below its limit against final in range or below range',
        family='oracle sense for Y3, Y3b2 and S2 worlds (floor, odour, wall, vision, touch); A1 and A2 each a family '
               '(the cohort has no A3)',
        rule=dict(inheritance_predicts='a negative s0 coefficient in M3 (95% Firth interval below 0)',
                  against_inheritance='the M3 Firth 95% interval includes 0 (s0 adds nothing once family is in the model)',
                  informativeness_guard='added by the writer, stricter reporting only: if fewer than 10 networks hold the '
                                        'minority final status of their own family, M3 has no within-family variation to '
                                        'work with and its result is reported as "not informative" in place of "against '
                                        'inheritance" (on the original seeds 2 networks did)',
                  status='secondary; exploratory in motivation (candidate proposed after the original-seed results)'),
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/timing_inherit.py',
                                                       'project7_retention/analysis/audit/timing_cohort.py',
                                                       'tests/project7_retention/test_audit_timing_inherit.py')},
                  command='timing_inherit.py cohort --rows <R>/timing_cohort/rows --out <R>/timing_cohort/inherit_cohort.json, '
                          'run once with the analyze stage', tests=a.tests))
    doc = dict(experiment='T_timing_endstate_cohort_amendment4', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
