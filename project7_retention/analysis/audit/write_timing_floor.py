#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_floor.json (parent task, 22 November 2026; owner decisions delegated),
before any planted run on real hidden states. Hash: sha256 of json.dumps(registration block, sort_keys=True,
separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_floor.py --manifest M --repo DIR --tests-log TEXT --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from project7_retention.analysis.audit import timing as tm
    from project7_retention.analysis.audit import timing_floor as tf
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    P = tm.predictors()
    nets = {}
    for fig in ('fig4', 'fig6'):
        for r in tm.rows_for(a.manifest, fig):
            if P.get(r['world'], {}).get('delay') is not None:
                nets.setdefault(r['world'], []).append(int(r['seed']))
    code = {p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/timing_floor.py',
                                         'project7_retention/analysis/audit/timing.py',
                                         'project7_retention/analysis/audit/repchange.py',
                                         'tests/project7_retention/test_audit_timing_floor.py')}
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        decided_by='parent agent under the owner\'s delegation (ledger "Owner decisions delegated to the parent", '
                   '22 Nov 08:20 UTC)',
        statement='written before any planted run on real hidden states; written after the registered timing results '
                  '(T_timing_fig456 and amendment 1) and the exploratory delay sensitivity were known',
        question='Does detection by the timing instrument (detect_T, the class rule, split time) depend on delay when '
                 'the code strength per state is held fixed?',
        why='the pooled Cox delay effect (-1.12 [-1.62, -0.61]) is the main timing result; the L4 rho4 instrument has a '
            'lag-dependent floor; the timing decoder had no such check',
        worlds_and_networks=dict(rule='every figure 4 and figure 6 world with a registered delay (timing.predictors), '
                                      'registered seeds, step-0 checkpoint', n_worlds=len(nets),
                                 n_networks=sum(len(v) for v in nets.values()), worlds=nets),
        planted_code=dict(
            base='REAL step-0 hidden states of each network on its registered held-out paths (timing.PATHS)',
            plant='x\' = x + a f u_l: l the state\'s label of the registered latent (repchange.EXP_LATENTS[exp][0]), '
                  'u_l a fixed random unit vector per label value (default_rng(20261122)), a = sqrt(s tr Cov(X0))',
            strengths=list(tf.STRENGTHS), strength_unit='per-sample plant energy as a fraction of the total step-0 '
                                                         'hidden variance',
            ramp=f'f(t) = sigmoid((log10(t + 1) - {tf.MID}) / {tf.WIDTH}), divided by its value at the last step; t over '
                 'the network\'s real checkpoint steps',
            time_course='strength per state fixed; the latent\'s own label sequence on each path decides which u a state '
                        'carries'),
        instrument='unchanged: repchange.distinction_measures with X0 as step 0 and the fully planted states as the end; '
                   'timing.classify; acc_{T->t} by timing.fit_final_decoder and timing.read_decoder; timing.split_time',
        outcomes='per network and strength: class (acquired, present_at_start, never), detect_T, split time (acquired '
                 'only); per world and strength: acquired rate, never rate, detect_T rate, median split time',
        pass_bars=dict(
            trend=f'at every strength, Kendall tau-b of the world acquired rate against log2(1 + delay), 95% percentile '
                  f'bootstrap interval over worlds (5,000 resamples), lies inside (-{tf.TAU_BOUND}, {tf.TAU_BOUND}); if '
                  'the acquired rate is identical in every world at a strength, that strength shows no trend',
            trend_note='the parent\'s bar ("upper 95% bound below 0.3") cannot detect a floor that lowers detection at '
                       'long delays (a negative tau); the two-sided bar contains it and closes that gap; the parent\'s '
                       'one-sided bar is reported beside it',
            never_rate=f'at the inner strengths {list(tf.INNER)} (the "middle" of four), the never rate differs by at '
                       f'most {tf.NEVER_RANGE} across the three delay terciles of worlds (worlds ranked by log2(1 + delay))',
            verdict='PASS only if every bar holds; otherwise FAIL, with the strengths and numbers that fail'),
        secondary=['tau of the detect_T rate against delay at each strength',
                   'tau of the world median split time against delay at each strength (descriptive)',
                   'present_at_start rates by tercile (step-0 networks that already carry the latent are present at start '
                   'whatever the plant)'],
        instrument_property='known-answer test: split time depends on the final code strength (accuracy saturates, so '
                            'a stronger code crosses the half level earlier: 0.05 against 0.002 on synthetic states); a '
                            'first test that expected the ramp midpoint failed and was corrected before this file',
        consequence='FAIL: a delay claim from the timing instrument is not used until the floor is modelled; PASS: the '
                    'instrument shows no delay-dependent detection at these strengths',
        code=dict(sha256=code, tests=a.tests),
        command='timing_floor.py run --manifest manifest_v2/manifest.csv --figure fig4 (and fig6) --out '
                '~/symm/results/project7/audit_20261121/timing_floor; then timing_floor.py table')
    doc = dict(experiment='T_timing_floor', registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out),
                          n_worlds=block['worlds_and_networks']['n_worlds'], n_networks=block['worlds_and_networks']['n_networks'])))


if __name__ == '__main__':
    main()
