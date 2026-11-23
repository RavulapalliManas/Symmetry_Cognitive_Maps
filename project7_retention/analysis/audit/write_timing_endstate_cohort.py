#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate_cohort.json (parent decision "Clean calibration", 22 November 2026,
under the owner's delegation), before any cohort-A network is measured by timing_cohort.py and before the exploratory
original-seed analysis of the same rule. Hash: sha256 of json.dumps(registration, sort_keys=True,
separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_timing_endstate_cohort.py --repo DIR --manifest FILE --tests TEXT --out FILE
"""
import argparse, csv, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    from project7_retention.analysis.audit import timing_cohort as tco
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    code = {p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/timing_cohort.py',
                                         'project7_retention/analysis/audit/timing.py',
                                         'project7_retention/analysis/audit/timing_clean.py',
                                         'project7_retention/analysis/audit/timing_endstate.py',
                                         'project7_retention/analysis/audit/timing_strength.py',
                                         'project7_retention/analysis/audit/timing_floor.py',
                                         'project7_retention/analysis/audit/repchange.py',
                                         'tests/project7_retention/test_audit_timing_cohort.py')}
    man = list(csv.DictReader(open(a.manifest)))
    present = {}
    for r in man:
        if r['complete'] == 'True':
            present.setdefault(r['experiment'], {}).setdefault(r['world'], []).append(int(r['seed']))
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        decided_by='parent agent under the owner\'s delegation (ledger "Clean calibration", 22 Nov 2026)',
        statement='written after T_timing_clean on the original seeds (validation FAIL at 10^-3.5 to 10^-2.5, PASS at '
                  '10^-2 and above; coverage 0.857 against a 0.9 bar; end-state difference not computable as registered). '
                  'The original seeds chose this analysis, so their version of it is exploratory and is computed only '
                  'after this file is frozen. No cohort-A network has been measured with the strength, clean-plant, '
                  'endpoint or trajectory code; no cohort-A figure 4 or figure 6 scoring folder exists at writing.',
        question='Does a longer delay go with a weaker end-state latent code beyond the delay dependence of the strength '
                 'measure, in fresh networks, where the measure is validated?',
        consequence='Separates a learning effect of delay on the final code from an instrument effect. The T_timing_strength '
                    'primary slope (-0.257) and the T_timing_endstate D (-0.115) both rest on instruments that failed '
                    'validation; this test decides whether an end-state delay effect is claimed at all.',
        networks=dict(
            seeds=list(tco.COHORT_SEEDS),
            worlds=tco.WORLDS, figure=tco.FIGURE, roots=tco.ROOTS,
            planned=sum(len(v) for v in tco.WORLDS.values()) * len(tco.COHORT_SEEDS),
            planned_worlds=sum(len(v) for v in tco.WORLDS.values()),
            rule='the timed worlds (timing.predictors delay defined) of cohort A: Y3 (13 of 19 worlds), Y3b2 (4), S2 (9), '
                 'A1 (2), A2 (8 of 12; the radial worlds have no delay). Complete per manifest rule (ckpt_final present, its '
                 'step equals n_steps, last training-log step equals n_steps). A (world, seed) found in two run folders is '
                 'excluded and reported.',
            present_at_writing=dict(manifest=str(a.manifest), complete=sum(r['complete'] == 'True' for r in man),
                                    worlds=sum(len(v) for v in present.values()),
                                    per_experiment={e: {w: sorted(s) for w, s in v.items()} for e, v in present.items()}),
            missing_at_writing='Y3 odour worlds (4; expected about 11:00-11:30 UTC 22 Nov), S2 odour worlds (3), A2 '
                               'compartments and odour worlds (8): queued on the trainer instances'),
        when='the analyze stage runs once: when every planned network is complete and measured, or at '
             '2026-11-23T12:00:00Z on every complete network then (missing networks listed). No interim end-state or Cox '
             'result is computed; per-network measurement rows are written as networks land.',
        measures=dict(
            real='timing_strength.strength on the final checkpoint against step 0 (S = E_T / k / tr Cov, L = 1.96 SE / k / '
                 'tr Cov, S* = max(S, L)), held-out paths timing.PATHS, the registered latent repchange.EXP_LATENTS',
            reference='the clean plant of T_timing_clean (step-0 latent code projected out: top principal directions of the '
                      'step-0 residual class means holding 90% of their energy, at most 50; projected and renormalised '
                      'unit plant vectors) on each cohort network, at ' + ', '.join(map(repr, tco.REF_STRENGTHS)) +
                      ' (10^-2 to 10^0: the strengths where T_timing_clean validation passed)',
            variance='tr Cov in float64 by chunked two passes (equal to the T_timing_clean value up to summation order; '
                     'test test_clean_strengths_equal_timing_clean)',
            timing='timing.endpoint (classes, G0) and timing.trajectory (acc_{T->t}) unchanged; split by timing.split_time'),
        primary=dict(
            restriction='in range: above the detection limit (S >= L, S > 0) and min(m) <= log10 S* <= max(m), m_k = the '
                        'median over cohort networks of the clean planted log10 S* at the reference strengths',
            statistic='D = OLS slope of (y - dev) on log2(1 + delay) over the in-range networks; y = log10 S*; dev = '
                      '(w_k - m_k) at u, w_k the median over the world\'s networks, u the log10 strength where the pooled '
                      'curve equals y (linear interpolation)',
            interval='95% percentile interval, world-cluster bootstrap, 5,000 resamples, seed 0; m_k, w_k and the in-range '
                     'set recomputed in each resample; a resample with fewer than 10 in-range networks or fewer than 3 '
                     'distinct delays is skipped',
            claim_rule='an end-state delay effect is claimed only if the 95% interval of D excludes 0',
            minimum='not computable if fewer than 10 worlds hold an in-range network',
            attenuation='restricting on the outcome (the in-range rule) attenuates the slope toward 0, so a null here is '
                        'weaker evidence of no effect than a null without the restriction',
            validation='at each reference strength, world-clustered OLS of the cohort clean planted log10 S* on '
                       'log2(1 + delay): PASS if every 95% interval lies inside [-0.1, 0.1]; on FAIL, D is still reported '
                       'but conditional on a delay-dependent instrument',
            outcomes=['interval of D below 0: delay lowers the end-state code strength beyond the measurement bias',
                      'interval of D above 0: longer delay goes with stronger end-state codes beyond the bias',
                      'interval containing 0: no end-state delay effect beyond the bias is shown (attenuated by the '
                      'restriction)'],
            reported_beside='n in range, below range and above range; b_real and b_bias with intervals; delays in range; '
                            'the null coverage of the bootstrap measured on synthetic data (36 of 40 at 30 worlds)'),
        secondary=dict(
            test='the registered pooled Cox of T_timing_fig456 (bound, G0, value, delay; acquired = event, never = '
                 'censored; clock log10(updates + 1); robust SE clustered by world; worlds with every predictor defined; '
                 'A1 drops out) with log10 S* of the final code added, standardised; on the same cohort networks',
            claim_rule='delay slows the split beyond the final code strength only if the 95% interval of the delay '
                       'coefficient lies below 0',
            minimum='not computable with fewer than 10 events or 5 worlds'),
        exploratory_original_seeds='the same rule (reference strengths, restriction, statistic, bootstrap) on the 200 '
                                   'original-seed networks of T_timing_strength with their T_timing_clean planted rows; '
                                   'computed after this file is frozen; labelled exploratory',
        code=dict(sha256=code, tests=a.tests),
        commands=dict(
            manifest='timing_cohort.py manifest --root ~/symm/results/project7 --out <R>/timing_cohort/manifest_<UTC>.csv '
                     '(re-run as networks land; the latest manifest is used)',
            run='timing_cohort.py run --manifest <latest> --kind strength|endpoint|trajectory --experiment E --out '
                '<R>/timing_cohort/rows',
            analyze='timing_cohort.py analyze --rows <R>/timing_cohort/rows --out <R>/timing_cohort/cohort_analysis.json',
            explore='timing_cohort.py explore --strength-rows <R>/timing_floor/strength --clean-rows <R>/timing_floor/clean '
                    '--out <R>/timing_cohort/original_exploratory.json',
            R='~/symm/results/project7/audit_20261121'))
    doc = dict(experiment='T_timing_endstate_cohort', registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
