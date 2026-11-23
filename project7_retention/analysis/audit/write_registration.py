#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_fig456.json (owner decisions on the split-time draft v2, 21 November
2026). Reads the pre-freeze output (classes, power, VIFs; ckpt_0 and final checkpoints only), hashes the code that
will compute the timing quantities, writes the file with written_utc and content_sha256 (sha256 of
json.dumps(document without content_sha256, sort_keys=True), the convention of cohortA_fig1.json) and makes it
read-only. Refuses to overwrite.

CLI: write_registration.py --prefreeze FILE.json --manifest FILE.csv --code-root REPO --out predictions/T_timing_fig456.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import time
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefreeze', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    pf = json.load(open(a.prefreeze))
    code = {p: sha(a.code_root / p) for p in (
        'project7_retention/analysis/audit/timing.py', 'project7_retention/analysis/audit/repchange.py',
        'project7_retention/analysis/audit/run_timing.sh', 'project7_retention/analysis/guarded_run.sh',
        'tests/project7_retention/test_audit_timing.py', 'tests/project7_retention/test_audit_repchange.py')}
    fig_n = {f: dict(worlds=v['worlds'], worlds_with_acquired_median=v['worlds_with_acquired_median'],
                     underpowered=v['underpowered'], power=v['power']) for f, v in pf['per_figure'].items()}
    from project7_retention.analysis.audit import timing as tm
    P = tm.predictors()
    per_pred = {}
    for fig in ('fig4', 'fig6'):
        ws = [w for w in pf['worlds'] if w['figure'] == fig]
        per_pred[fig] = {}
        for k in ('value', 'delay', 'bound', 'G0'):
            use = [w for w in ws if k == 'G0' or (P[w['world']].get(k) is not None
                   and not (k == 'value' and P[w['world']]['value_zero']))]
            n_acq = sum(w['acquired_median'] for w in use)
            per_pred[fig][k] = dict(worlds_in_test=len(use), worlds_with_acquired_median=n_acq,
                                    underpowered=n_acq < 8, power=tm.tau_power(n_acq))
    counts = [{k: w[k] for k in ('figure', 'experiment', 'world', 'n', 'acquired', 'present_at_start', 'never',
                                 'acquired_median', 'G0_mean')} for w in pf['worlds']]
    doc = dict(
        experiment='T_timing_fig456',
        title='Split time of the figure 4-6 distinctions against value, delay, the ideal-observer bound and the '
              'gradient signal at initialisation',
        registered_after='registered on 21 Nov 2026 after the end-state results of figures 4-6 were known '
                         '(EXPERIMENT_LEDGER sections 35-38) and before any timing quantity was computed',
        decided_by='owner, through the parent agent: decisions on registration draft v2, 21 November 2026',
        question='Does the training step at which a figure\'s distinction appears follow value, delay, the '
                 'ideal-observer bound, or the gradient signal at initialisation?',
        networks=dict(
            manifest=str(a.manifest), manifest_sha256=sha(a.manifest),
            filter='complete == True and registered_seed == True (seeds 20-24 for figures 4 and 5, 0-4 for figure 6); '
                   'the cohort-A Y3b2 networks (seeds 25-29) in gpu_mirror_61781421/runs/Y3b2/Y3b/ are excluded',
            n_networks=pf['n_networks']),
        measure=dict(
            primary='acc_{T->t}: the final checkpoint\'s within-group decoder of the distinction latent (nearest '
                    'class mean, units z-scored at T, fitted on even held-out paths) read on the odd held-out paths '
                    'at checkpoint t (timing.read_decoder)',
            secondary=['acc_refit(t): the decoder refitted at checkpoint t (repchange.decode)',
                       'E(t): cross-fitted residual class-mean energy per class at checkpoint t'],
            reported_together='the secondaries are always reported next to the primary',
            latent='repchange.EXP_LATENTS[experiment][0] (Y3, Y3b2: quarter_turn; S2: last_room with the registered '
                   'global grouping; G: position; A1 morph; A2 compartment; A3 trial_type; A4 box)',
            held_out_paths='Y3 and Y3b2 400 x 200 steps, S2 80 x 1,000 steps, all other 200 x 200; the network\'s '
                           'training policy; torch seed 0 for every checkpoint',
            checkpoints='every ckpt_<step>.pt on disk (25 for figures 4-5, 45 for figure 6)'),
        classes=dict(
            rule_order=['never: detect_T fails (the cross-fitted final distinction energy does not exceed 1.96 '
                        'jackknife SE)',
                        'present_at_start: detect_0 and (acc_TT - acc_T0 <= 0.05 or acc_00 - chance >= acc_TT - acc_T0)',
                        'acquired: acc_TT - acc_T0 >= 0.05',
                        'never: otherwise'],
            reading='detect_0 in present_at_start is this file\'s reading of "the code is present at start": '
                    'without it a network with no code at either step (gain below 0.05) would count as present',
            gain_bar=0.05,
            timing_use='acquired = event, never = right-censored; present_at_start excluded from the timing tests '
                       'and reported as a count per world with a binomial GLM against each predictor (descriptive)'),
        split_time=dict(
            definition='first crossing of acc_T0 + 0.5 (acc_TT - acc_T0) by acc_{T->t}, linear in log10(step + 1) '
                       'between checkpoints; later falls below the level are counted and reported',
            clock='updates; for G4 worlds trained beyond 80,000 updates log10(step + 1) / log10(n_steps + 1)',
            world_median='median over acquired and never networks of the world, never at +infinity; a world with '
                         'more than half its networks censored is censored, tied last'),
        predictors=dict(
            value='oracle V1 (Y3, Y3b2, S2: prediction-file entries oracle.V1; A2-A4: twins_20261120/results_v3 '
                  'oracle.value[1].mean); scale log10; value <= 1e-12 is value-zero',
            delay='Y3 and Y3b2: oracle delay_secondary_mean; S2: oracle delay_secondary (the registered median '
                  'secondary lag); A2-A4: oracle.delay.discriminating.median; A1: figure6_stats.json a5_axis delay; '
                  'scale log2(1 + delay)',
            bound='Y3, Y3b2, S2: oracle bound at the scored steps (prediction-file entries); A2-A4: '
                  'oracle.bound.mean over all steps',
            G0='primary: at ckpt_0 on the first 50 held-out paths, sqrt(mean <g_t, u_c>^2) / sqrt(mean |g_t|^2), '
               'g_t = dL/dh_t of the prediction loss (the network\'s k-step rollout over every anchor, trained '
               'columns, eval mode, full BPTT), u_c the unit step-0 residual class mean of the sample\'s class '
               '(the step-0 class-mean-difference direction of the distinction); always defined, reported however '
               'small; scale log10. Initial-state sampling noise about 0.6% (pilot)',
            G0_end='secondary: the same with the final residual class means; uses end-state information',
            undefined=['A1: value and bound not in the oracle files (delay 0 from the A5 axis): A1 enters only the '
                       'delay and G0 tests', 'A2 radial and A4 four_rooms: delay undefined',
                       'A2 *_rodent worlds: the random-walk oracle of the same world (no rodent-policy oracle)',
                       'value-zero worlds (Y3 *_input, selfmotion, symmetric, vision_C1; A2 radial_*): out of the '
                       'value test, in the timing data as censoring controls'],
            vif=pf['vif'],
            vif_rule='VIFs among value, delay, bound and G0 over the worlds of the pooled test; if any exceeds 5, the '
                     'pooled LR test still runs and the individual coefficient intervals are labelled not separable'),
        tests=dict(
            per_figure='figures 4 and 6 separately: Kendall tau-b between the world-median split time and each '
                       'predictor; one-sided permutation p (20,000 permutations) in the direction value -, delay +, '
                       'bound -, G0 -; Holm over the 4 predictors',
            pooled='figures 4 and 6, networks of worlds with every predictor defined and non-zero value: Cox '
                   'proportional hazards on standardised log10 value, log2(1 + delay), bound and log10 G0 '
                   '(network G0), clock log10(updates + 1), acquired = event, never = censored, robust covariance '
                   'clustered by world; likelihood-ratio test (2 df) of adding value and delay to bound and G0',
            figure5='descriptive only: split times per world, no test',
            falsifier='the timing claim for value or delay fails if the LR test gives p >= 0.05, or if the 95% '
                      'intervals of the value and delay coefficients include 0 while the interval of G0 or of the '
                      'bound excludes 0'),
        n=dict(per_figure=fig_n, per_figure_and_predictor=per_pred, class_counts_per_world=counts),
        figure6_collinearity='within figure 6 the VIFs of value (10.8) and bound (9.8) exceed 5 (r = -0.947 over 12 '
                             'worlds): the per-figure taus of value and bound in figure 6 cannot be separated; the '
                             'pooled VIFs are at most 2.54',
        power_note='power of the one-sided Kendall test at the number of worlds with an acquired median, by '
                   'simulation (Greiner relation, no ties); a figure with fewer than 8 such worlds is underpowered for '
                   'its per-figure test and stays in the analysis',
        prefreeze=dict(file=str(a.prefreeze), sha256=sha(a.prefreeze),
                       content='per-network classes, G0 and endpoint accuracies from ckpt_0 and the final checkpoint '
                               'only; no intermediate checkpoint was read'),
        deviations_from_draft_v2=[
            'held-out paths: Y3/Y3b2 400 x 200 (draft 1,000 x 200) and S2 80 x 1,000 (draft 200 x 1,000): pilots '
            'at 500 x 200 and 100 x 1,000 peaked at 1.96-2.02 GB, over the 1,900 MiB guard cap',
            'S2: in the pilot network the all-step last_room code was not detectable at the end (acc_TT 0.531, '
            'detect_T false); S2 is expected to be censored throughout and stays in as registered',
            'class sums in chunks of 20,000 rows (memory); identical endpoint rows on the pilot networks',
            'the endpoint jobs (17:30-17:57 UTC) ran on a timing.py that differs from the hashed file only in the two '
            'usage lines of its docstring (split and test arguments); no computed line changed'],
        code=dict(sha256=code, tests=a.tests, host='cpu-angad ~/symm/repo (the copies that run)'),
        commands=dict(
            endpoints='bash project7_retention/analysis/audit/run_timing.sh endpoints <figure> [experiments] '
                      '(already run, before this file)',
            trajectory='bash project7_retention/analysis/audit/run_timing.sh trajectory fig4 Y3 Y3b2; ... fig4 S2; '
                       '... fig5; ... fig6 (refuses to run unless this file is read-only)',
            split='timing.py split --endpoints ~/symm/results/project7/audit_20261121/timing/endpoints '
                  '--traj ~/symm/results/project7/audit_20261121/timing/trajectory --out .../timing/split.csv',
            test='timing.py test --split .../timing/split.csv --out .../timing/test.json'),
        content_sha256_rule='sha256 of json.dumps(document without content_sha256, sort_keys=True)',
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    doc['content_sha256'] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1, default=float)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=doc['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
