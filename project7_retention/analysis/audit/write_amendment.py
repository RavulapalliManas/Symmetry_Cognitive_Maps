#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_fig456_amendment1.json (owner additions to the split-time registration,
21 November 2026). Hash: sha256 of json.dumps(amendment block, sort_keys=True, separators=(',', ':')). Read-only
after writing; refuses to overwrite.

CLI: write_amendment.py --inputs FILE --vif6 FILE --prefreeze FILE --code-root REPO --tests TEXT --out FILE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import time
from pathlib import Path


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--vif6', type=Path, required=True)
    ap.add_argument('--prefreeze', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    reg = a.out.parent / 'T_timing_fig456.json'
    if os.access(reg, os.W_OK):
        raise SystemExit('T_timing_fig456.json is not read-only')
    regd = json.load(open(reg))
    inputs = json.load(open(a.inputs))
    vif6 = json.load(open(a.vif6))
    code = {p: sha(a.code_root / p) for p in (
        'project7_retention/analysis/audit/timing_amend.py', 'project7_retention/analysis/audit/timing.py',
        'project7_retention/analysis/audit/input_audit.py', 'project7_retention/analysis/causal_geometry.py',
        'tests/project7_retention/test_audit_timing_amend.py')}
    frozen_timing = regd['code']['sha256']['project7_retention/analysis/audit/timing.py']
    table = [dict(experiment=w['experiment'], world=w['world'], latent=w['latent'], policy=w['policy'],
                  cue_channel=w['cue_channel'], E_total=w['E_total'], E_dist=w['E_dist']) for w in inputs['worlds']]
    amendment = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        statement='written after T_timing_fig456.json was frozen (2026-11-21T17:59:57Z) and after the pre-freeze '
                  'endpoint classes and G0 were known (timing/prefreeze.json), and before any timing quantity was '
                  'computed; E_total and E_dist were computed from step-0 inputs only (no network) before this file',
        requested_by='owner, through the parent agent, 21 November 2026 (four additions)',
        amends=dict(file='T_timing_fig456.json', content_sha256=regd['content_sha256'], file_sha256=sha(reg)),
        unchanged='every rule of T_timing_fig456.json not named here; its tests run as registered',
        addition_1_input_predictors=dict(
            definition='per world of figures 4 and 6: held-out paths as timing.PATHS (Y3, Y3b2 400 x 200; S2 80 x '
                       '1,000; others 200 x 200) under the training policy of the world\'s networks, encoded as the '
                       'network receives them; per input column the total variance and the cross-fitted cue energy of '
                       'the world\'s distinction latent (input_audit.column_stats); cue channel = the column with the '
                       'largest cue energy; E_total = its total variance; E_dist = its cue energy',
            scales='log10 E_total; log10 max(E_dist, 1e-3) (the Y3 input audit put the noise of the estimate at '
                   'about 5e-4 on a cue-free column)',
            file=str(a.inputs), file_sha256=sha(a.inputs), per_world=table,
            note='S2: last_room is a memory variable; the current input carries it only at the cue step, so S2 cue '
                 'energies (0.006-0.09) are near the noise level and the chosen channel varies (act:hd, vision, '
                 'odour, touch, cue)'),
        addition_2_vif6=dict(
            file=str(a.vif6), file_sha256=sha(a.vif6), result=vif6,
            rule='if a pooled VIF exceeds 5, the pooled LR tests run and the individual coefficient intervals are '
                 'labelled not separable',
            reading='pooled VIFs at most 4.32 (38 worlds): separable; within figure 6 (12 worlds) VIFs reach 1,671 '
                    '(E_total), 838 (E_dist), 375 (value): the six predictors are not separable inside figure 6; '
                    'within figure 4 value reaches 7.42'),
        addition_3_nested_lr=dict(
            data='the pooled-test networks of T_timing_fig456.json (figures 4 and 6, acquired = event, never = '
                 'censored, clock log10(updates + 1)), restricted to networks whose six predictors are all defined',
            blocks=dict(base=['bound', 'G0'], inputs=['E_total', 'E_dist'], economics=['value', 'delay']),
            forward='(bound, G0) against the null, + (E_total, E_dist), + (value, delay)',
            reverse='(value, delay) against the null, + (E_total, E_dist), + (bound, G0)',
            statistic='likelihood-ratio chi-square of each added block (2 df), Cox partial likelihood, predictors '
                      'standardised; the first block against the partial likelihood at zero coefficients',
            reported='each block\'s LR and p in both orders'),
        addition_4_heldout_family_test=dict(
            models=['base', 'base+inputs', 'base+inputs+economics'],
            procedure='fit the Cox model on the networks of one family (figure 4 or figure 6); standardise with the '
                      'training family\'s means and SDs; for each held-out world with every predictor of the model '
                      'defined, the linear predictor (world-mean G0) gives the predicted hazard; observed order = '
                      'world-median split time (censored worlds tied last)',
            statistic='Kendall tau-b between the predicted order (higher hazard earlier) and the observed order, on '
                      'held-out worlds; one-sided permutation p over held-out worlds (20,000 permutations)',
            directions=['train figure 4, test figure 6', 'train figure 6, test figure 4'],
            pass_rule='tau > 0 and permutation p < 0.05; Holm over the 6 tests reported beside the raw p',
            falsifier='if no block predicts held-out order, there is no transferable acquisition rule in these '
                      'features',
            limit='a model trained on figure 6 alone fits 12 collinear worlds (VIFs up to 1,671): the 6 -> 4 '
                  'direction of the larger models is expected to be unstable; reported as computed'),
        addition_5_use_outcome=dict(
            applies_to='worlds whose spec hash equals rooms_translation\'s (causal_geometry.load_network): '
                       'g4_rooms_x1 (figure 5, 5 networks, seeds 20-24) only',
            not_applicable='every figure 4 and figure 6 world',
            procedure='causal_geometry.py network on each g4_rooms_x1 final checkpoint with --oracle-dir '
                      'causal_rooms_20261120, then aggregate; D_sidek = R(side k-subspace) - mean R(random '
                      'k-subspaces), value anchors, lags 1-30 (M5.json); the side distinction\'s class from '
                      'timing.classify on the repchange.py side rows of the same networks',
            reported='per network: side class and D_sidek; mean and 95% t-interval of D_sidek over the 5 networks; '
                     'descriptive. If causal_geometry\'s config check rejects these networks, the outcome is not '
                     'applicable, with the rejection message'),
        notes=['figure 6 value and bound are nearly collinear (r = -0.947, VIF about 10 in the 4-predictor set): '
               'the per-figure value and bound taus in figure 6 are not separable',
               'figure 4 per-figure value and delay tests are underpowered (6 worlds with an acquired median, power '
               '0.31 at tau 0.5): the pooled and held-out tests carry the weight'],
        code=dict(sha256=code, timing_py_unchanged=code['project7_retention/analysis/audit/timing.py'] == frozen_timing,
                  tests=a.tests, host='cpu-angad ~/symm/repo'),
        commands=dict(
            inputs='timing_amend.py inputs --manifest .../manifest_v2/manifest.csv --out .../timing/amend/inputs.json '
                   '(already run, before this file)',
            vif6='timing_amend.py vif6 --inputs ... --prefreeze .../timing/prefreeze.json --out .../timing/amend/vif6.json '
                 '(already run, before this file)',
            test='timing_amend.py test --split .../timing/split.csv --inputs ... --prefreeze ... --out .../timing/amend/test.json',
            use='causal_geometry.py network (5 checkpoints) and aggregate into .../timing/amend/use_causal; then '
                'timing_amend.py use --repchange .../repchange --causal .../timing/amend/use_causal --out .../timing/amend/use.json'))
    doc = dict(experiment='T_timing_fig456_amendment1', amendment=amendment,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(amendment, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1, default=float)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=amendment['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=sha(a.out), timing_py_unchanged=amendment['code']['timing_py_unchanged'])))


if __name__ == '__main__':
    main()
