#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_strength.json (floor-modelled timing reanalysis) and
predictions/T_gru_control.json (GRU control on 8 Y3 worlds), parent decisions of 22 November 2026 under the owner's
delegation, after the timing floor test FAILED and before any strength run. Hash: sha256 of json.dumps(registration
block, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_strength_and_gru.py --which strength|gru --repo DIR --tests TEXT --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path

H = os.path.expanduser


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def strength_block(repo, tests):
    code = {p: sha(repo / p) for p in ('project7_retention/analysis/audit/timing_strength.py',
                                       'project7_retention/analysis/audit/timing_floor.py',
                                       'project7_retention/analysis/audit/repchange.py',
                                       'project7_retention/analysis/audit/timing.py',
                                       'tests/project7_retention/test_audit_timing_strength.py')}
    return dict(
        decided_by='parent agent under the owner\'s delegation (ledger "Timing floor test FAILED", 22 Nov 2026)',
        statement='written after T_timing_floor FAILED, after the registered timing results, the exploratory '
                  'sensitivity, unit and peak-event refits were known, and after per-condition end-state energies '
                  '(repchange vfrac_T, 200 x 200 paths) were seen in the audit; the slope of final strength on delay '
                  'was not computed before this file; no strength run exists',
        question='Is the delay effect on timing an end-state effect (delay lowers the final code strength) or a speed '
                 'effect that survives conditioning on final strength and on the detection floor?',
        networks='every network of T_timing_floor (40 timed worlds of figures 4 and 6 with a registered delay, '
                 'registered seeds, 200 networks), final checkpoint',
        measure=dict(
            final_strength='S = E_T / k / tr Cov(X_T): the cross-fitted residual class-mean energy of the registered '
                           'latent per class over the total hidden variance at the final checkpoint '
                           '(repchange.distinction_measures, the jackknife-fixed version), registered held-out paths '
                           '(timing.PATHS, torch seed 0)',
            detection_limit='L = 1.96 SE_jackknife(E_T) / k / tr Cov(X_T); S* = max(S, L), left-censored at L and flagged '
                            'below_limit; the regression uses log10 S*',
            planted='the same measure on the T_timing_floor plant (step-0 states, strengths 0.001, 0.003, 0.01, 0.03, '
                    'same unit vectors), X0 as step 0 and the planted states as the end'),
        validation=dict(
            rule='at each planted strength, world-clustered OLS of log10 S* on log2(1 + delay) over the 200 networks: '
                 'the 95% interval of the slope lies inside [-0.1, 0.1]',
            verdict='PASS only if it holds at all four strengths; FAIL makes the primary uninterpretable as a floor-free '
                    'measure, and it is reported as such'),
        primary=dict(
            test='world-clustered OLS of log10 S* (real final checkpoints) on log2(1 + delay), 200 networks, 40 clusters; '
                 'slope and 95% interval',
            sensitivity='the same on networks above the detection limit only; the below-limit fraction reported',
            meaning=['slope interval below 0: delay lowers the final code strength (the end-state reading of H-hold)',
                     'interval containing 0: no end-state delay effect is shown',
                     'interval above 0: longer delay goes with stronger final codes, against H-hold\'s end-state reading']),
        secondary=dict(
            cox_plus_strength='the registered pooled Cox (timing.stage_test data, predictors, clock, robust covariance) '
                              'with log10 S* added; the delay coefficient and interval',
            cox_plus_strength_and_floor='the same with a per-network floor covariate: logit of the planted detection '
                                        'probability of its world at its own final strength (linear interpolation of '
                                        'the world\'s planted acquired rate against the world-median log10 planted S* at '
                                        'the four strengths, clamped to the end values, clipped to [0.02, 0.98])',
            meaning=['delay coefficient interval below 0 in the conditional Cox: a speed effect beyond final strength and '
                     'the floor', 'interval containing 0: the timing effect is accounted for by final strength and the '
                     'floor']),
        code=dict(sha256=code, tests=tests),
        commands='timing_strength.py run --manifest manifest_v2/manifest.csv --figure fig4 [--experiment ...] and fig6 '
                 '--out ~/symm/results/project7/audit_20261121/timing_floor/strength; timing_strength.py analyze --rows '
                 '.../strength --floor .../timing_floor --split .../timing/split.csv')


def gru_block(repo, tests):
    T = Path(H('~/symm/scratch/trees/Rcolgin'))
    rec = Path(H('~/symm/scratch/gru_check/Y3only_gru_8worlds.json'))
    return dict(
        decided_by='parent agent under the owner\'s delegation (22 Nov 2026): Y3 world list approved, cap $5',
        statement='written after T_timing_floor FAILED (S2 dropped) and before any GRU network is trained; launch needs '
                  'the parent\'s approval of this hash',
        question='Does gating (GRU) lower the delay penalty on the final code strength of the timed Y3 distinction?',
        design=dict(
            cell='training/cells.py LayerNormGRUCell (--cell layernorm_gru), --init seed (W_in, W, bias, W_out and the '
                 'readout initialise as the tanh RNN of the same seed; gate parameters from a separate generator)',
            worlds=dict(tanh_never=['y3_odour_n2_r2', 'y3_wall_n2_r1', 'y3_wall_n2_r2', 'y3_wall_n1_r2', 'y3_vision_patch'],
                        tanh_acquires=['y3_floor_n1_r1', 'y3_odour_n1_r1', 'y3_wall_n1_r1']),
            seeds=[20, 21, 22, 23, 24], updates=80000, checkpoints='log_ckpts 20 (the original schedule)',
            config_identity='every config equals the original Y3 config except the key cell (40 of 40 rows; record '
                            + str(rec) + ', sha256 ' + sha(rec) + ')',
            tree=dict(name='Rcolgin', train_py=sha(T / 'project7_retention/training/train.py'),
                      cells_py=sha(T / 'project7_retention/training/cells.py'),
                      bridge_py=sha(T / 'project7_retention/training/bridge.py'),
                      Y3_json=sha(T / 'project7_retention/predictions/Y3.json')),
            comparison='the original tanh networks of the same 8 worlds and seeds (record runs)'),
        primary=dict(
            outcome='final code strength log10 S* (T_timing_strength measure, same paths and limit rule) per network',
            statistic='per world, d_w = mean log10 S* (GRU) - mean log10 S* (tanh) over the 5 seeds; OLS of d_w on '
                      'log2(1 + delay_w) over the 8 worlds (the cell x delay interaction with world effects); slope '
                      'and 95% t-interval (df 6)',
            prediction='under H-hold, gating lowers the delay penalty: slope > 0 (interval above 0)',
            against='an interval containing 0 or below 0 counts against H-hold\'s gating account',
            limit='8 worlds; the floor test showed the measure-independent detection floor matters for timing, not for '
                  'this continuous end-state measure (its own planted validation is in T_timing_strength)'),
        secondary=dict(
            timing='joint Cox over GRU and tanh networks of the 8 worlds (timing.split_time on acc_{T->t}, same class '
                   'rule), covariates delay (log2), cell, cell x delay and log10 S*, robust covariance by world; the '
                   'cell x delay coefficient and interval',
            note='timing is secondary because the floor test failed; the strength covariate is required'),
        cost=dict(quote='trainer, 22 Nov 2026: RTX 4090 on cohort-A Vast.ai workers at $0.398-0.446/h; 3.8-6.4 GPU h; '
                        '$1.5-2.9 ($1.9-3.6 with 25% margin); 3 ensembles (25, 10 and 5 networks); re-quote from the '
                        'first 2,000 updates if vision_patch encoding is slower',
                  cap_usd=5),
        before_launch='this hash approved by the parent; preflight_bridge against the bridge hash above; the dry_config '
                      'check rerun on the frozen file and the launch tree with 0 differences outside cell',
        code=dict(tests=tests))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', choices=('strength', 'gru'), required=True)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    block = (strength_block if a.which == 'strength' else gru_block)(a.repo, a.tests)
    block['written_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    name = 'T_timing_strength' if a.which == 'strength' else 'T_gru_control'
    doc = dict(experiment=name, registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=block['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
