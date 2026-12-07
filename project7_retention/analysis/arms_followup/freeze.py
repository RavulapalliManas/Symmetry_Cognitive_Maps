#!/usr/bin/env python3
"""Write M/frozen.json: the choices, bars, seeds, rules and hashes of workstream M (ledger section 40), before any arm
network is scored. Refuses to overwrite. The scores are read by aggregate.py, which takes its rules and floors from this file.

usage: freeze.py --out M_DIR --inventory M_DIR/inventory/inventory.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HOME = Path.home()
CODE = ['project7_retention/analysis/retention_l4.py', 'project7_retention/analysis/weights/latch.py',
        'project7_retention/analysis/weights/latch_planted.py', 'project7_retention/analysis/weights/planted_hold.py',
        'project7_retention/analysis/weights/ideal_ratio.py', 'project7_retention/analysis/weights/jacobian_retention.py',
        'project7_retention/analysis/weights/m6_ideal.py', 'project7_retention/analysis/guarded_run.sh',
        'project7_retention/analysis/side_retention.py', 'project7_retention/analysis/causal_geometry.py',
        'project7_retention/training/bridge.py', 'project7_retention/training/train.py', 'project7_retention/rodent.py',
        'project7_retention/analysis/arms_followup/inventory.py', 'project7_retention/analysis/arms_followup/arms_world.py',
        'project7_retention/analysis/arms_followup/jobs.py', 'project7_retention/analysis/arms_followup/stats.py',
        'project7_retention/analysis/arms_followup/aggregate.py', 'project7_retention/analysis/arms_followup/freeze.py']
PREDICTIONS = ['M1', 'M3', 'M7', 'N2', 'N2_erratum_1', 'N2b', 'N2c']
SUMMARY_REAL = HOME / 'symm/results/project7/L4_diagnostics_20261121/real/summary_real.json'


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--inventory', required=True)
    ap.add_argument('--addendum', default=None, help='write frozen_addendum_<name>.json: hashes of the network-free files '
                    'built after frozen.json (oracle, ideal, gate), before the networks of their worlds are scored')
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.addendum:
        fa = out / f'frozen_addendum_{a.addendum}.json'
        files = sorted(p for p in (out / 'latch_world').rglob('*') if p.is_file() and not p.is_symlink())
        with open(fa, 'x') as fh:
            json.dump(dict(utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), frozen_sha256=sha(out / 'frozen.json'),
                           note='network-free inputs built after frozen.json; no network of the named worlds was scored before this file',
                           input_sha256={str(p): sha(p) for p in files}), fh, indent=1)
        print(fa)
        return
    f = out / 'frozen.json'
    if f.exists():
        raise FileExistsError(f)
    sr = json.loads(SUMMARY_REAL.read_text())
    floors = {w.replace('l4_value_zero', 'l4_cue_lag_refractory'): sr['levels'][w]['levels']['0.2']['recovered']['mean']
              for w in ('l4_value_zero_L8', 'l4_value_zero_L32')}
    null_means = {w.replace('l4_value_zero', 'l4_cue_lag_refractory'): sr['levels'][w]['levels']['0.0']['recovered']
                  for w in ('l4_value_zero_L8', 'l4_value_zero_L32')}
    rules = dict(
        statistic_interval='mean and two-sided 95% t interval over networks (seeds); n counted from the rows',
        sets={'rooms_translation': ['derived_m4'], 'l4_cue_lag_refractory_L8': ['last_room:lag_moved', 'last_room:lag_discriminating'],
              'l4_cue_lag_refractory_L32': ['last_room:lag_moved', 'last_room:lag_discriminating']},
        min_effect_rho4=0.1,
        min_effect_halflife_ratio_log=0.1823215567939546,
        halflife_scale='NaN (decayed before the first bin) is 0, inf (never decays) is 1e6; the effect is the paired difference '
                       'of log(half-life + 1), last arm minus first arm, bar ln 1.2',
        trend='Kendall tau-b between the arms in their registered order and the statistic, per seed (needs 4 or more arms with a '
              'finite value); mean tau with a 95% t interval over seeds; confirmed when the interval lies above 0 and the last arm '
              'exceeds the first by the effect bar; failed otherwise; not defined with fewer than 2 seeds',
        M1_order='mean reach 23.9 (path 200, window 50), 48.3 (window 100), 97.0 (full path 200), 197.0 (full path 400), 397.0 '
                 '(full path 800), from predictions/M1.json; controls path400_window200 and path800_window200 are tabled, not in the order',
        M1_full200_source='M3 aux_w0 (cue-lag worlds) and M7 h500_report_w0 (rooms_translation): predictions/M1.json shared_networks',
        M3_order='loss weights 0, 0.01, 0.1, 1.0 from config room_weight',
        M7='per world and size: gap = rho4(report weight 1) - rho4(report weight 0), paired by seed; report keeps = lower bound > 0 '
           'and mean >= 0.1; prediction-only folds = mean(rho4(w0) - rho4(step 0), paired by seed) < 0.1; confirmed when both hold '
           'at all three sizes (250, 500, 1000); failed otherwise',
        verdict_combination='a prediction is confirmed when every defined clause is confirmed, failed when any defined clause fails, '
                            'not testable when no clause is defined or the instrument is at its floor',
        letter_vs_bar='predictions/M1, M3, M7, N2, N2b, N2c register a direction and no numeric bar; every bar here (0.1, ln 1.2, tau interval, '
                      'the folding bar) is set by this file before scoring and is not part of a registration')
    frozen = dict(
        frozen_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        workstream='ledger section 40, workstream M (unscored mechanism arms)',
        host=subprocess.run(['hostname'], capture_output=True, text=True).stdout.strip(),
        python=subprocess.run(['python3', '--version'], capture_output=True, text=True).stdout.strip(),
        seeds={'M1,M3,M7': [20, 21, 22, 23, 24], 'N2,N2b,N2c': [0, 1, 2, 3, 4]},
        networks_counted_from_configs=json.loads(Path(a.inventory).read_text())['counts'],
        inventory_sha256=sha(a.inventory),
        step0='ckpt_0.pt of every network, scored in the same world with the same instrument, once per distinct initial weights, world and size',
        instruments=dict(
            registered_measure='retention_l4.py score (the L4 estimator: rho at lag 4 and half-life per oracle lag set), run unchanged on a '
                               'network-free oracle cache; reproduction check: L4x score_l4_cue_lag_refractory_L8_s20_84638 recomputed, rho4 and '
                               'half-life equal to 1e-16',
            caches={'rooms_translation': '20,000 held-out paths (lag-4 balanced count 278 >= 200)',
                    'contrast_corrected_c5|c40|c144': '40,000 held-out paths (lag-4 balanced count 318; at 20,000 it is 134, below the count rule of 200)',
                    'l4_cue_lag_refractory_L8|L32': 'existing L4x caches, 20,000 paths (lag-4 balanced 284 and 280)'},
            twin_swap='weights/latch.py network --anchors all (the hold table version, sha256 in code_sha256) through arms_world.py; rho = '
                      'F_network / F_ideal by ideal_ratio.rho_curve at the required median lag of the oracle; ideal = planted perfect filter '
                      '(latch_planted.py, planted_hold.py validate gate must pass); ordinal within a world, never compared across worlds',
            twin_swap_worlds=['rooms_translation', 'contrast_corrected_c5', 'contrast_corrected_c40', 'contrast_corrected_c144',
                              'l4_cue_lag_refractory_L8 (only if the planted gate passes)'],
            floor_cue_lag='below the rho4 that the instrument recovers from a planted 0.2 retention in real value-zero hidden states of the '
                          'same world: ' + json.dumps(floors) + ' (summary_real.json a5e38301); null (planted 0) recovered rho4: ' + json.dumps(null_means),
            floor_other_worlds='no planted test exists for rooms or contrast rho4; the step-0 network is the reference there'),
        floors_rho4=floors, rules=rules,
        predictions={
            'M1': 'retention of the delayed distinction rises with the window (rooms side, cue-lag last_room): confirmed/failed by the trend rule on '
                  'rho4 and half-life; the clause that distinctions paying at once do not change has no registered measure or scored world: not testable',
            'M3': 'last_room retention rises with the auxiliary weight (cue-lag worlds only; M3 has no rooms networks): trend rule on rho4 and half-life',
            'M7': 'report keeps the distinction at every size and prediction-only folds it: M7 rule per world',
            'N2': 'registered measure is the aliasing gap on payoff onsets of held-out paths of the network own policy. No code computes it and the '
                  'registration does not define retention at one onset (accuracy or probability) or store per-onset oracle arrays: not testable '
                  '(missing input). The instruments above are run on the rooms networks on random-walk held-out paths and tabled with no verdict.',
            'N2b': 'as N2', 'N2c': 'as N2'},
        not_scored=['l4_cue_lag_refractory_L32 twin-swap (N = 22,340 states: dense transitions 16 GB, over the 2 GB cap)',
                    'N2, N2b, N2c arena_c4 (oracle bound 1.000 and no payoff onset: no distinction to hold) and compartments (no registered scorer world)',
                    'L4d networks (owner hold)'],
        limits=dict(max_processes=2, threads=4, nice=19, memory_cap_mb=1900, one_network_per_process=True, training=False, paid_compute=False,
                    peak_memory_stated_before_launch='retention_l4 score 0.7 to 1.4 GB, latch network 0.8 GB, aggregate under 0.5 GB; measured peaks '
                                                     'are in the per-job logs (GNU time) and score json peak_rss_mb'),
        code_sha256={c: sha(REPO / c) for c in CODE},
        predictions_sha256={p: sha(REPO / 'project7_retention/predictions' / f'{p}.json') for p in PREDICTIONS},
        input_sha256={str(p): sha(p) for p in [
            out / 'cache/cache_rooms_translation.json', out / 'cache/cache_rooms_translation.npz',
            *[out / f'cache40k/cache_{t}.{e}' for t in ('contrast_corrected_c5', 'contrast_corrected_c40', 'contrast_corrected_c144') for e in ('json', 'npz')],
            *[HOME / f'symm/results/project7/L4_scoring_seeds20-24/L4x/cache_l4_cue_lag_refractory_{w}.{e}' for w in ('L8', 'L32') for e in ('json', 'npz')],
            HOME / 'symm/results/project7/weights_20261121/latch/table/oracle_all_rooms_translation.json',
            HOME / 'symm/results/project7/weights_20261121/latch/table/oracle_all_rooms_translation.npz',
            HOME / 'symm/results/project7/weights_20261121/latch/ideal/parts_all/rooms_translation_s9000_cTinf.json',
            *[p for p in (out / 'latch_world').glob('*') if p.is_file()], SUMMARY_REAL]})
    frozen['_self_sha256_of_rules'] = hashlib.sha256(json.dumps([rules, floors], sort_keys=True).encode()).hexdigest()
    with open(f, 'x') as fh:
        json.dump(frozen, fh, indent=1)
    print(f, frozen['frozen_utc'], frozen['_self_sha256_of_rules'])


if __name__ == '__main__':
    main()
