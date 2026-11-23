#!/usr/bin/env python3
"""Writes and freezes predictions/T_inherit_gain.json (parent decisions "Inheritance test" and "Latch test final",
22 Nov 2026), after the CPU gain check and the step-0 F check, before any training. Hash: sha256 of
json.dumps(registration, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_inherit_gain.py --repo DIR --check-dir DIR --f-dir DIR --tests TEXT --out FILE
"""
import argparse, glob, hashlib, json, math, os, stat, time
from pathlib import Path

WORLDS = ('y3_odour_n1_r1', 'y3_wall_n1_r1')
GAINS = (0.5, 1.0, 2.0)
SEEDS = (20, 21, 22, 23, 24)
TRAINER = dict(tree='Rrg (cpu-angad ~/symm/scratch/trees/Rrg)',
               train_py_sha256='6294f9fbde0a1f23741bce0e0d9f014402dd969ee0bfcdec4a59fcd64c9d087e',
               tree_record_sha256='f39d9c27f76b00786453b8695ddde6ca796f996f41bfc9b233ad5c8c4ccf11ac',
               archive='~/symm/results/project7/tree_Rrg_20261122.tar.xz',
               archive_sha256='9ee75718180d46aa64ac5b032354c4cd2c57b25691fabcd93d2356be0e1b591f',
               tests='~/symm/scratch/rg_test/recgain_tests.json (sha256 921a88f6a5437b2dc32a6ee1815d6d254e08a9e2cdd9d94d596eb842340bfae2): '
                     '(1) gain 1.0 ckpt_0 equals the unpatched init in every tensor; (2) gain G scales W and '
                     'rnn.cell.weight_hh exactly, every other tensor max difference 0.0; (3) the config differs only in '
                     'rec_gain and config_hash; ALL_PASS (checked by the audit session)',
               invocation='one S 15 ensemble per world: --nets W:20-24 W:20-24 W:20-24 --rec-gain 1.0 0.5 2.0 (Y3.json '
                          'entry unchanged, 80,000 updates); the gain-1.0 arm is trained fresh in the same ensemble',
               quote='trainer, 22 Nov 2026: 45 networks $0.8-1.6, 30 networks $0.55-1.1 with 25% margin (1.1-2.0 GPU h '
                     'for 30); queued after CL core and GRU; stability pilot (largest gain, 2,000 updates, about $0.07) '
                     'not requested')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--check-dir', type=Path, required=True)
    ap.add_argument('--f-dir', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    chk = [json.loads(l) for f in sorted(glob.glob(str(a.check_dir / 'gain_*.jsonl'))) for l in open(f)]
    check_table = {}
    for r in chk:
        e = check_table.setdefault(f"{r['world']}|{r['gain']}", dict(n=0, above_limit=0, in_range=0, log10_S_star=[]))
        e['n'] += 1
        e['above_limit'] += int(not r['below_limit'] and r['S'] > 0)
        e['in_range'] += int(r['in_range'])
        e['log10_S_star'].append(round(math.log10(r['S_star']), 3))
    f0 = {}
    for g in GAINS:
        for p in glob.glob(str(a.f_dir / f'g{g}' / 'parts' / '*_c0.json')):
            d = json.load(open(p))
            f0.setdefault(f"{d['tag']}|{g}", []).append(round(float(d['F_first']), 4) if d['F_first'] == d['F_first'] else None)
    f05 = [v for w in WORLDS for v in f0.get(f'{w}|0.5', []) if v is not None]
    switch_note = ('the step-0 code at gain 0.5 does not switch predictions (every F_first at ckpt_0 within +-0.1): the '
                   'inherited code is decodable only; inheritance here concerns a code the untrained network does not use'
                   if f05 and all(abs(v) < 0.1 for v in f05) else
                   'the step-0 code at gain 0.5 switches predictions in at least one network (|F_first| >= 0.1 at ckpt_0)')
    wfiles = ('project7_retention/analysis/weights/latch.py', 'project7_retention/analysis/weights/donor_patch.py',
              'project7_retention/analysis/weights/jacobian_retention.py', 'project7_retention/analysis/causal_geometry.py')
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        decided_by='parent agent under the owner\'s delegation (ledger "Inheritance test" and "Latch test final", 22 Nov 2026)',
        question='Does a network end with a stronger or more used latent code because its untrained initialisation '
                 'already carries one? The recurrent gain at initialisation changes the step-0 code within a world.',
        motivation=['original seeds, exploratory: step-0 code above its limit in 109 networks, 94 end in the calibrated '
                    'range; below its limit in 91, 3 do; family and step-0 code are not separable there',
                    'the weights agent\'s F (latch_F_R_80000.csv, sha256 93950ca2...) disagrees with S*: every Y3 wall '
                    'network has F 0.68-0.83 and every odour network F within +-0.1 at 80,000, while all 17 sit above '
                    'their S* detection limit and below the calibrated floor; F is therefore a co-primary outcome'],
        design=dict(worlds=list(WORLDS), gains=list(GAINS), seeds=list(SEEDS), networks=len(WORLDS) * len(GAINS) * len(SEEDS),
                    vision_dropped='y3_vision_patch was optional ("add vision if cheap"); the latch oracle stage for it '
                                   'exceeded the 1,900 MiB cap (peak RSS 2.06 GB, killed by the cgroup); without it F '
                                   'cannot be computed, so the world is not trained',
                    rec_gain='after the full initialisation (W_hh = U(-1/sqrt(500), 1/sqrt(500)) + 0.5 I), W_hh (alias W) '
                             'x gain once, before ckpt_0; nothing else changes', trainer=TRAINER),
        gain_selection=dict(
            deviation='the rule fixed before the CPU check (written into write_inherit_gain.py at about 10:58 UTC) required '
                      'a gain with the step-0 code in the calibrated range (log10 S*0 >= -2.2332) in >= 4 of 5 networks; '
                      'only 1 of 105 checked networks reached it, so that rule selects nothing. The parent replaced it '
                      'with "measurable at step 0" (above the detection limit) and chose gains 0.5, 1.0 and 2.0 after '
                      'seeing the table below',
            check='inherit_gain_check.py: each original ckpt_0 (seeds 20-24) with W_hh x gain; timing_strength.strength of '
                  'the step-0 states against themselves, Y3 held-out paths 400 x 200; gain 1.0 equals the T_timing_clean '
                  'step0 values in 15 of 15 networks',
            table=check_table),
        step0_F=dict(method='weights/latch.py stage_network (unchanged) at ckpt_0 with W_hh x gain (audit/inherit_gain_F.py); '
                            'oracles: the weights agent\'s oracle_<world>.npz',
                     F_first_by_world_and_gain=f0, statement=switch_note),
        measures=dict(step0_measurable='ckpt_0 of each trained network: S0 >= L0 and S0 > 0 (timing_strength.strength of '
                                       'the step-0 states against themselves); log10 S*0 the mediator; the trained '
                                       'runs\' ckpt_0 must reproduce the CPU-check values (reported before analysis)',
                      log10_S_final='timing_cohort.strength_network: the final states against step 0, log10 S*',
                      F_final='weights/latch.py stage_network F_first at the final checkpoint (80,000 updates), '
                              'anchors "certain", the weights agent\'s oracle of the world'),
        coprimary=dict(prediction='within world, the gain-0.5 arm ends above the gain-2.0 arm on final log10 S* and on '
                                  'final F',
                       test='per outcome: sum over worlds of (mean at gain 0.5 - mean at gain 2.0); exact null over every '
                            'within-world reassignment of the two arms\' labels (252^2 = 63,504); one-sided p',
                       claim_rule='an outcome confirms the prediction if p < 0.05 and the difference is positive; '
                                  'inheritance is supported if both outcomes confirm (intersection-union, no correction)',
                       disagreement=dict(S_only='the inherited code is kept as a decodable, larger variance-fraction code '
                                                'that the network does not use more in prediction',
                                         F_only='the inherited code changes causal use without a larger variance-fraction '
                                                'code (as the wall networks, high F below the S* floor)')),
        secondary_gain1=dict(test='gain-1.0 networks only (no gain difference; world and seed differ): per outcome, sum over '
                                  'worlds holding both groups of (mean of step-0 measurable - mean of not); exact null over '
                                  'within-world reassignments; one-sided p',
                             expected_groups='odour 4 measurable vs 1, wall 3 vs 2 (from the CPU check; recomputed on the '
                                             'trained runs\' ckpt_0); 50 reassignments, smallest attainable p 0.02',
                             claim_rule='p < 0.05 and a positive difference; small and secondary'),
        mediator='per outcome, OLS y ~ log10 S*0 with world-demeaned variables over all 30 networks; within-world '
                 'permutation p (10,000 draws, seed 0), two-sided',
        alternative_channel=dict(statement='the gain also changes learning dynamics (balance of recurrent and input drive in '
                                           'the layer norm, a near-integrating start, dead units); in the co-primary '
                                           'contrast gain and step-0 code are confounded',
                                 control='the gain-1.0 secondary compares measurable and non-measurable step-0 codes at one '
                                         'gain; it is the only check free of the gain confound'),
        outcomes=['both co-primaries confirmed: the final code follows the inherited step-0 code (with the gain '
                  'confound; the gain-1.0 secondary qualifies it)',
                  'one co-primary confirmed: reported with the disagreement reading above',
                  'neither confirmed: no evidence that the final code follows the step-0 code within world'],
        failures='a failed training job (for example FloatingPointError) is reported with its gain; its networks are '
                 'missing, not imputed',
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/inherit_gain.py',
                                                       'project7_retention/analysis/audit/inherit_gain_check.py',
                                                       'project7_retention/analysis/audit/inherit_gain_F.py',
                                                       'project7_retention/analysis/audit/timing_cohort.py',
                                                       'tests/project7_retention/test_audit_inherit_gain.py') + wfiles},
                  tests=a.tests),
        compute=dict(cap_usd=3.0, networks=30, quote=TRAINER['quote']))
    doc = dict(experiment='T_inherit_gain', registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out),
                          step0_F=f0, statement=switch_note)))


if __name__ == '__main__':
    main()
