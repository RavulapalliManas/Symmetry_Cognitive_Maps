#!/usr/bin/env python3
"""Writes and freezes predictions/Y3_loss_arms_amendment1.json: the trainer's facts for the Y3 loss arms and the
arm E scoring requirement (21 November 2026), after Y3_loss_arms.json was frozen and before any arm network was
trained or scored. Hash: sha256 of json.dumps(amendment block, sort_keys=True, separators=(',', ':')).

CLI: write_y3_loss_arms_amendment1.py --tree DIR --base predictions/Y3_loss_arms.json --audit FILE --out FILE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import time
from pathlib import Path

GAINS = {'n1_r1': 0.346585, 'n1_r2': 0.309157, 'n2_r1': 0.280417, 'n2_r2': 0.251851}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', type=Path, required=True)
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--audit', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    if os.access(a.base, os.W_OK):
        raise SystemExit(f'{a.base} is not read-only')
    base = json.load(open(a.base))
    rec = json.load(open(a.tree / 'TREE_RECORD.json'))
    files = {p: sha(a.tree / p) for p in ('project7_retention/training/train.py', 'project7_retention/training/bridge.py',
                                          'project7_retention/training/sampler.py', 'project7_retention/training/launch.py')}
    if any(files[p] != rec['sha256'][p] for p in files):
        raise SystemExit('tree files differ from TREE_RECORD.json')
    audit = {r['level']: r for r in __import__('csv').DictReader(open(a.audit))}
    audit_gain = {lv: math.sqrt(float(audit[lv]['odour_var']) / float(audit[lv]['wall_var'])) for lv in GAINS}
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        statement='written after Y3_loss_arms.json was frozen (2026-11-21T19:05:15Z) and before any arm network was '
                  'trained or scored; adds the trainer\'s facts and one registered scoring requirement; every rule of '
                  'Y3_loss_arms.json stays as registered',
        amends=dict(file='Y3_loss_arms.json', content_sha256=base['content_sha256'], file_sha256=sha(a.base)),
        tree=dict(name='V3y', path='cpu-angad ~/symm/scratch/trees/V3y', record='TREE_RECORD.json',
                  record_sha256=sha(a.tree / 'TREE_RECORD.json'), base=rec.get('base'), changes=rec.get('changes'),
                  sha256_checked_against_record=files,
                  defaults='with default arguments (no column_gain, loss_norm none) V3y reproduces V3 bit for bit '
                           '(trainer\'s statement; record in TREE_RECORD.json)'),
        arm_L=dict(flag='--loss-norm column_variance_sense',
                   weights='every non-vision predicted column weighted by 1 / its variance; the 147 vision columns at '
                           'weight 1; variances from 2,000 random-walk paths x 200 steps, stream key 0x1A55, floored at '
                           '1e-4 (train.loss_norm_weights; LOSS_NORM_PATHS, LOSS_NORM_STREAM, LOSS_NORM_FLOOR)',
                   recorded='config.json training block loss_norm'),
        arm_E=dict(flag='training-block column_gain on the wall channel', gain_definition='sqrt(odour variance / wall '
                   'variance) of the same level', gains=GAINS, odour_worlds='unchanged (gain 1)',
                   encoding='bridge.encode (V3y): encoded value = (sample + offset) * gain; recorded as '
                            'config.json layout.obs[].gain',
                   audit_comparison=dict(
                       gains_from_input_audit={lv: round(g, 6) for lv, g in audit_gain.items()},
                       source=str(a.audit),
                       note='the Y3 input audit (200 x 200 held-out paths, total column variance) gives gains 3-8% above '
                            'the recorded ones; the cause (path sample or variance estimator) is not checked; the '
                            'recorded gains are the training facts')),
        arm_E_scoring_requirement=dict(
            rule='arm E networks are scored with their recorded gains applied when the inputs are rebuilt; a scorer that '
                 'rebuilds bridge.layout(world) without the gains gives invalid results',
            code_path='senses_retention.collect, run with the V3y bridge (sha256 e9593cf85263...), with two changes: '
                      '(1) lay = bridge.layout(train_world, gains=g), g = {c["name"]: c["gain"] for c in '
                      'config["layout"]["obs"] if "gain" in c} from the network\'s config.json; (2) the input-oracle '
                      'consistency check compares the encoded column with (o + col.offset) * col.gain. The changed '
                      'scorer is written as a separate module, tested and hashed in an amendment before any arm E '
                      'network is scored; the code of record stays unchanged for the original and arm L',
            check='before scoring each arm E network: (a) every layout.obs[].gain in its config.json equals the gain '
                  'registered here within 1e-6; (b) the rebuilt layout\'s columns, widths and gains equal the recorded '
                  'layout exactly; (c) on 2,000 random-walk paths x 200 steps with stream 0x1A55, the variance of the '
                  'rebuilt (gain-applied) wall column equals gain^2 times the variance without the gain to relative '
                  '1e-9 and equals the recorded training statistic where the run records one; a failed check stops arm '
                  'E scoring and is reported',
            arm_L_scoring='arm L inputs are unchanged (no gain): the code of record scores arm L; its loss weights do '
                          'not enter scoring'))
    doc = dict(experiment='Y3_loss_arms_amendment1', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1, default=float)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=block['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=sha(a.out), audit_gains=block['arm_E']['audit_comparison']['gains_from_input_audit'])))


if __name__ == '__main__':
    main()
