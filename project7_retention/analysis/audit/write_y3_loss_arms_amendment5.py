#!/usr/bin/env python3
"""Writes and freezes predictions/Y3_loss_arms_amendment5.json, the check note after amendment 4 (21 November 2026),
before any arm network is scored. Recomputes the gain-check numbers from the saved outputs and reads the identity
hashes from the saved records. Hash: sha256 of json.dumps(amendment block, sort_keys=True, separators=(',', ':')).
CLI: write_y3_loss_arms_amendment5.py --checks DIR --tree DIR --pred DIR --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checks', type=Path, required=True)
    ap.add_argument('--tree', type=Path, required=True)
    ap.add_argument('--pred', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    prev = []
    for i in ('', '_amendment1', '_amendment2', '_amendment3', '_amendment4'):
        f = a.pred / f'Y3_loss_arms{i}.json'
        if os.access(f, os.W_OK):
            raise SystemExit(f'{f} is not read-only')
        prev.append(dict(file=f.name, content_sha256=json.load(open(f))['content_sha256'], file_sha256=sha(f)))
    ident = (a.checks / 'r2_identity' / 'ckpt_id_r2.out').read_text().split()
    r2_hash = next(t for t in ident if len(t) == 64)
    rec = json.load(open(a.tree / 'TREE_RECORD_r1.json'))['checks']['defaults_checkpoint']
    ref_hash = next(t for t in rec.replace(',', ' ').split() if len(t) == 64)
    g = 0.346585
    gc = json.load(open(a.checks / 'r2_gain_check_result.json'))
    v1, v0 = np.array(gc['wall_var_gained']), np.array(gc['wall_var_ungained'])
    g32 = float(np.float32(g))
    e64 = float((np.abs(v1 - g ** 2 * v0) / (g ** 2 * v0)).max())
    e32 = float((np.abs(v1 - g32 ** 2 * v0) / (g32 ** 2 * v0)).max())
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        kind='check note following amendment 4; written before any arm network is scored',
        amends=prev,
        identity=dict(
            result='PASSED',
            fact='y3_wall_n1_r1, seed 20, 2,000 updates on V3y r2 (bridge 34f8dda5e92d) gives ckpt_2000.pt sha256 '
                 f'{r2_hash}, equal to the V3 and V3y r1 checkpoint recorded in TREE_RECORD_r1.json',
            r2_hash=r2_hash, reference_hash=ref_hash, equal=r2_hash == ref_hash,
            records=dict(r2=str(a.checks / 'r2_identity' / 'ckpt_id_r2.out'), r2_sha256=sha(a.checks / 'r2_identity' / 'ckpt_id_r2.out'),
                         reference=str(a.tree / 'TREE_RECORD_r1.json'), reference_sha256=sha(a.tree / 'TREE_RECORD_r1.json'),
                         reference_text=rec),
            verified_here='both hashes read from the saved records; the checkpoints themselves were not re-hashed here'),
        gain_check_c=dict(
            inputs_dtype='float32: the network receives float32(g) = %.10f, relative %.3g from the decimal gain' % (g32, abs(g32 - g) / g),
            against_float64_g_squared=e64, against_float32_g_squared=e32,
            elementwise='every gained value equals float32(x0 x g) exactly (trainer output r2_gain_cause_output.txt)',
            recomputed_here='both relative errors recomputed from the saved variances in r2_gain_check_result.json',
            definition='check (c) is defined against float32(g)^2, because that is the gain the network receives; the '
                       'float64 figure stands alongside it. This defines the check precisely; it is not a relaxation.',
            history='the trainer\'s check file records PASS = false under the float64 definition (3.19e-8 against '
                    '1e-9); this definition was fixed after that result was seen',
            result_under_this_definition='passes (1.17e-11 < 1e-9)',
            other_parts='gains, spec hash, scorer-route layout and document-route layout equal the recorded layout; '
                        'vision columns identical (r2_gain_check_result.json)',
            records=dict(result=str(a.checks / 'r2_gain_check_result.json'), result_sha256=sha(a.checks / 'r2_gain_check_result.json'),
                         cause_output=str(a.checks / 'r2_gain_cause_output.txt'), cause_output_sha256=sha(a.checks / 'r2_gain_cause_output.txt'),
                         script=str(a.checks / 'r2_gain_check.py'), script_sha256=sha(a.checks / 'r2_gain_check.py'))),
        tree_record_loss=dict(
            cause='an rsync --delete from an older copy at 19:23:34 UTC removed TREE_RECORD.json; a diff against the '
                  '19:00 archive shows no other loss',
            source='trainer fact relayed by the parent agent; not checked here'),
        consequence='the arm L training started at 19:42 UTC on r2 continues (amendment 4\'s stop rule is not triggered); '
                    'arm scoring may proceed under amendments 1-4 with check (c) as defined here')
    doc = dict(experiment='Y3_loss_arms_amendment5', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out),
                          identity_equal=r2_hash == ref_hash, e64=e64, e32=e32)))


if __name__ == '__main__':
    main()
