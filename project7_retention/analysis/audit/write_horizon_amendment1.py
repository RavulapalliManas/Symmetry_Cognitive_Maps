#!/usr/bin/env python3
"""Writes and freezes predictions/T_horizon_amendment1.json (parent approval with amendment, 22 Nov 2026), before launch.
Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_horizon_amendment1.py --repo DIR --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    base = a.repo / 'project7_retention/predictions/T_horizon.json'
    d = json.load(open(base))
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends=dict(file='project7_retention/predictions/T_horizon.json', content_sha256=d['content_sha256'],
                    file_sha256=sha(base), written_utc=d['registration']['written_utc']),
        decided_by='parent agent under the owner\'s delegation (launch approval with this amendment, 22 Nov 2026)',
        written_before='any training of the intervention',
        changes=dict(
            fresh_k5_arm='add y3_wall_n1_r1 and y3_odour_n1_r1, seeds 20-22, trained from scratch at k = 5 (S 3 ensembles, '
                         'one per world, the same tree and settings as the k = 1 and k = 20 arms): 6 networks, 18 in total',
            primary_comparison='the ordering test (exact world-stratified Jonckheere-Terpstra, rho(k=1) < rho(k=5) < '
                               'rho(k=20)) uses the fresh k = 5 arm in place of the original k = 5 networks; every arm is '
                               'then trained in S 3 ensembles of one world, so the ensemble composition no longer differs '
                               'by arm',
            secondary='the same test with the original k = 5 networks (trained in 20-network ensembles) in place of the '
                      'fresh arm, reported beside the primary',
            value_statement='in wall the per-horizon mean V is flat across k (6.2e-5, 6.8e-5, 5.5e-5 at k 1, 5, 20), so a '
                            'wall rise of rho with k would follow the frequency of steps where the latent changes '
                            'predictions (0.07, 0.30, 0.98) and the tail of the stake (p90 dqq about 0, 0.11, 0.76), not '
                            'its mean; in odour the mean V rises about 3x (7.5e-6 to 2.4e-5) along with the frequency and '
                            'the tail',
            cap_usd=3.0),
        unchanged='every other part of T_horizon.json, including the measurement at each network\'s own k and the '
                  'instrument requirement (a horizon-parameterised latch.py, by amendment, before scoring)',
        code=dict(analysis=sha(a.repo / 'project7_retention/analysis/audit/horizon_analysis.py')))
    doc = dict(experiment='T_horizon_amendment1', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
