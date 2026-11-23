#!/usr/bin/env python3
"""Writes and freezes predictions/T_horizon_amendment2.json: the scoring instrument and procedure of T_horizon (parent relay
of the weights agent's horizon wrapper, 22 Nov 2026), before any horizon network is scored.
Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_horizon_amendment2.py --repo DIR --root DIR --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    prev = {n: json.load(open(pred / n)) for n in ('T_horizon.json', 'T_horizon_amendment1.json')}
    W = a.repo / 'project7_retention/analysis/weights'
    R = a.root
    S = R / 'audit_20261121/horizon/score'
    H = 'project7_retention/analysis/weights/horizon_latch.py'
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends={f'project7_retention/predictions/{n}': dict(content_sha256=d['content_sha256'], file_sha256=sha(pred / n))
                for n, d in prev.items()},
        decided_by='parent agent (relay of the weights agent\'s horizon wrapper and its check, 22 Nov 2026)',
        written_before='any horizon network is scored (networks still training)',
        instrument=dict(
            sha256={p: sha(W / p) for p in ('horizon_latch.py', 'latch.py', 'latch_planted.py', 'planted_hold.py',
                                            'ideal_ratio.py')},
            wrapper='horizon_latch.py --horizon k sets K_H = k and T_READ = 200 - k (latch and latch_planted module constants '
                    'read at call time), binds oracle_predictions_O defaults to (k, 200 - k) (so q, q_reset, q_twin, V, the '
                    'anchors, the required lag and dq are at horizon k), sets planted_hold.OracleCore.k = k (the planted '
                    'ideal\'s F at horizon k), and stops a network whose config k differs from k',
            check_k5=dict(path=str(R / 'weights_20261121/latch/horizon_check/check_k5.json'),
                          sha256=sha(R / 'weights_20261121/latch/horizon_check/check_k5.json'),
                          result='passed: at --horizon 5 the oracle npz arrays of y3_wall_n1_r1 and y3_odour_n1_r1 are '
                                 'identical (2 of 2) and the oracle JSON, the c80000 parts of seeds 20-22 and the planted '
                                 'ideals differ by 0 (10 of 10)'),
            check_k20_binding=dict(path=str(R / 'audit_20261121/horizon/hl_check.log'),
                                   result='with patch(20), oracle_predictions_O with its defaults equals the explicit '
                                          'horizon=20, n_anchor=180 call bit for bit (q, q_reset, q_twin; y3_wall_n1_r1 '
                                          'held-out paths 1,400-1,499; shapes (20, 180, 20, 150)); a check of the binding, '
                                          'not of the k-step physics')),
        procedure=dict(
            environment='from ~/symm/repo, PYTHONPATH=., OMP_NUM_THREADS=4, nice 19, each job under guarded_run.sh (1,900 '
                        'MiB cap) behind the 4-job and load-40 waiter; never overwrite a result',
            chunk={'1': 40, '5': 40, '20': 20},
            out={'1': str(S / 'k1'), '20': str(S / 'k20'),
                 '5': str(S / 'k5') + ' (the fresh arm\'s network parts; its oracle and ideal are the k = 5 files of '
                       'weights_20261121/latch/table and latch/ideal, linked in, as check_k5 shows them identical to a '
                       '--horizon 5 run)'},
            tags=['y3_wall_n1_r1', 'y3_odour_n1_r1'],
            commands=dict(
                oracle=f'python {H} --horizon k latch oracle --anchors all --chunk C --out OUT --tag TAG',
                gate=f'python {H} --horizon k planted_hold validate --per-world --out OUT --tag TAG',
                ideal=f'python {H} --horizon k latch_planted network --anchors all --skip-dyn --planted-T inf --chunk C '
                      '--out OUT --tag TAG --checkpoint planted_Tinf',
                network=f'python {H} --horizon k latch network --anchors all --chunk C --out OUT --tag TAG --checkpoint '
                        'RUN/seed_S/ckpt_80000.pt (S 20-22)',
                ratio='python project7_retention/analysis/weights/ideal_ratio.py --ideal OUT --table OUT --registration '
                      '<this file, relative to OUT> --not-built "{}"'),
            networks=dict(rule='select networks by run path, never by config hash: the fresh k = 5 networks share the '
                               'original k = 5 networks\' config hashes',
                          roots={'1': str(R / 'gpu_mirror_61781406/runs/T_horizon_k1/Y3'),
                                 '20': str(R / 'gpu_mirror_61781406/runs/T_horizon_k20/Y3'),
                                 '5_fresh': str(R / 'gpu_mirror_61781418/runs/T_horizon_k5/Y3'),
                                 '5_original_secondary': 'the c80000 parts of seeds 20-22 in weights_20261121/latch/table/'
                                                         'parts_all (identical to a --horizon 5 run by check_k5)'},
                          check='before scoring: each network\'s config k equals its arm\'s k (the wrapper stops otherwise), '
                                'and its seed and world are those registered'),
            rows='per network: rho at the world\'s required median lag from ideal_ratio\'s ideal_table of its k folder; rows '
                 '{world, k, seed, rho} -> audit/horizon_analysis.py (primary: k 1, fresh 5, 20; secondary: k 1, original 5, '
                 '20)',
            gate_rule='a world and k whose planted-ideal validity gate fails is not scored at that k, and the test is '
                      'reported without it'),
        caveats=['at k = 20, --chunk 20 changes the per-chunk initial-state partition and, in wall, the observation noise draws '
                 '(wall observations depend on the chunk grid); oracle and networks share the chunk within each k, so each k '
                 'is internally consistent, but k = 20 uses different observation draws from k = 1 and 5: noise across k, not '
                 'bias',
                 'the oracle\'s k-step physics at k != 5 has no independent check; the k = 5 check shows the wrapper changes '
                 'nothing at k = 5, and the k = 20 check shows the binding only'])
    doc = dict(experiment='T_horizon_amendment2', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
