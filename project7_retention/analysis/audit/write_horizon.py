#!/usr/bin/env python3
"""Writes and freezes predictions/T_horizon.json (parent, prediction-horizon intervention 14, 22 Nov 2026), before any
training. Hash: sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_horizon.py --repo DIR --value-dir DIR --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--value-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for l in open(a.value_dir / 'killed_disconnect_value.log') if l.startswith('{')]
    rows += json.load(open(a.value_dir / 'horizon_value_odour20.json'))['rows']
    table = {f"{r['tag']}|k={r['k']}": {k: r[k] for k in ('V_mean', 'V_p90', 'frac_V_pos', 'dqq_mean', 'dqq_p90',
                                                           'required_median', 'required_p90', 'steps')} for r in rows}
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        decided_by='parent agent under the owner\'s delegation (intervention 14, Levenstein et al. 2024 lens)',
        question='Does the prediction horizon, through the latent\'s predictive value, set how long the network holds the '
                 'distinction?',
        networks=dict(worlds=['y3_wall_n1_r1', 'y3_odour_n1_r1'], seeds=[20, 21, 22], ks=[1, 20], n=12,
                      training='from scratch at the Y3 settings (Y3.json entries, hidden 500, 32 anchors, batch, RMSprop, '
                               '80,000 updates, the usual checkpoint schedule) with --k 1 or --k 20; one ensemble per world '
                               'and k (S 3)',
                      comparison='the original k = 5 networks of the same worlds and seeds (trained in 20-network '
                                 'ensembles: their training noise was drawn for another ensemble composition; stated, '
                                 'not controlled; a fresh k = 5 arm would control it and is not part of this file)'),
        value_by_k=dict(
            source='audit/horizon_value.py (latch.oracle_predictions_O with horizon k, n_anchor 200 - k; held-out paths '
                   '1,400-1,799; multi-class steps with lag >= 1). Five rows come from the log of a run killed by a network '
                   'disconnect (horizon/killed_disconnect_value.log); the odour k = 20 row from its rerun',
            table=table,
            reading='the per-horizon stake V (the mean over horizons that the loss averages) is flat in wall (k 1, 5, 20: '
                    '6.2e-5, 6.8e-5, 5.5e-5); the fraction of steps where the latent changes predictions and the p90 of '
                    'dqq rise with k; under the value statistic that split the 15 worlds (p90 dqq) the horizon raises the '
                    'value, under V it does not'),
        measurement=dict(
            outcome='rho, the ideal-referenced hold ratio at the world\'s required median lag (latch.py --anchors all and '
                    'ideal_ratio.py), at 80,000 updates',
            per_k='everything that depends on the prediction horizon is recomputed at the network\'s own k: the oracle\'s '
                  'k-step predictions (q, q_reset, q_twin; latch K_H = k, T_READ = 200 - k), the anchors (V > 1e-12 at '
                  'horizon k), the required lag (lag_discriminating at those anchors), the network\'s k-step rollout in F, '
                  'and the planted ideal filter\'s F (ideal_ratio\'s reference) at horizon k',
            instrument_requirement='latch.py fixes K_H = 5 as a module constant (sha256 at writing ' +
                                   sha(a.repo / 'project7_retention/analysis/weights/latch.py') + '); scoring needs the '
                                   'weights agent\'s horizon-parameterised version, recorded by an amendment that hashes it '
                                   'and shows that at K_H = 5 it reproduces the current parts bit for bit, before any k = 1 '
                                   'or k = 20 network is scored',
            k5='the original networks\' rho at K_H = 5, recomputed for seeds 20-22 with the same instrument version'),
        primary=dict(test='exact world-stratified Jonckheere-Terpstra test of rho(k=1) < rho(k=5) < rho(k=20) '
                          '(audit/horizon_analysis.py; 1,680 assignments per world, convolved over the two worlds)',
                     prediction_value_account='rho(k=20) > rho(k=5) > rho(k=1): stratified one-sided p < 0.05 and the '
                                              'ordering in both world means',
                     null='rho does not rise with the horizon: p >= 0.05 or the ordering fails in a world mean',
                     other='a significant reverse ordering (rho falls with k) is reported as observed'),
        limits=['the per-horizon stake V does not rise with k in wall, so the value account predicts the rise only through '
                'the frequency and tail of the stake, not its mean',
                'k changes the loss itself (more rollout terms per anchor) and the gradient path length, not only the value',
                'n = 3 seeds per cell; the smallest per-world p is 1/1,680'],
        compute=dict(cap_usd=2.0, start_by_utc='2026-11-22T23:00:00Z', quote='the trainer\'s, sent with the hash'),
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/horizon_analysis.py',
                                                       'project7_retention/analysis/audit/horizon_value.py',
                                                       'tests/project7_retention/test_audit_horizon_analysis.py')}))
    doc = dict(experiment='T_horizon', registration=block,
               content_sha256_rule="sha256 of json.dumps(registration, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
