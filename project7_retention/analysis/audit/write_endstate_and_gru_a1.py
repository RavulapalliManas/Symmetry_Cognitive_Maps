#!/usr/bin/env python3
"""Writes and freezes predictions/T_timing_endstate.json and predictions/T_gru_control_amendment1.json (parent
decisions "Strength reanalysis", 22 November 2026, under the owner's delegation), before the end-state test is computed
and before any GRU network is trained. Hash: sha256 of json.dumps(block, sort_keys=True, separators=(',', ':')).
CLI: write_endstate_and_gru_a1.py --which endstate|gru_a1 --repo DIR --tests TEXT --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def endstate_block(repo, tests):
    code = {p: sha(repo / p) for p in ('project7_retention/analysis/audit/timing_endstate.py',
                                       'project7_retention/analysis/audit/timing_strength.py',
                                       'tests/project7_retention/test_audit_timing_endstate.py')}
    return dict(
        decided_by='parent agent under the owner\'s delegation (ledger "Strength reanalysis", 22 Nov 2026)',
        statement='written after the T_timing_strength results were known (validation FAILED: planted slopes -0.093, '
                  '-0.085, -0.059, -0.034; real slope -0.257 [-0.369, -0.145]; above-limit -0.208) and before this '
                  'test was computed',
        question='Is there a delay effect on the end-state code strength once the planted measurement bias at the '
                 'network\'s own strength is removed?',
        data='the T_timing_strength rows (200 networks, 40 worlds); networks above the detection limit (S >= L, S > 0)',
        matched_bias='pooled planted curve m_k = median over all networks of log10 S*_planted at s_k (0.001, 0.003, 0.01, '
                     '0.03); world curve w_k = median over the world\'s networks; u = log10 strength where the pooled curve '
                     'equals the network\'s real log10 S* (linear interpolation, clamped to the planted range); dev = '
                     '(w_k - m_k) at u (linear in log10 s, clamped): the expected measurement offset of the world at a code '
                     'of the network\'s own strength',
        statistic='D = slope of log10 S* on log2(1 + delay) minus slope of dev on log2(1 + delay) (OLS over the '
                  'above-limit networks); 95% percentile interval from a world-cluster bootstrap (5,000 resamples of '
                  'worlds, the curves recomputed per resample); the real and bias slopes reported beside it',
        claim_rule='a delay effect on the end state is claimed only if the interval of D excludes 0',
        outcomes=['D interval below 0: delay lowers the end-state code strength beyond the measurement bias (the '
                  'end-state reading of H-hold)',
                  'D interval containing 0: no end-state delay effect beyond the bias is shown',
                  'D interval above 0: longer delay goes with stronger end-state codes beyond the bias, against H-hold\'s '
                  'end-state reading'],
        limits=['above-limit networks only: worlds whose networks never exceed the limit drop out (selection on the '
                'outcome); the dropped fraction is reported',
                'networks whose strength lies outside the planted range are clamped to its ends; the fraction is '
                'reported'],
        code=dict(sha256=code, tests=tests),
        command='timing_endstate.py endstate --rows ~/symm/results/project7/audit_20261121/timing_floor/strength --out '
                '.../timing_floor/strength/endstate.json')


def gru_a1_block(repo, tests):
    base = repo / 'project7_retention/predictions/T_gru_control.json'
    d = json.load(open(base))
    return dict(
        decided_by='parent agent under the owner\'s delegation (ledger "Strength reanalysis", 22 Nov 2026): option (b)',
        statement='written after T_gru_control was frozen and after the T_timing_strength validation FAILED, before any '
                  'GRU network is trained; replaces only the rules named here; the strength-validation hold on the launch '
                  'is replaced by this amendment',
        amends=dict(file='T_gru_control.json', content_sha256=d['content_sha256'], file_sha256=sha(base)),
        primary=dict(
            networks='above the detection limit only (S >= L, S > 0; T_timing_strength measure, same paths and limit rule)',
            statistic='per world with at least 2 above-limit networks in each cell: d_w = mean log10 S* (GRU) - mean '
                      'log10 S* (tanh) over its above-limit networks; OLS of d_w on log2(1 + delay_w) over those worlds '
                      '(the cell x delay interaction with world effects); slope and 95% t-interval (df = worlds - 2); not '
                      'computable with fewer than 4 such worlds',
            prediction='under H-hold, gating lowers the delay penalty: slope > 0 (interval above 0); an interval '
                       'containing 0 or below 0 counts against it',
            reported_beside='each cell\'s planted bias at its median final strength: the planted slope of log10 S* on '
                            'log2(1 + delay) (T_timing_strength validation, linear in log10 strength between the four '
                            'planted strengths, clamped) at the cell\'s median planted-matched strength; for the tanh cell '
                            'from the 200 T_timing_strength rows; for the GRU cell from the same planted measure run on the '
                            'GRU step-0 networks of the 8 worlds; descriptive, no test',
            also='the number of above-limit networks per world and cell, and the worlds dropped'),
        secondary='unchanged from T_gru_control (joint Cox with the strength covariate), restricted to nothing',
        code_rule='the GRU analysis code is written, tested on planted known answers and hashed in a further amendment '
                  'before any GRU network is scored',
        launch='the trainer may launch on the parent\'s approval of this amendment\'s hash, with the preflight_bridge and '
               'dry_config checks of T_gru_control',
        tests=tests)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', choices=('endstate', 'gru_a1'), required=True)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    block = (endstate_block if a.which == 'endstate' else gru_a1_block)(a.repo, a.tests)
    block['written_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    key = 'registration' if a.which == 'endstate' else 'amendment'
    doc = {'experiment': 'T_timing_endstate' if a.which == 'endstate' else 'T_gru_control_amendment1', key: block,
           'content_sha256_rule': f"sha256 of json.dumps({key}, sort_keys=True, separators=(',', ':'))"}
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(file=str(a.out), written_utc=block['written_utc'], content_sha256=doc['content_sha256'],
                          file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
