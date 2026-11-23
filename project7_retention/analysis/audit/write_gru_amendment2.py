#!/usr/bin/env python3
"""Writes and freezes predictions/T_gru_control_amendment2.json: the GRU analysis code, tested and hashed before any GRU
network is scored (the code rule of amendment 1). Hash: sha256 of json.dumps(amendment, sort_keys=True,
separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_gru_amendment2.py --repo DIR --runs-glob GLOB --out FILE
"""
import argparse, glob, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--runs-glob', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    names = ('T_gru_control.json', 'T_gru_control_amendment1.json')
    runs = sorted({str(Path(c).parent) for c in glob.glob(a.runs_glob + '/config.json')})
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends={f'project7_retention/predictions/{n}': dict(content_sha256=json.load(open(pred / n))['content_sha256'],
                                                            file_sha256=sha(pred / n)) for n in names},
        decided_by='parent agent (instruction after the horizon chain, 22 Nov 2026): score the registered primary as registered',
        written_before='any GRU network is scored (40 of 40 trained and mirrored)',
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/gru_strength.py',
                                                       'project7_retention/analysis/audit/timing_strength.py',
                                                       'project7_retention/analysis/audit/repchange.py',
                                                       'project7_retention/analysis/audit/timing_floor.py',
                                                       'tests/project7_retention/test_audit_gru_strength.py')},
                  tests='test_audit_gru_strength.py, 4 passed (cpu-angad): planted cell x delay interaction recovered '
                        '(slope 0.2); a pure cell shift gives an interval containing 0 and the verdict against; fewer '
                        'than 4 worlds not computable; the planted bias read at the matched strength exactly; the loader '
                        'builds the GRU cell (gate keys) and leaves the tanh path identical to repchange.load_core, and a '
                        'GRU ckpt_0 shares weight_ih, weight_hh and bias with the tanh network of the same seed',
                  measure='timing_strength.run_network unchanged; repchange.load_core replaced by gru_strength.load_core_any '
                          '(train.build_net with the config\'s cell, strict state-dict load)'),
        networks=dict(gru_runs=runs, n_gru=len(runs),
                      tanh='the T_timing_strength rows (audit_20261121/timing_floor/strength) of the 8 worlds, seeds 20-24'),
        rules='primary, beside-it planted bias and verdict exactly as T_gru_control amendment 1 (implemented in '
              'gru_strength.primary and gru_strength.planted_bias); the joint Cox secondary is not part of this scoring')
    doc = dict(experiment='T_gru_control_amendment2', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out),
                          n_gru=len(runs))))


if __name__ == '__main__':
    main()
