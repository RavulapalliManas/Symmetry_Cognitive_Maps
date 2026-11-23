#!/usr/bin/env python3
"""Writes and freezes predictions/T_horizon_amendment3.json (parent approval, 22 Nov 2026): the fixed-lag secondary,
before any k = 20 network is scored. Hash: sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':')).
CLI: write_horizon_amendment3.py --repo DIR --out FILE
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
    pred = a.repo / 'project7_retention/predictions'
    names = ('T_horizon.json', 'T_horizon_amendment1.json', 'T_horizon_amendment2.json')
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        amends={f'project7_retention/predictions/{n}': dict(content_sha256=json.load(open(pred / n))['content_sha256'],
                                                            file_sha256=sha(pred / n)) for n in names},
        decided_by='parent agent (approval, 22 Nov 2026)',
        written_before='any k = 20 network is scored; after the k = 1, fresh k = 5 and original k = 5 arms were scored',
        reason='the registered primary reads rho at each arm\'s own required median lag, and that lag depends on k (wall: 1 '
               'at k = 1, 14 at k = 5, about 20 at k = 20 from the oracle; odour: 26, 23, about 30), so the primary '
               'compares different lags across k (wall k = 1: rho 0.90 at lag 1 against 0.26 at lag 14 for k = 5)',
        secondary_fixed_lag=dict(
            quantity='rho at the k = 5 required median lag for every arm: wall lag 14, odour lag 23; each arm\'s rho curve '
                     'uses its own k\'s planted ideal',
            coverage='a lag is covered for a network only when its causal bin is a bin of the network\'s rho curve (>= 200 '
                     'anchors in the network\'s F curve there and F_ideal >= 0.1); an uncovered lag gives NaN and no other '
                     'lag is substituted; the anchor count and F_ideal of the bin are reported per network',
            test='the same exact world-stratified Jonckheere-Terpstra test (horizon_analysis.py), ordered '
                 'rho(k=1) < rho(k=5, fresh) < rho(k=20); the original k = 5 networks in place of the fresh arm reported '
                 'beside it',
            timing='the lags were chosen after the k = 1 results were seen and before any k = 20 network was scored'),
        primary='unchanged: reported as registered (rho at each arm\'s own required median lag), with the lag confound stated',
        code=dict(sha256={p: sha(a.repo / p) for p in ('project7_retention/analysis/audit/horizon_rows.py',
                                                       'project7_retention/analysis/audit/horizon_analysis.py')}))
    doc = dict(experiment='T_horizon_amendment3', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out))))


if __name__ == '__main__':
    main()
