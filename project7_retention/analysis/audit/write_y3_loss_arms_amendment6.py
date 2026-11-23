#!/usr/bin/env python3
"""Writes and freezes predictions/Y3_loss_arms_amendment6.json: the gain-aware arm E scorer required by amendment 1
(bridge r2 per amendment 4, check (c) per amendment 5), named by hash, before any arm E network is scored.
Hash: sha256 of json.dumps(amendment block, sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_y3_loss_arms_amendment6.py --repo DIR --tests-log FILE --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--tests-log', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    pred = a.repo / 'project7_retention/predictions'
    prev = []
    for i in ('', '_amendment1', '_amendment2', '_amendment3', '_amendment4', '_amendment5'):
        f = pred / f'Y3_loss_arms{i}.json'
        if os.access(f, os.W_OK):
            raise SystemExit(f'{f} is not read-only')
        prev.append(dict(file=f.name, content_sha256=json.load(open(f))['content_sha256'], file_sha256=sha(f)))
    log = a.tests_log.read_text()
    summary = [l for l in log.splitlines() if 'passed' in l or 'failed' in l]
    code = {p: sha(a.repo / p) for p in ('project7_retention/analysis/senses_retention_gain.py',
                                         'project7_retention/analysis/senses_retention.py',
                                         'tests/project7_retention/test_senses_retention_gain.py')}
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        statement='written before any arm E network is scored; names the scorer that amendment 1 requires',
        amends=prev,
        scorer=dict(
            module='project7_retention/analysis/senses_retention_gain.py',
            module_sha256=code['project7_retention/analysis/senses_retention_gain.py'],
            code_of_record='project7_retention/analysis/senses_retention.py (not edited), sha256 '
                           + code['project7_retention/analysis/senses_retention.py'],
            bridge='V3y r2, sha256 34f8dda5e92d86b4fb8be76d26fc3b4f5b793865e3da0501b81798cd57567663, installed as '
                   'project7_retention.training.bridge by the module (hash checked at import); differs from the '
                   'repository bridge only in the column gain; every module it imports is byte-identical in the two trees',
            change='collect_gain = senses_retention.collect with one expression changed (built from its source): the '
                   'input-oracle check compares the encoded column with (o + col.offset) * col.gain; layout(world) takes '
                   'the gain from the world document (world_from_entry, r2)',
            checks_before_scoring='(a) recorded gain equals the registered gain within 1e-6; (b) rebuilt layout equals '
                                  'the recorded layout exactly, spec hash equal; (c) on 2,000 x 200 random-walk paths, '
                                  'stream 0x1A55, gained over ungained wall variance equals float32(g)^2 to relative '
                                  '1e-9 (float64 figure reported beside it); any failure stops the run',
            usage='senses_retention_gain.py score --exp Y3 --tag <arm E wall world> --predictions '
                  'project7_retention/predictions/Y3_loss_arms_E_entries.json --runs <arm E run folder> --out DIR '
                  '(and --init-seeds for the untrained baselines)'),
        tests=dict(
            file='tests/project7_retention/test_senses_retention_gain.py',
            file_sha256=code['tests/project7_retention/test_senses_retention_gain.py'],
            result=summary, log=str(a.tests_log), log_sha256=sha(a.tests_log),
            cases=['collect_gain differs from the code of record only in the function name and the check line',
                   'planted case: registered gain on y3_wall_n1_r1; the code-of-record check rejects the gained '
                   'encoding (SystemExit) and collect_gain accepts it (100 held-out paths, untrained seed-20 network)',
                   'recorded case: checks (a), (b), (c) pass on the trainer\'s arm E config (y3_wall_n1_r1, seed 20); '
                   'gained and ungained wall variances equal the trainer\'s recorded values exactly; every gained value '
                   'equals float32(x0 x g)'],
            failed_attempt='a first run failed one test (AttributeError: the repository train.py has no '
                           'LOSS_NORM_PATHS); the module now sets 2,000 and 0x1A55 itself (the V3y train.py values); '
                           'log kept as failed_tests_run1_train_constants.log'),
        scoring_hold='no Y3 arm is scored until every arm, original seed 30-31 and cohort seed 25-29 network has landed '
                     '(parent instruction, 21 November 2026)')
    doc = dict(experiment='Y3_loss_arms_amendment6', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out),
                          module_sha256=block['scorer']['module_sha256'][:16], tests=summary)))


if __name__ == '__main__':
    main()
