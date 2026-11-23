#!/usr/bin/env python3
"""Writes and freezes predictions/Y3_loss_arms_amendment4.json, a record of a deviation in the Y3 loss arms (21 November
2026): bridge change after amendment 1, tree-record replacement, entry files, training started before this record.
Hashes it can read are computed here; relayed facts are labelled. Hash: sha256 of json.dumps(amendment block,
sort_keys=True, separators=(',', ':')). Read-only; refuses to overwrite.
CLI: write_y3_loss_arms_amendment4.py --tree DIR --pred DIR --out FILE
"""
import argparse, hashlib, json, os, stat, time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', type=Path, required=True)
    ap.add_argument('--pred', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    prev = []
    for n in ('Y3_loss_arms.json', 'Y3_loss_arms_amendment1.json', 'Y3_loss_arms_amendment2.json', 'Y3_loss_arms_amendment3.json'):
        f = a.pred / n
        if os.access(f, os.W_OK):
            raise SystemExit(f'{f} is not read-only')
        prev.append(dict(file=n, content_sha256=json.load(open(f))['content_sha256'], file_sha256=sha(f)))
    checked = {
        'project7_retention/training/bridge.py (V3y, r2)': sha(a.tree / 'project7_retention/training/bridge.py'),
        'TREE_RECORD_r1.json (restored original)': sha(a.tree / 'TREE_RECORD_r1.json'),
        'TREE_RECORD.json (r2)': sha(a.tree / 'TREE_RECORD.json'),
        'predictions/Y3_loss_arms_L_entries.json': sha(a.pred / 'Y3_loss_arms_L_entries.json'),
        'predictions/Y3_loss_arms_E_entries.json': sha(a.pred / 'Y3_loss_arms_E_entries.json')}
    block = dict(
        written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        kind='record of a deviation',
        amends=prev,
        bridge_change=dict(
            facts='after amendment 1 froze (19:22:54Z), the trainer changed the V3y bridge from e9593cf85263 (r1) to '
                  '34f8dda5e92d (r2). The arm E gain now travels in the entry document (document.params.column_gain), '
                  'not the training block; world_from_entry strips it before the world build, so the spec hash is '
                  'unchanged; layout(world) falls back to the world\'s gain; both routes record layout.obs[].gain',
            checked_here='bridge.py r2 sha256 computed from the live tree; the strip (world_from_entry pops '
                         'column_gain) and the fallback (layout reads world.column_gain) are present in its source',
            source='trainer facts relayed by the parent agent'),
        tree_record=dict(
            facts='TREE_RECORD.json went missing from the live V3y tree, cause unknown; the original was restored as '
                  'TREE_RECORD_r1.json; a new TREE_RECORD.json (r2) was written; archive tree_V3y_20261121b.tar.xz',
            archive_sha256_relayed='8bffe3883377...',
            archive_located_here=False,
            archive_note='not found on cpu-angad (home folder searched to depth 6); its hash is relayed, not checked'),
        entry_files='Y3_loss_arms_L_entries.json and Y3_loss_arms_E_entries.json in predictions/ (hashes below)',
        sha256_checked=checked,
        deviation=dict(
            what='training of the arms started at 19:42 UTC on bridge r2, before this amendment and before an r2 '
                 'checkpoint identity check',
            pending='the r2 identity check and the gain round-trip are running; their results go in a later note',
            rule='if the identity check fails, arm L is stopped and re-trained',
            scoring='no arm network is scored before that note'),
        arm_E_scoring_requirement='as in amendment 1, with bridge r2 (34f8dda5e92d) in place of e9593cf85263: arm E '
                                  'networks are scored with their recorded gains applied (layout.obs[].gain), through '
                                  'the gain-aware scorer hashed before any arm E network is scored, with the check of '
                                  'gains, layout and rebuilt variance',
        unchanged='every other rule of Y3_loss_arms.json and amendments 1-3 (12 seeds, margin 0.03, df 11, arm E wall '
                  'only, secondary)')
    doc = dict(experiment='Y3_loss_arms_amendment4', amendment=block,
               content_sha256_rule="sha256 of json.dumps(amendment, sort_keys=True, separators=(',', ':'))")
    doc['content_sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with open(a.out, 'x') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    os.chmod(a.out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(json.dumps(dict(written_utc=block['written_utc'], content_sha256=doc['content_sha256'], file_sha256=sha(a.out),
                          checked={k: v[:12] for k, v in checked.items()})))


if __name__ == '__main__':
    main()
