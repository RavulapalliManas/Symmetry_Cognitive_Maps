#!/usr/bin/env python3
"""Freeze oracle quantities into one prediction file before any network is trained on the worlds.

    python project7_retention/analysis/pomdp_predictions.py --experiment deciding_run \
        --inputs DIR [DIR ...] --out project7_retention/predictions
    python project7_retention/analysis/pomdp_predictions.py --verify FILE

Input: every `<tag>.json` in the input folders, as `pomdp_quantities.py` and `pomdp_matched.py`
write them (the summaries of one world: bound, predictive value per k, delay under each lag
definition, precision, with the world's parameters and spec hash). Nothing is recomputed here.

Output: OUT/<experiment>.json, never overwritten (a second freeze needs a new experiment name):
  experiment, written_utc
  entries         tag -> {source, source_sha256, document}; `document` is the input file whole
  content_sha256  sha256 of the canonical JSON of `entries` (sorted keys, no spaces)
--verify recomputes content_sha256 from `entries` and exits 1 on a mismatch, so an edit of the
file after training starts is detectable. Two inputs with one tag are an error.

Memory: the input files, a few MB.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path


def content_hash(entries: dict) -> str:
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def collect(folders) -> dict:
    entries = {}
    for folder in folders:
        files = sorted(Path(folder).expanduser().glob('*.json'))
        if not files:
            raise FileNotFoundError(f'no .json file in {folder}')
        for path in files:
            raw = path.read_bytes()
            if path.stem in entries:
                raise ValueError(f'tag {path.stem!r} occurs twice: {entries[path.stem]["source"]} and {path}')
            entries[path.stem] = dict(source=str(path), source_sha256=hashlib.sha256(raw).hexdigest(),
                                      document=json.loads(raw))
    return entries


def freeze(experiment: str, folders, out) -> Path:
    entries = collect(folders)
    doc = dict(experiment=experiment,
               written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
               entries=entries, content_sha256=content_hash(entries))
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{experiment}.json'
    with open(path, 'x') as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    return path


def verify(path) -> bool:
    doc = json.loads(Path(path).expanduser().read_text())
    return content_hash(doc['entries']) == doc['content_sha256']


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment')
    ap.add_argument('--inputs', nargs='+')
    ap.add_argument('--out')
    ap.add_argument('--verify')
    a = ap.parse_args(argv)
    if a.verify:
        ok = verify(a.verify)
        print('content hash', 'matches' if ok else 'DOES NOT MATCH', a.verify)
        return 0 if ok else 1
    if not (a.experiment and a.inputs and a.out):
        ap.error('--experiment, --inputs and --out are required to freeze')
    path = freeze(a.experiment, a.inputs, a.out)
    doc = json.loads(path.read_text())
    print(path, len(doc['entries']), 'entries', doc['content_sha256'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
